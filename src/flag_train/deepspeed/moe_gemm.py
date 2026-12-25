# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Expert-grouped MoE GEMM forward.

After routing, token rows are sorted by expert and ``total_rows_before_expert``
holds each expert's inclusive row end. The operator computes, in place:

    out[r] = act(x[r] @ W[expert(r)] + b[expert(r)])

Routing and top-k combination stay with the caller. The operator is
forward-only and has no autograd support.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_train import runtime
from flag_train.runtime import torch_device_fn
from flag_train.utils import libentry, tl_extra_shim
from flag_train.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

__all__ = ["moe_gemm"]


@libentry()
@triton.jit
def moe_gemm_kernel(
    output_ptr,
    input_ptr,
    weight_ptr,
    bias_ptr,
    row_ends_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_IM: tl.constexpr,
    STRIDE_IK: tl.constexpr,
    STRIDE_OM: tl.constexpr,
    STRIDE_ON: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute one ``BLOCK_M x BLOCK_N`` tile for one expert.

    Grid axis 0 flattens the M/N tiles and axis 1 is the expert. Each program
    reads its row range from ``row_ends_ptr`` and exits early when its row tile
    has no work. K is accumulated in FP32; bias and activation are applied
    before the single masked store.
    """
    tile = tle.program_id(0)
    expert = tle.program_id(1)

    tiles_n = tl.cdiv(N, BLOCK_N)
    tile_m = tile // tiles_n
    tile_n = tile % tiles_n

    # Row ends are inclusive; expert 0 starts at row 0.
    first_row = tl.load(row_ends_ptr + expert - 1, expert > 0, other=0)
    last_row = tl.load(row_ends_ptr + expert)

    # Empty experts return here after two scalar loads.
    if tile_m * BLOCK_M < last_row - first_row:
        rows = first_row + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offsets_k = tl.arange(0, BLOCK_K)
        row_mask = (rows < last_row) & (rows < M)
        col_mask = cols < N
        # Widen before the weight address: expert * K * N can exceed 2^31.
        expert_offset = expert.to(tl.int64)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

        for block_k in range(tl.cdiv(K, BLOCK_K)):
            ks = block_k * BLOCK_K + offsets_k
            inputs = tl.load(
                input_ptr + rows[:, None] * STRIDE_IM + ks[None, :] * STRIDE_IK,
                row_mask[:, None] & (ks[None, :] < K),
                other=0,
            )
            # weights is [experts, K, N] and contiguous.
            weight_offsets = (
                expert_offset * K * N + ks[:, None].to(tl.int64) * N + cols[None, :]
            )
            weights = tl.load(
                weight_ptr + weight_offsets,
                (ks[:, None] < K) & col_mask[None, :],
                other=0,
            )
            accumulator += tl.dot(inputs, weights)

        if HAS_BIAS:
            biases = tl.load(bias_ptr + expert_offset * N + cols, col_mask, other=0).to(
                tl.float32
            )
            accumulator += biases[None, :]

        # DeepSpeed ActivationType: 0=GELU (erf), 1=ReLU, 2=SiLU, 6=identity.
        if ACTIVATION == 0:
            accumulator = (
                0.5
                * accumulator
                * (1.0 + tl_extra_shim.erf(accumulator * 0.7071067811865476))
            )
        elif ACTIVATION == 1:
            accumulator = tl.maximum(accumulator, 0.0)
        elif ACTIVATION == 2:
            accumulator = accumulator * tl.sigmoid(accumulator)

        # Each output element is owned by one expert, so the store is safe.
        output_offsets = rows[:, None] * STRIDE_OM + cols[None, :] * STRIDE_ON
        tl.store(
            output_ptr + output_offsets,
            accumulator,
            row_mask[:, None] & col_mask[None, :],
        )


def _validate_inputs(
    output,
    hidden_states,
    weights,
    biases,
    total_rows_before_expert,
    activation,
):
    """Validate metadata only and return ``(M, N, K, num_experts)``.

    The checks never read device memory. Row-end values are a precondition of
    the operator, not a runtime check. Strides are allowed to be arbitrary;
    the kernel receives them explicitly.
    """
    if activation not in (0, 1, 2, 6):
        raise ValueError("activation must be GELU=0, RELU=1, SILU=2, or IDENTITY=6")
    if hidden_states.ndim != 2 or output.ndim != 2 or weights.ndim != 3:
        raise ValueError("input/output must be 2D and weights must be 3D")
    if hidden_states.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("hidden_states must have dtype float16 or bfloat16")
    if output.dtype != hidden_states.dtype:
        raise TypeError("output and hidden_states must have the same dtype")
    if weights.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("weights must have dtype float16 or bfloat16")
    if weights.dtype != hidden_states.dtype:
        raise TypeError("weights and hidden_states must have the same dtype")

    m, k = hidden_states.shape
    n = output.shape[1]
    num_experts = weights.shape[0]
    if num_experts == 0:
        raise ValueError("at least one expert is required")
    if output.shape[0] != m or weights.shape[1:] != (k, n):
        raise ValueError("input, output, and weight dimensions do not match")
    # int64 row ends are required because M can exceed 2^31 tokens.
    if (
        total_rows_before_expert.shape != (num_experts,)
        or total_rows_before_expert.dtype != torch.int64
    ):
        raise ValueError("row ends must have shape [experts] and dtype int64")
    if biases is not None:
        if biases.shape != (num_experts, n) or biases.dtype != hidden_states.dtype:
            raise ValueError("biases must have shape [experts, N] and the input dtype")

    tensors = [output, hidden_states, weights, total_rows_before_expert]
    if biases is not None:
        tensors.append(biases)
    if hidden_states.device.type != runtime.device.name or any(
        t.device != hidden_states.device for t in tensors
    ):
        raise ValueError("all tensors must be on the same accelerator device")
    # Input/output may be strided views; the other operands are walked linearly.
    contiguous_tensors = [weights, total_rows_before_expert]
    if biases is not None:
        contiguous_tensors.append(biases)
    if any(not t.is_contiguous() for t in contiguous_tensors):
        raise ValueError("weights, biases, and row ends must be contiguous")
    return m, n, k, num_experts


def moe_gemm(
    output,
    hidden_states,
    weights,
    total_rows_before_expert,
    biases=None,
    activation=6,
):
    """Compute the expert-grouped MoE GEMM, writing into ``output``.

    Parameter order follows DeepSpeed's ``MoEGEMM.__call__``. Rows are already
    sorted by expert; ``total_rows_before_expert`` gives each expert's inclusive
    row end. All experts run in one kernel launch, with FP32 accumulation and
    no intermediate tensor.

    Args:
        output: ``[tokens, N]``, same dtype as ``hidden_states``; written and
            returned by identity.
        hidden_states: ``[tokens, K]`` fp16/bf16, rows sorted by expert.
        weights: ``[experts, K, N]`` contiguous, same dtype.
        total_rows_before_expert: ``[experts]`` int64 inclusive row ends.
        biases: optional ``[experts, N]``, same dtype.
        activation: ``0`` GELU (erf), ``1`` ReLU, ``2`` SiLU, ``6`` identity.

    Input and output may be non-overlapping strided views. Forward only.
    """
    logger.debug("TRAIN MOE_GEMM")
    m, n, k, num_experts = _validate_inputs(
        output,
        hidden_states,
        weights,
        biases,
        total_rows_before_expert,
        activation,
    )
    if m == 0 or n == 0:
        return output

    # 64-row tiles only pay off when experts have enough rows to fill them.
    block_m = 32 if m <= 64 * num_experts else 64
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, 64), num_experts)
    with torch_device_fn.device(hidden_states.device):
        moe_gemm_kernel[grid](
            output,
            hidden_states,
            weights,
            biases,
            total_rows_before_expert,
            m,
            n,
            k,
            hidden_states.stride(0),
            hidden_states.stride(1),
            output.stride(0),
            output.stride(1),
            ACTIVATION=int(activation),
            HAS_BIAS=biases is not None,
            BLOCK_M=block_m,
            BLOCK_N=64,
            BLOCK_K=64,
            num_warps=4,
            # Double-buffer the K loop to hide global-memory latency.
            num_stages=3,
        )
    return output
