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
import logging

import torch
import triton
import triton.language as tl

from flag_train import runtime
from flag_train.runtime import torch_device_fn
from flag_train.utils import libentry, tl_extra_shim
from flag_train.utils import triton_lang_extension as tle

__all__ = ["mixed_moe_gemm"]

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def mixed_moe_gemm_kernel(
    output_ptr,
    input_ptr,
    weight_ptr,
    scale_ptr,
    bias_ptr,
    row_ends_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_IM: tl.constexpr,
    STRIDE_IK: tl.constexpr,
    STRIDE_OM: tl.constexpr,
    STRIDE_ON: tl.constexpr,
    NUM_BITS: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MANUAL_BF16: tl.constexpr,
):
    tile = tle.program_id(0)
    expert = tle.program_id(1)
    tiles_n = tl.cdiv(N, BLOCK_N)
    tile_m = tile // tiles_n
    tile_n = tile % tiles_n
    first_row = tl.load(row_ends_ptr + expert - 1, expert > 0, other=0)
    last_row = tl.load(row_ends_ptr + expert)
    # A rectangular expert grid avoids relying on cross-lane integer scans
    # in vendor compilers. Empty expert/tile pairs exit without touching output.
    if tile_m * BLOCK_M < last_row - first_row:
        rows = first_row + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offsets_k = tl.arange(0, BLOCK_K)
        row_mask = (rows < last_row) & (rows < M)
        col_mask = cols < N
        expert_offset = expert.to(tl.int64)
        scales = tl.load(scale_ptr + expert_offset * N + cols, col_mask, other=0).to(
            tl.float32
        )
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

        packed_n = tl.cdiv(N, 2) if NUM_BITS == 4 else N
        if NUM_BITS == 4:
            # The packed bytes are contiguous in N/2, so load one byte per
            # column pair and unpack both nibbles in registers. Addressing the
            # physical packed tile (rather than the logical column, which maps
            # two lanes to every byte) keeps the load coalescable and lets
            # Triton vectorize it.
            packed_cols = tile_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
            packed_mask = packed_cols < packed_n
        for block_k in range(tl.cdiv(K, BLOCK_K)):
            ks = block_k * BLOCK_K + offsets_k
            inputs = tl.load(
                input_ptr + rows[:, None] * STRIDE_IM + ks[None, :] * STRIDE_IK,
                row_mask[:, None] & (ks[None, :] < K),
                other=0,
            )
            if NUM_BITS == 4:
                weight_offsets = (
                    expert_offset * K * packed_n
                    + ks[:, None].to(tl.int64) * packed_n
                    + packed_cols[None, :]
                )
                packed = tl.load(
                    weight_ptr + weight_offsets,
                    (ks[:, None] < K) & packed_mask[None, :],
                    other=0,
                ).to(tl.int32)
                # Nibbles are offset binary (q + 8), as in DeepSpeed. Decode
                # in int32: a tensor shift by the i64 column index would widen
                # the byte to i64 and turn the i64->f32 conversion into a long
                # emulated sequence.
                low = (packed & 15) - 8
                high = ((packed >> 4) & 15) - 8
                quantized = tl.reshape(tl.join(low, high), (BLOCK_K, BLOCK_N))
            else:
                weight_offsets = (
                    expert_offset * K * packed_n
                    + ks[:, None].to(tl.int64) * packed_n
                    + cols[None, :]
                )
                quantized = tl.load(
                    weight_ptr + weight_offsets,
                    (ks[:, None] < K) & col_mask[None, :],
                    other=0,
                ).to(tl.int32)
                # Bytes are offset binary (q + 128), as in DeepSpeed.
                quantized -= 128
            scaled = quantized.to(tl.float32) * scales[None, :]
            if MANUAL_BF16:
                # gfx936 has no native f32->bf16 convert, so the compiler
                # emulates `arith.truncf` with a NaN check around the
                # round-to-nearest-even bit sequence. Weights and scales are
                # finite, so round the bits directly (bit-identical for finite
                # inputs) and skip the extra compare/select.
                bits = scaled.to(tl.uint32, bitcast=True)
                rounded = bits + 0x7FFF + ((bits >> 16) & 1)
                weights = (rounded >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            else:
                weights = scaled.to(inputs.dtype)
            accumulator += tl.dot(inputs, weights)

        if HAS_BIAS:
            biases = tl.load(bias_ptr + expert_offset * N + cols, col_mask, other=0).to(
                tl.float32
            )
            accumulator += biases[None, :]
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
    scales,
    biases,
    total_rows_before_expert,
    num_bits,
    activation,
):
    supported_vendors = ("nvidia", "hygon", "metax", "thead", "iluvatar", "ascend")
    if runtime.device.vendor_name not in supported_vendors:
        raise RuntimeError("mixed_moe_gemm does not support this accelerator backend")
    if num_bits not in (4, 8):
        raise ValueError("num_bits must be 4 or 8")
    if activation not in (0, 1, 2, 6):
        raise ValueError("activation must be GELU=0, RELU=1, SILU=2, or IDENTITY=6")
    if hidden_states.ndim != 2 or output.ndim != 2 or weights.ndim != 3:
        raise ValueError("input/output must be 2D and weights must be 3D")
    if hidden_states.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("hidden_states must have dtype float16 or bfloat16")
    if output.dtype != hidden_states.dtype:
        raise TypeError("output and hidden_states must have the same dtype")
    # DeepSpeed's binding takes unsigned offset-binary bytes at both widths: one
    # byte per weight (q + 128) at 8 bits, packed (q + 8) nibbles at 4 bits.
    if weights.dtype != torch.uint8:
        raise TypeError(
            "weights must be uint8 offset-binary: (q + 128) bytes at 8 bits, "
            "packed (q + 8) nibbles at 4 bits"
        )

    m, k = hidden_states.shape
    n = output.shape[1]
    num_experts = weights.shape[0]
    packed_n = triton.cdiv(n, 2) if num_bits == 4 else n
    if num_experts == 0:
        raise ValueError("at least one expert is required")
    # At 4 bits the packed buffer can be passed either as its physical
    # ``[E, K, ceil(N/2)]`` uint8 tensor or as DeepSpeed's logical ``[E, K, N]``
    # view over that buffer. The kernel addresses the bytes by pointer and never
    # consults the strides, exactly like the binding it mirrors.
    logical_weight = num_bits == 4 and weights.shape[1:] == (k, n)
    weight_widths = (n, packed_n) if num_bits == 4 else (n,)
    if (
        output.shape[0] != m
        or weights.shape[1] != k
        or weights.shape[2] not in weight_widths
    ):
        raise ValueError("input, output, and quantized weight dimensions do not match")
    if scales.shape != (num_experts, n) or scales.dtype != hidden_states.dtype:
        raise ValueError("scales must have shape [experts, N] and the input dtype")
    if (
        total_rows_before_expert.shape != (num_experts,)
        or total_rows_before_expert.dtype != torch.int64
    ):
        raise ValueError("row ends must have shape [experts] and dtype int64")
    if biases is not None:
        if biases.shape != (num_experts, n) or biases.dtype != hidden_states.dtype:
            raise ValueError("biases must have shape [experts, N] and the input dtype")

    tensors = [output, hidden_states, weights, scales, total_rows_before_expert]
    if biases is not None:
        tensors.append(biases)
    if hidden_states.device.type != runtime.device.name or any(
        t.device != hidden_states.device for t in tensors
    ):
        raise ValueError("all tensors must be on the same accelerator device")
    contiguous_tensors = [scales, total_rows_before_expert]
    if biases is not None:
        contiguous_tensors.append(biases)
    if any(not t.is_contiguous() for t in contiguous_tensors):
        raise ValueError("scales, biases, and row ends must be contiguous")
    # The logical 4-bit view is strided by construction (all experts share the
    # packed buffer's base address); a physical packed tensor must be dense.
    if not logical_weight and not weights.is_contiguous():
        raise ValueError("weights must be contiguous")
    return m, n, k, num_experts


def mixed_moe_gemm(
    output,
    hidden_states,
    weights,
    scales,
    total_rows_before_expert,
    biases=None,
    *,
    num_bits,
    activation=6,
):
    """Weight-only quantized MoE GEMM, writing into ``output``.

    The parameters follow DeepSpeed's ``MixedMoEGEMM.__call__``; ``num_bits`` and
    ``activation`` are the class configuration and are keyword-only here. The
    input checks are a local copy of the generic operator's, so this backend
    accepts exactly the same calls.
    """
    logger.debug("TRAIN_HYGON MIXED_MOE_GEMM")
    m, n, k, num_experts = _validate_inputs(
        output,
        hidden_states,
        weights,
        scales,
        biases,
        total_rows_before_expert,
        num_bits,
        activation,
    )
    if m == 0 or n == 0:
        return output

    # A 32-row minimum keeps matrix fragments valid. Use it while an expert
    # averages at most 128 rows: a 64-row tile cuts the number of active row
    # tiles (the grid walks each expert's rows separately), which costs more in
    # lost parallelism than it saves in weight reloads on small grids.
    block_m = 32 if m <= 128 * num_experts else 64
    # A 32-column tile halves each tile's work and doubles the workgroup count.
    # That only pays off when the 64-column grid would leave the device
    # underfilled.
    rows_per_expert = triton.cdiv(m, num_experts)
    tiles = num_experts * triton.cdiv(rows_per_expert, block_m) * triton.cdiv(n, 64)
    block_n = 32 if tiles <= 32 else 64
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n), num_experts)
    with torch_device_fn.device(hidden_states.device):
        mixed_moe_gemm_kernel[grid](
            output,
            hidden_states,
            weights,
            scales,
            biases,
            total_rows_before_expert,
            m,
            n,
            k,
            hidden_states.stride(0),
            hidden_states.stride(1),
            output.stride(0),
            output.stride(1),
            NUM_BITS=num_bits,
            ACTIVATION=int(activation),
            HAS_BIAS=biases is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=64,
            MANUAL_BF16=hidden_states.dtype == torch.bfloat16,
            num_warps=4,
            num_stages=3,
        )
    return output
