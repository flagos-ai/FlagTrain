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
import triton.language.extra.cann.extension as al

from flag_train.runtime import torch_device_fn
from flag_train.utils import libentry, tl_extra_shim

__all__ = ["mixed_moe_gemm"]

logger = logging.getLogger(__name__)

# Ascend's tl.dot kernels have a hard 32768-program launch ceiling; above it
# the device hangs. Keep a margin and split the flattened (expert, m, n) tile
# space across multiple launches.
_MAX_GRID_PROGRAMS = 16384


@libentry()
@triton.jit
def mixed_moe_gemm_ascend_4bit_kernel(
    output_ptr,
    input_ptr,
    weight_ptr,
    scale_ptr,
    bias_ptr,
    row_ends_ptr,
    work_base,
    M,
    N,
    K,
    STRIDE_IM,
    STRIDE_IK,
    STRIDE_OM,
    STRIDE_ON,
    ACTIVATION: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tiles_n = tl.cdiv(N, BLOCK_N)
    tiles_per_expert = tl.cdiv(M, BLOCK_M) * tiles_n
    work = tl.program_id(0) + work_base
    expert = work // tiles_per_expert
    tile = work - expert * tiles_per_expert
    tile_m = tile // tiles_n
    tile_n = tile % tiles_n
    expert_offset = expert.to(tl.int64)
    first_row = tl.load(row_ends_ptr + expert_offset - 1, expert > 0, other=0)
    last_row = tl.load(row_ends_ptr + expert_offset)
    if tile_m * BLOCK_M < last_row - first_row:
        rows = first_row + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = (rows < last_row) & (rows < M)
        # Load one packed byte per two output columns and keep the even/odd
        # nibble matrices separate. Interleaving them back into one tensor hits
        # a BiShengIR layout crash (getIndexingMaps not implemented), while
        # addressing the logical column directly maps two lanes to each byte
        # and turns the weight load into a very slow gather on Ascend.
        cols_even = tile_n * BLOCK_N + 2 * tl.arange(0, BLOCK_N // 2)
        cols_odd = cols_even + 1
        even_mask = cols_even < N
        odd_mask = cols_odd < N
        scales_even = tl.load(
            scale_ptr + expert_offset * N + cols_even, even_mask, other=0
        ).to(tl.float32)
        scales_odd = tl.load(
            scale_ptr + expert_offset * N + cols_odd, odd_mask, other=0
        ).to(tl.float32)
        packed_n = tl.cdiv(N, 2)
        packed_cols = tile_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        packed_mask = packed_cols < packed_n
        offsets_k = tl.arange(0, BLOCK_K)
        acc_even = tl.zeros((BLOCK_M, BLOCK_N // 2), tl.float32)
        acc_odd = tl.zeros((BLOCK_M, BLOCK_N // 2), tl.float32)
        k_tiles = tl.cdiv(K, BLOCK_K)
        for block_k in range(0, k_tiles):
            ks = block_k * BLOCK_K + offsets_k
            inputs = tl.load(
                input_ptr + rows[:, None] * STRIDE_IM + ks[None, :] * STRIDE_IK,
                row_mask[:, None] & (ks[None, :] < K),
                other=0,
            )
            packed = tl.load(
                weight_ptr
                + expert_offset * K * packed_n
                + ks[:, None] * packed_n
                + packed_cols[None, :],
                (ks[:, None] < K) & packed_mask[None, :],
                other=0,
            ).to(tl.int32)
            low = (packed & 15) - 8
            high = ((packed >> 4) & 15) - 8
            weights_even = (low.to(tl.float32) * scales_even[None, :]).to(inputs.dtype)
            weights_odd = (high.to(tl.float32) * scales_odd[None, :]).to(inputs.dtype)
            acc_even = tl.dot(inputs, weights_even, acc=acc_even)
            acc_odd = tl.dot(inputs, weights_odd, acc=acc_odd)
        # Load unconditionally (host passes a valid placeholder when there is
        # no bias) and zero the contribution with a constexpr scale; a runtime
        # branch around these loads triggers a BiShengIR dominance miscompile.
        bias_scale: tl.constexpr = 1.0 if HAS_BIAS else 0.0
        bias_even = tl.load(
            bias_ptr + expert_offset * N + cols_even, even_mask, other=0
        ).to(tl.float32)
        bias_odd = tl.load(
            bias_ptr + expert_offset * N + cols_odd, odd_mask, other=0
        ).to(tl.float32)
        acc_even += bias_even[None, :] * bias_scale
        acc_odd += bias_odd[None, :] * bias_scale
        if ACTIVATION == 0:
            acc_even = (
                0.5
                * acc_even
                * (1.0 + tl_extra_shim.erf(acc_even * 0.7071067811865476))
            )
            acc_odd = (
                0.5 * acc_odd * (1.0 + tl_extra_shim.erf(acc_odd * 0.7071067811865476))
            )
        elif ACTIVATION == 1:
            acc_even = tl.maximum(acc_even, 0.0)
            acc_odd = tl.maximum(acc_odd, 0.0)
        elif ACTIVATION == 2:
            acc_even = acc_even * tl.sigmoid(acc_even)
            acc_odd = acc_odd * tl.sigmoid(acc_odd)
        acc = tl.reshape(tl.join(acc_even, acc_odd), (BLOCK_M, BLOCK_N))
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        tl.store(
            output_ptr + rows[:, None] * STRIDE_OM + cols[None, :] * STRIDE_ON,
            acc.to(output_ptr.dtype.element_ty),
            row_mask[:, None] & col_mask[None, :],
        )


@libentry()
@triton.jit
def mixed_moe_gemm_ascend_8bit_kernel(
    output_ptr,
    input_ptr,
    weight_ptr,
    scale_ptr,
    bias_ptr,
    row_ends_ptr,
    work_base,
    M,
    N,
    K,
    STRIDE_IM,
    STRIDE_IK,
    STRIDE_OM,
    STRIDE_ON,
    ACTIVATION: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tiles_n = tl.cdiv(N, BLOCK_N)
    tiles_per_expert = tl.cdiv(M, BLOCK_M) * tiles_n
    work = tl.program_id(0) + work_base
    expert = work // tiles_per_expert
    tile = work - expert * tiles_per_expert
    tile_m = tile // tiles_n
    tile_n = tile % tiles_n
    expert_offset = expert.to(tl.int64)
    first_row = tl.load(row_ends_ptr + expert_offset - 1, expert > 0, other=0)
    last_row = tl.load(row_ends_ptr + expert_offset)
    if tile_m * BLOCK_M < last_row - first_row:
        rows = first_row + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offsets_k = tl.arange(0, BLOCK_K)
        row_mask = (rows < last_row) & (rows < M)
        col_mask = cols < N
        scales = tl.load(scale_ptr + expert_offset * N + cols, col_mask, other=0).to(
            tl.float32
        )
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        k_tiles = tl.cdiv(K, BLOCK_K)
        for block_k in range(0, k_tiles):
            ks = block_k * BLOCK_K + offsets_k
            inputs = tl.load(
                input_ptr + rows[:, None] * STRIDE_IM + ks[None, :] * STRIDE_IK,
                row_mask[:, None] & (ks[None, :] < K),
                other=0,
            )
            quantized = tl.load(
                weight_ptr + expert_offset * K * N + ks[:, None] * N + cols[None, :],
                (ks[:, None] < K) & col_mask[None, :],
                other=0,
            ).to(tl.int32)
            # Bytes are offset binary (q + 128), as in DeepSpeed.
            quantized -= 128
            weights = (quantized.to(tl.float32) * scales[None, :]).to(inputs.dtype)
            al.compile_hint(inputs, "dot_pad_only_k")
            al.compile_hint(weights, "dot_pad_only_k")
            accumulator = tl.dot(inputs, weights, acc=accumulator)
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
        tl.store(
            output_ptr + rows[:, None] * STRIDE_OM + cols[None, :] * STRIDE_ON,
            accumulator.to(output_ptr.dtype.element_ty),
            row_mask[:, None] & col_mask[None, :],
        )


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
    """Use Ascend Cube tiles with dense device buffers for strided views.

    The parameters follow DeepSpeed's ``MixedMoEGEMM.__call__``; ``num_bits`` and
    ``activation`` are the class configuration and are keyword-only here.
    """
    # Import lazily because vendor operators are discovered while the public
    # DeepSpeed package is still being initialized.
    logger.debug("TRAIN_ASCEND MIXED_MOE_GEMM")
    from flag_train.deepspeed.mixed_moe_gemm import _validate_inputs

    m, n, k, experts = _validate_inputs(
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
    with torch_device_fn.device(hidden_states.device):
        # Cube loads require dense matrix rows; preserve strided public views
        # by using dense device buffers only when a view needs them.
        inputs = hidden_states.contiguous()
        result = (
            output
            if output.is_contiguous()
            else torch.empty_like(output, memory_format=torch.contiguous_format)
        )
        if num_bits == 4:
            block_m, block_n, block_k = 32, 128, 128
            kernel = mixed_moe_gemm_ascend_4bit_kernel
        else:
            block_m, block_n, block_k = 64, 128, 128
            kernel = mixed_moe_gemm_ascend_8bit_kernel
        tiles_m = triton.cdiv(m, block_m)
        tiles_n = triton.cdiv(n, block_n)
        total_tiles = tiles_m * tiles_n * experts
        # Ascend Cube kernels containing tl.dot cannot launch more than 32768
        # programs; beyond that the device hangs. Split the flattened
        # (expert, m, n) tile space into launches bounded by the cap instead of
        # putting a runtime loop around tl.dot.
        for work_base in range(0, total_tiles, _MAX_GRID_PROGRAMS):
            grid = (min(_MAX_GRID_PROGRAMS, total_tiles - work_base),)
            kernel[grid](
                result,
                inputs,
                weights,
                scales,
                biases if biases is not None else scales,
                total_rows_before_expert,
                work_base,
                m,
                n,
                k,
                inputs.stride(0),
                inputs.stride(1),
                result.stride(0),
                result.stride(1),
                ACTIVATION=int(activation),
                HAS_BIAS=biases is not None,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
            )
        if result is not output:
            output.copy_(result)
    return output
