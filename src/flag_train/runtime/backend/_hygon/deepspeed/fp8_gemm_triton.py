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

import flag_train
from flag_train.runtime import torch_device_fn
from flag_train.utils import libentry
from flag_train.utils import triton_lang_extension as tle
from flag_train.utils.device_info import get_sm_count

__all__ = ["fp8_gemm_triton"]

logger = logging.getLogger(__name__)

# Rows at or below this stay on the fused kernel
_FUSED_MAX_M = 64

# Flat dequantization tile
_DEQUANT_BLOCK = 2048
_DEQUANT_WARPS = 4

# Reduction tile for split-K FP32 partials
_REDUCE_BLOCK = 1024
_REDUCE_WARPS = 4

# Split-K heuristics, derived from the 64 KB LDS budget and the device's CU
# count.BN == 64 configs use little LDS and can run many programs per CU;
# raise the grid toward 512 programs. BN == 128 configs use ~16.6 KB LDS (3
# programs per CU), so only double the grid while it fits 3 * CU programs.
_SPLIT_GRID_TARGET = 512
_SPLIT_BN128_PROGRAMS_PER_CU = 3
_SPLIT_MAX = 8


@libentry()
@triton.jit
def _fused_aligned_kernel(
    A,
    B,
    S,
    C,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    GROUP: tl.constexpr,
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Fused FP8 decode + GEMM for tiles inside one quantization group.

    Requires ``N % GROUP == 0`` and ``GROUP % BN == 0``: every row of a tile
    then needs one scale value, so the scale load is a ``[BK, 1]`` column.
    ``SPLIT_K == 1`` stores the result directly; otherwise each program writes
    its FP32 K-partial for the reduction pass.
    """
    pid = tle.program_id(0)
    split = pid % SPLIT_K
    tile = pid // SPLIT_K

    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    group = tile // (GM * nn)
    first_m = group * GM
    group_m = tl.minimum(nm - first_m, GM)
    pm = first_m + (tile % (GM * nn)) % group_m
    pn = (tile % (GM * nn)) // group_m

    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)

    if SPLIT_K == 1:
        # Constexpr loop bounds let the pipeliner emit the same schedule as
        # the unsplit kernel.
        block_start = 0
        block_end = tl.cdiv(K, BK)
    else:
        nblocks = tl.cdiv(K, BK)
        per_split = tl.cdiv(nblocks, SPLIT_K)
        block_start = split * per_split
        block_end = tl.minimum(block_start + per_split, nblocks)
    for block in range(block_start, block_end):
        kk = block * BK + ks
        a = tl.load(
            A + rows[:, None] * AM + kk[None, :] * AK,
            (rows[:, None] < M) & (kk[None, :] < K),
            other=0,
        )
        scales = tl.load(
            S + kk[:, None] * (N // GROUP) + pn * BN // GROUP,
            kk[:, None] < K,
            other=0,
        )
        code = tl.load(
            B + kk[:, None] * N + cols[None, :],
            (kk[:, None] < K) & (cols[None, :] < N),
            other=0,
        ).to(tl.uint16)
        # E4M3 bits placed directly into FP32 (sign bit31, exponent bits23-26
        # with bias 120, mantissa bits20-22). Values are exact; the scale
        # product is rounded to the activation dtype exactly like the fallback
        # kernel's conversion.
        c32 = code.to(tl.uint32)
        bits32 = (((c32 & 0x80) << 24) | ((c32 & 0x7F) << 20)) + 0x3C000000
        value = bits32.to(tl.float32, bitcast=True)
        scaled = value * scales
        if IS_BF16:
            # gfx936 has no native f32->bf16 convert, so the compiler emulates
            # `arith.truncf` with a NaN check around the round-to-nearest-even
            # bit sequence. Weights and scales are finite, so round the bits
            # directly (bit-identical for finite inputs) and skip the extra
            # compare/select.
            bits = scaled.to(tl.uint32, bitcast=True)
            rounded = bits + 0x7FFF + ((bits >> 16) & 1)
            weight = (rounded >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            weight = scaled.to(tl.float16)
        acc += tl.dot(a, weight)

    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if SPLIT_K == 1:
        tl.store(C + rows[:, None] * N + cols[None, :], acc, mask)
    else:
        tl.store(P + split * (M * N) + rows[:, None] * N + cols[None, :], acc, mask)


@libentry()
@triton.jit
def _reduce_split_kernel(
    P,
    C,
    MN,
    SPLIT_K: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sum split-K FP32 partials and round once to the activation dtype."""
    off = tle.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < MN
    acc = tl.zeros((BLOCK,), tl.float32)
    for s in range(SPLIT_K):
        acc += tl.load(P + s * MN + off, mask=mask, other=0.0)
    if IS_BF16:
        tl.store(C + off, acc.to(tl.bfloat16), mask=mask)
    else:
        tl.store(C + off, acc.to(tl.float16), mask=mask)


@libentry()
@triton.jit
def _dequant_kernel(
    W,
    S,
    O,
    NUMEL,
    GROUP: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tle.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < NUMEL
    code = tl.load(W + off, mask=mask, other=0).to(tl.uint16)
    scale = tl.load(S + off // GROUP, mask=mask, other=0.0)
    if IS_BF16:
        bits = (((code & 0x80) << 8) | ((code & 0x7F) << 4)) + 0x3C00
        value = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        decoded = (value * scale).to(tl.bfloat16)
    else:
        bits = (((code & 0x80) << 8) | ((code & 0x7F) << 7)) + 0x2000
        value = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        decoded = (value * scale).to(tl.float16)
    tl.store(O + off, decoded, mask=mask)


@libentry()
@triton.jit
def _gemm_kernel(
    A,
    B,
    C,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Tiled Triton GEMM over the decoded activation-dtype weight."""
    pid = tle.program_id(0)
    split = pid % SPLIT_K
    tile = pid // SPLIT_K

    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    group = tile // (GM * nn)
    first_m = group * GM
    group_m = tl.minimum(nm - first_m, GM)
    pm = first_m + (tile % (GM * nn)) % group_m
    pn = (tile % (GM * nn)) // group_m

    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)

    if SPLIT_K == 1:
        blocks = tl.cdiv(K, BK)
        k_offset = 0
    else:
        nblocks = tl.cdiv(K, BK)
        per_split = tl.cdiv(nblocks, SPLIT_K)
        block_start = split * per_split
        block_end = tl.minimum(block_start + per_split, nblocks)
        blocks = block_end - block_start
        k_offset = (block_start * BK).to(tl.int32)

    # B is the decoded [K, N] weight viewed as [N, K] with strides (1, N).
    # Loading a [BN, BK] block through a block pointer and transposing it into
    # tl.dot gives a better Hygon LDS layout than a direct [BK, BN] load.
    a_bp = tl.make_block_ptr(
        base=A,
        shape=(M, K),
        strides=(AM, AK),
        offsets=((pm * BM).to(tl.int32), k_offset),
        block_shape=(BM, BK),
        order=(1, 0),
    )
    b_bp = tl.make_block_ptr(
        base=B,
        shape=(N, K),
        strides=(1, N),
        offsets=((pn * BN).to(tl.int32), k_offset),
        block_shape=(BN, BK),
        order=(0, 1),
    )
    for _ in range(blocks):
        a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
        bt = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
        acc += tl.dot(a, tl.trans(bt))
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (0, BK))

    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if SPLIT_K == 1:
        tl.store(C + rows[:, None] * N + cols[None, :], acc, mask)
    else:
        tl.store(P + split * (M * N) + rows[:, None] * N + cols[None, :], acc, mask)


@libentry()
@triton.jit
def _fallback_matmul_kernel(
    A,
    B,
    S,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    GROUP: tl.constexpr,
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    BROADCAST_SCALES: tl.constexpr,
):
    """Generic fused kernel copy for unaligned quantization groups."""
    pid = tle.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    group = pid // (GM * nn)
    first_m = group * GM
    group_m = tl.minimum(nm - first_m, GM)
    pm = first_m + (pid % (GM * nn)) % group_m
    pn = (pid % (GM * nn)) // group_m

    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        kk = block * BK + ks
        a = tl.load(
            A + rows[:, None] * AM + kk[None, :] * AK,
            (rows[:, None] < M) & (kk[None, :] < K),
            other=0,
        )
        code = tl.load(
            B + kk[:, None] * N + cols[None, :],
            (kk[:, None] < K) & (cols[None, :] < N),
            other=0,
        ).to(tl.uint16)
        # Fast broadcast applies only when each tile lies inside one group.
        if BROADCAST_SCALES and (N % GROUP == 0 and GROUP % BN == 0):
            scales = tl.load(
                S + kk[:, None] * (N // GROUP) + pn * BN // GROUP,
                kk[:, None] < K,
                other=0,
            )
        else:
            scales = tl.load(
                S + (kk[:, None] * N + cols[None, :]) // GROUP,
                (kk[:, None] < K) & (cols[None, :] < N),
                other=0,
            )
        if IS_BF16:
            bits = (((code & 0x80) << 8) | ((code & 0x7F) << 4)) + 0x3C00
            value = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            scaled = value * scales
            # Same manual f32->bf16 RNE rounding as the fused kernel: gfx936
            # emulates `arith.truncf` with an extra NaN check it does not need
            # for the finite decoded weights and scales.
            b = scaled.to(tl.uint32, bitcast=True)
            rounded = b + 0x7FFF + ((b >> 16) & 1)
            weight = (rounded >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            bits = (((code & 0x80) << 8) | ((code & 0x7F) << 7)) + 0x2000
            value = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            weight = (value * scales).to(tl.float16)
        # Preserve the upstream blockwise FP32 accumulation semantics.
        acc += tl.dot(a, weight)

    tl.store(
        C + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def _validate(inp, weight, scale, group_size):
    if inp.ndim != 2 or weight.ndim != 2:
        raise ValueError("input and weight must both be two-dimensional")
    if inp.shape[1] != weight.shape[0]:
        raise ValueError("input and weight have incompatible K dimensions")
    if inp.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("input must be torch.bfloat16 or torch.float16")
    if weight.dtype != torch.uint8 or scale.dtype != torch.float32:
        raise TypeError(
            "weight must be uint8; scales must be float32 from get_scales()"
        )
    if (
        inp.device.type == "cpu"
        or inp.device.type != torch.device(flag_train.device).type
        or weight.device != inp.device
        or scale.device != inp.device
    ):
        raise ValueError(
            "input, weight and scales must be on the active backend device"
        )
    if not weight.is_contiguous() or not scale.is_contiguous():
        raise ValueError("weight and scales must be contiguous")
    if (
        not isinstance(group_size, int)
        or isinstance(group_size, bool)
        or group_size <= 0
    ):
        raise ValueError("quantization_group_size must be a positive integer")
    expected = triton.cdiv(weight.numel(), group_size)
    if scale.numel() != expected:
        raise ValueError(f"expected {expected} scales, got {scale.numel()}")


def _launch_fallback(inp, weight, scale, group_size, config):
    m, k = inp.shape
    n = weight.shape[1]
    out = torch.empty((m, n), dtype=inp.dtype, device=inp.device)
    if m == 0 or n == 0:
        return out
    bm, bn, bk, warps, stages = config
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    with torch_device_fn.device(inp.device):
        _fallback_matmul_kernel[grid](
            inp,
            weight,
            scale,
            out,
            m,
            n,
            k,
            inp.stride(0),
            inp.stride(1),
            group_size,
            inp.dtype == torch.bfloat16,
            bm,
            bn,
            bk,
            8,
            True,
            num_warps=warps,
            num_stages=stages,
        )
    return out


def _fused_config(m, n):
    """``(BM, BN, BK, num_warps, num_stages)`` for the fused kernel on Hygon."""
    if m <= 8:
        return 16, 64, 64, 4, 2
    if m <= 16:
        return 16, 64, 128, 4, 2
    if m <= 32:
        return 32, 64, 64, 4, 2
    # 33 <= m <= 64: the 64x128 tile wins once its grid fills the part's CUs;
    # on small N its 1/4-sized grid underfills them and 32x64 is faster.
    if triton.cdiv(m, 64) * triton.cdiv(n, 128) >= 64:
        return 64, 128, 64, 4, 2
    return 32, 64, 64, 4, 2


def _split_k(m, n, k, config):
    """K splits for the fused aligned kernel, or 1 when splitting would not pay."""
    bm, bn, bk, _, _ = config
    grid = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    nblocks = triton.cdiv(k, bk)
    if nblocks <= 1 or m * n < 4096:
        return 1
    if bn == 128:
        capacity = _SPLIT_BN128_PROGRAMS_PER_CU * get_sm_count()
        split = 1
        while split < _SPLIT_MAX and split * 2 * grid <= capacity:
            split *= 2
    else:
        split = 1
        while split < _SPLIT_MAX and split * grid < _SPLIT_GRID_TARGET:
            split *= 2
    split = min(split, nblocks)
    # Each split adds 8 bytes per output element (FP32 partial write + read);
    # do not let that traffic exceed the packed weight's byte count.
    while split > 1 and 8 * split * m > k:
        split //= 2
    return split


def _gemm_config(m, n):
    """``(BM, BN, BK, num_warps, num_stages)`` for the two-stage Triton GEMM."""
    if n <= 2048:
        return 64, 128, 64, 4, 2
    return 128, 128, 64, 4, 2


def _gemm_split_k(m, n, k, config):
    """K splits for the two-stage Triton GEMM on an underfilled grid."""
    bm, bn, bk, _, _ = config
    grid = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    nblocks = triton.cdiv(k, bk)
    # Splitting helps the BM=64 configs when the grid underfills the device;
    # BM=128 tiles already carry enough work per program and splitting only
    # adds partial traffic on Hygon.
    if bm != 64 or grid > get_sm_count() or nblocks <= 1:
        return 1
    split = 2
    while split > 1 and 8 * split * m > k:
        split //= 2
    return min(split, nblocks)


def fp8_gemm_triton(inp, weight, scale, quantization_group_size):
    """Compute ``[M,K] @ [K,N]`` with fused FP8 decoding and FP32 accumulation.

    Supports BF16/FP16 activations (including noncontiguous activations),
    contiguous uint8 weights and float32 scales grouped in flattened K,N order.
    Tail tiles and zero-size dimensions are supported. Internal per-call
    workspaces (decoded weight or split-K partials) are never cached, so a
    caller that mutates the weight or scales sees the change on the next call.
    """
    logger.debug("TRAIN_HYGON FP8_GEMM_TRITON")
    _validate(inp, weight, scale, quantization_group_size)

    m, k = inp.shape
    n = weight.shape[1]
    if m == 0 or n == 0:
        return torch.empty((m, n), dtype=inp.dtype, device=inp.device)
    if k == 0:
        return torch.zeros((m, n), dtype=inp.dtype, device=inp.device)

    if m <= _FUSED_MAX_M:
        config = _fused_config(m, n)
        bm, bn, bk, warps, stages = config
        aligned = n % quantization_group_size == 0 and (
            quantization_group_size % bn == 0
        )
        if not aligned:
            return _launch_fallback(
                inp, weight, scale, quantization_group_size, config=config
            )

        split = _split_k(m, n, k, config)
        out = torch.empty((m, n), dtype=inp.dtype, device=inp.device)
        partial = (
            out
            if split == 1
            else torch.empty((split, m, n), dtype=torch.float32, device=inp.device)
        )
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn) * split,)
        with torch_device_fn.device(inp.device):
            _fused_aligned_kernel[grid](
                inp,
                weight,
                scale,
                out,
                partial,
                m,
                n,
                k,
                inp.stride(0),
                inp.stride(1),
                quantization_group_size,
                inp.dtype == torch.bfloat16,
                bm,
                bn,
                bk,
                8,
                split,
                num_warps=warps,
                num_stages=stages,
            )
            if split > 1:
                _reduce_split_kernel[(triton.cdiv(m * n, _REDUCE_BLOCK),)](
                    partial,
                    out,
                    m * n,
                    split,
                    inp.dtype == torch.bfloat16,
                    _REDUCE_BLOCK,
                    num_warps=_REDUCE_WARPS,
                )
        return out

    config = _gemm_config(m, n)
    bm, bn, bk, warps, stages = config
    decoded = torch.empty((k, n), dtype=inp.dtype, device=inp.device)
    numel = weight.numel()
    with torch_device_fn.device(inp.device):
        _dequant_kernel[(triton.cdiv(numel, _DEQUANT_BLOCK),)](
            weight,
            scale,
            decoded,
            numel,
            quantization_group_size,
            inp.dtype == torch.bfloat16,
            _DEQUANT_BLOCK,
            num_warps=_DEQUANT_WARPS,
        )
        split = _gemm_split_k(m, n, k, config)
        out = torch.empty((m, n), dtype=inp.dtype, device=inp.device)
        partial = (
            out
            if split == 1
            else torch.empty((split, m, n), dtype=torch.float32, device=inp.device)
        )
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn) * split,)
        _gemm_kernel[grid](
            inp,
            decoded,
            out,
            partial,
            m,
            n,
            k,
            inp.stride(0),
            inp.stride(1),
            bm,
            bn,
            bk,
            8,
            split,
            num_warps=warps,
            num_stages=stages,
        )
        if split > 1:
            _reduce_split_kernel[(triton.cdiv(m * n, _REDUCE_BLOCK),)](
                partial,
                out,
                m * n,
                split,
                inp.dtype == torch.bfloat16,
                _REDUCE_BLOCK,
                num_warps=_REDUCE_WARPS,
            )
    return out
