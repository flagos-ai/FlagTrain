# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hygon FP8 GEMM: prefetched decoding, split K, and device BF16 GEMM."""

import logging

import torch
import triton
import triton.language as tl

from flag_train.deepspeed.fp8_gemm_triton import _launch, _validate
from flag_train.runtime import torch_device_fn
from flag_train.utils import libentry

__all__ = ["fp8_gemm_triton"]

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _decode_fp8_bf16(W, S, D, NUMEL: tl.constexpr):
    groups = tl.program_id(0) * 32 + tl.arange(0, 32)
    offsets = groups[:, None] * 128 + tl.arange(0, 128)[None, :]
    codes = tl.load(W + offsets, offsets < NUMEL, other=0).to(tl.uint16)
    scales = tl.load(S + groups, groups * 128 < NUMEL, other=0)
    bits = (((codes & 0x80) << 8) | ((codes & 0x7F) << 4)) + 0x3C00
    values = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(D + offsets, (values * scales[:, None]).to(tl.bfloat16), offsets < NUMEL)


@triton.jit
def _load_aligned_tile(
    A,
    Q,
    S,
    r,
    c,
    kk,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BN: tl.constexpr,
):
    if M == r.shape[0]:
        a = tl.load(A + r[:, None] * AM + kk[None, :] * AK)
    else:
        a = tl.load(A + r[:, None] * AM + kk[None, :] * AK, r[:, None] < M, other=0)
    code = tl.load(Q + kk[:, None] * N + c[None, :]).to(tl.uint16)
    group = (tl.program_id(0) % tl.cdiv(N, BN)) * BN // 128
    sc = tl.load(S + kk[:, None] * (N // 128) + group)
    bits = (((code & 128) << 8) | ((code & 127) << 4)) + 0x3C00
    b = (bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * sc).to(
        tl.bfloat16
    )
    return a, b


@libentry()
@triton.jit
def _prefetch_gemm(
    A,
    Q,
    S,
    Y,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SP: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    r = tl.arange(0, BM) if M <= BM else (pid // nn) * BM + tl.arange(0, BM)
    c = pid * BN + tl.arange(0, BN) if M <= BM else (pid % nn) * BN + tl.arange(0, BN)
    ks = (
        tl.arange(0, BK) if SP == 1 else tl.program_id(1) * (K // SP) + tl.arange(0, BK)
    )
    a, b = _load_aligned_tile(A, Q, S, r, c, ks, M, K, N, AM, AK, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(1, tl.cdiv(K, BK * SP)):
        an, bn = _load_aligned_tile(A, Q, S, r, c, i * BK + ks, M, K, N, AM, AK, BN)
        acc = tl.dot(a, b, acc)
        a, b = an, bn
    acc = tl.dot(a, b, acc)
    if M == BM:
        tl.store(
            Y
            + (0 if SP == 1 else tl.program_id(1) * M * N)
            + r[:, None] * N
            + c[None, :],
            acc,
        )
    else:
        tl.store(
            Y
            + (0 if SP == 1 else tl.program_id(1) * M * N)
            + r[:, None] * N
            + c[None, :],
            acc,
            (r[:, None] < M) & (c[None, :] < N),
        )


@libentry()
@triton.jit
def _small_gemm(
    A,
    Q,
    S,
    P,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
):
    r = tl.arange(0, 16)
    c = tl.program_id(0) * 64 + tl.arange(0, 64)
    ks = tl.arange(0, 128)
    count = tl.cdiv(K, 1024)
    acc = tl.zeros((16, 64), tl.float32)
    for step in range(count):
        kk = (tl.program_id(1) * count + step) * 128 + ks
        a = tl.load(
            A + r[:, None] * AM + kk[None, :] * AK,
            (r[:, None] < M) & (kk[None, :] < K),
            other=0,
        )
        q = tl.load(Q + kk[:, None] * N + c[None, :], kk[:, None] < K, other=0).to(
            tl.uint16
        )
        scale = tl.load(
            S + kk[:, None] * (N // 128) + tl.program_id(0) // 2,
            kk[:, None] < K,
            other=0,
        )
        bits = (((q & 128) << 8) | ((q & 127) << 4)) + 0x3C00
        b = (
            bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * scale
        ).to(tl.bfloat16)
        acc = tl.dot(a, b, acc)
    tl.store(
        P + tl.program_id(1) * M * N + r[:, None] * N + c[None, :], acc, r[:, None] < M
    )


@libentry()
@triton.jit
def _reduce_partials(P, Y, SIZE: tl.constexpr, SP: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    ss = tl.arange(0, SP)
    v = tl.load(P + ss[:, None] * SIZE + i[None, :], i[None, :] < SIZE, other=0.0)
    tl.store(Y + i, tl.sum(v, axis=0), i < SIZE)


def _aligned_bf16(inp, weight, group_size):
    m, k = inp.shape
    n = weight.shape[1]
    return (
        inp.dtype == torch.bfloat16
        and m > 0
        and k > 0
        and n > 0
        and k % 128 == 0
        and n % 128 == 0
        and group_size == 128
        and k * n <= 2**31 - 1
        and m * n <= 2**31 - 1
        and (m + 127) * inp.stride(0) + (k - 1) * inp.stride(1) <= 2**31 - 1
    )


def fp8_gemm_triton(inp, weight, scale, quantization_group_size):
    """Decode on each call; never cache decoded weights or input-derived outputs.

    Aligned BF16 inputs use rank-one scale loads and bounded int32 indexing.
    Small M splits K into eight FP32 partials. Medium M prefetches the next
    decoded tile; selected tiles use two FP32 partials. Larger M decodes once
    before device matmul. All allocations, decoding and reductions are part
    of the call. General layouts retain the generic masked implementation.
    """
    logger.debug("TRAIN_HYGON FP8_GEMM_TRITON")
    _validate(inp, weight, scale, quantization_group_size)
    m, k = inp.shape
    n = weight.shape[1]
    if not _aligned_bf16(inp, weight, quantization_group_size):
        config = (16 if m <= 16 else 32, 64, 32, 4, 1)
        return _launch(inp, weight, scale, quantization_group_size, config)
    with torch_device_fn.device(inp.device):
        if m > 128 or (m >= 32 and k * n <= 2**24):
            decoded = torch.empty((k, n), dtype=inp.dtype, device=inp.device)
            _decode_fp8_bf16[(triton.cdiv(k * n, 4096),)](
                weight, scale, decoded, k * n, num_warps=4, num_stages=1
            )
            return torch.matmul(inp, decoded)
        out = torch.empty((m, n), dtype=inp.dtype, device=inp.device)
        if m <= 16:
            if k < 1024 or k * n < 2**20:
                return _launch(
                    inp, weight, scale, quantization_group_size, (16, 64, 32, 4, 1)
                )
            sp = 8
            partial = torch.empty((sp, m, n), dtype=torch.float32, device=inp.device)
            _small_gemm[(n // 64, sp)](
                inp,
                weight,
                scale,
                partial,
                m,
                k,
                n,
                inp.stride(0),
                inp.stride(1),
                num_warps=4,
                num_stages=1,
            )
        else:
            bm = triton.next_power_of_2(m)
            sp = 2 if bm == 64 and k >= 1024 else 1
            partial = (
                torch.empty((sp, m, n), dtype=torch.float32, device=inp.device)
                if sp > 1
                else out
            )
            _prefetch_gemm[(n // 64, sp)](
                inp,
                weight,
                scale,
                partial,
                m,
                k,
                n,
                inp.stride(0),
                inp.stride(1),
                bm,
                64,
                32,
                sp,
                num_warps=4,
                num_stages=1,
                kpack=2,
            )
        if sp > 1:
            _reduce_partials[(triton.cdiv(m * n, 1024),)](
                partial, out, m * n, sp, 1024, num_warps=4, num_stages=1
            )
        return out
