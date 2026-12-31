# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""T-Head FP8 GEMM with fused vector, tiled and decode-once paths."""

import logging

import torch
import triton
import triton.language as tl

from flag_train.deepspeed.fp8_gemm_triton import _launch, _validate
from flag_train.runtime import torch_device_fn
from flag_train.utils import libentry

__all__ = ["fp8_gemm_triton"]

logger = logging.getLogger(__name__)


@triton.jit
def _dequantize(codes, scales, DTYPE: tl.constexpr):
    # All 256 custom E4M3 values are exact in BF16. Apply the scale in
    # FP32, then round once to the activation dtype (BF16 or FP16).
    codes = codes.to(tl.uint16)
    bits = (((codes & 0x80) << 8) | ((codes & 0x7F) << 4)) + 0x3C00
    values = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    return (values * scales[:, None]).to(DTYPE)


@libentry()
@triton.jit
def _decode_fp8(W, S, D):
    groups = tl.program_id(0) * 32 + tl.arange(0, 32)
    offsets = groups[:, None] * 128 + tl.arange(0, 128)[None, :]
    codes = tl.load(W + offsets)
    scales = tl.load(S + groups)
    tl.store(D + offsets, _dequantize(codes, scales, D.dtype.element_ty))


@libentry()
@triton.jit
def _gemv(
    X, W, S, Y, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    acc = tl.zeros((BK, BN), tl.float32)
    for block in range(K // BK):
        kk = block * BK + tl.arange(0, BK)
        x = tl.load(X + kk).to(tl.float32)
        codes = tl.load(W + kk[:, None] * N + cols[None, :])
        scales = tl.load(S + kk * (N // 128) + pid * BN // 128)
        w = _dequantize(codes, scales, X.dtype.element_ty)
        acc += x[:, None] * w.to(tl.float32)
    tl.store(Y + cols, tl.sum(acc, axis=0))


def fp8_gemm_triton(inp, weight, scale, quantization_group_size):
    """Use GEMV for one row and amortize decoding across larger batches."""
    logger.debug("TRAIN_THEAD FP8_GEMM_TRITON")
    _validate(inp, weight, scale, quantization_group_size)
    m, k = inp.shape
    n = weight.shape[1]
    # The unmasked kernels need complete groups, tiles and 32-bit offsets.
    if (
        k > 0
        and n > 0
        and k % 128 == 0
        and n % 128 == 0
        and quantization_group_size == 128
        and k * n < 2**31
    ):
        if m == 1 and inp.stride(1) == 1:
            # No padded M tile or materialized weight for a single token.
            with torch_device_fn.device(inp.device):
                out = torch.empty((1, n), dtype=inp.dtype, device=inp.device)
                _gemv[(n // 64,)](
                    inp, weight, scale, out, k, n, 64, 64, num_warps=16, num_stages=2
                )
                return out
        if m > 32:
            # Decode once per call. K and N alignment guarantees complete
            # blocks of 32 groups, including the last program.
            with torch_device_fn.device(inp.device):
                decoded = torch.empty((k, n), dtype=inp.dtype, device=inp.device)
                _decode_fp8[(k * n // 4096,)](
                    weight, scale, decoded, num_warps=2, num_stages=1
                )
                return torch.matmul(inp, decoded)
        if 1 < m <= 32:
            bm = 16 if m <= 16 else 32
            return _launch(inp, weight, scale, 128, (bm, 64, 64, 4, 3))
    return _launch(inp, weight, scale, quantization_group_size)
