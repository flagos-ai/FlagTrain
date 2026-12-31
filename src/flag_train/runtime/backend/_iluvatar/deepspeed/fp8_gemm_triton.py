# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FP8-weight GEMM for the Iluvatar BI-V150."""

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
def _decode(codes, scales, DTYPE: tl.constexpr):
    # BF16 represents all custom E4M3 codes exactly. Apply the group scale
    # in FP32 before rounding to the activation dtype.
    codes = codes.to(tl.uint16)
    bits = (((codes & 0x80) << 8) | ((codes & 0x7F) << 4)) + 0x3C00
    values = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    return (values * scales[:, None]).to(DTYPE)


@libentry()
@triton.jit
def _decode_weights(W, S, D):
    groups = tl.program_id(0) * 8 + tl.arange(0, 8)
    offsets = groups[:, None] * 128 + tl.arange(0, 128)[None, :]
    codes = tl.load(W + offsets)
    scales = tl.load(S + groups)
    tl.store(D + offsets, _decode(codes, scales, D.dtype.element_ty))


@libentry()
@triton.jit
def _gemv(X, W, S, Y, K: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * 128 + tl.arange(0, 128)
    acc = tl.zeros((64, 128), tl.float32)
    for block in range(K // 64):
        kk = block * 64 + tl.arange(0, 64)
        x = tl.load(X + kk).to(tl.float32)
        codes = tl.load(W + kk[:, None] * N + cols[None, :])
        scales = tl.load(S + kk * (N // 128) + pid)
        w = _decode(codes, scales, X.dtype.element_ty)
        acc += x[:, None] * w.to(tl.float32)
    tl.store(Y + cols, tl.sum(acc, axis=0))


def fp8_gemm_triton(inp, weight, scale, quantization_group_size):
    """Choose GEMV, fused tiles or decode followed by device GEMM."""
    logger.debug("TRAIN_ILUVATAR FP8_GEMM_TRITON")
    _validate(inp, weight, scale, quantization_group_size)
    m, k = inp.shape
    n = weight.shape[1]
    # Both unmasked kernels need complete tiles and 32-bit weight offsets.
    if (
        m > 0
        and k > 0
        and n > 0
        and k % 128 == 0
        and n % 128 == 0
        and quantization_group_size == 128
        and k * n < 2**31
    ):
        # For a single row tile and large weights, fusing avoids writing
        # and rereading a full decoded matrix. Use one pipeline stage.
        if 1 < m <= 64 and k * n >= 2**25:
            bm = max(16, triton.next_power_of_2(m))
            return _launch(inp, weight, scale, 128, (bm, 128, 32, 8, 1))
        with torch_device_fn.device(inp.device):
            if m == 1 and inp.stride(1) == 1:
                out = torch.empty((1, n), dtype=inp.dtype, device=inp.device)
                _gemv[(n // 128,)](
                    inp, weight, scale, out, k, n, num_warps=8, num_stages=1
                )
                return out
            decoded = torch.empty((k, n), dtype=inp.dtype, device=inp.device)
            _decode_weights[(k * n // 1024,)](
                weight, scale, decoded, num_warps=2, num_stages=1
            )
            return torch.matmul(inp, decoded)

    # Full scale indexing can exceed the 128 KiB shared memory limit.
    config = (16 if m <= 16 else 32, 32, 32, 4, 2)
    return _launch(inp, weight, scale, quantization_group_size, config)
