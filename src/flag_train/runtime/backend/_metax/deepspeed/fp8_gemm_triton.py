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
"""MetaX-tuned DeepSpeed FP8-weight GEMM, implemented entirely in Triton.

Same public contract and arithmetic as
``flag_train.deepspeed.fp8_gemm_triton``; only the schedule differs.

Two schedules are used, selected by row count:

* Small ``M`` keeps the fused kernel. Each tile lies inside one quantization
  group, so it loads one scale per k row and expands it with a runtime-zero
  column tile. The add keeps the dot operand a normal blocked tensor (the
  MetaX Triton backend cannot lower the generic rank-one broadcast) while the
  zero operand stops the compiler folding it back into that broadcast.
* Larger ``M`` decodes the weight once into a per-call bf16 buffer with a
  bandwidth-bound Triton pass, then runs a tiled Triton GEMM over the decoded
  weight. Decoding once per call beats re-decoding the weight for every
  M-tile, and the plain bf16 GEMM tiles are faster than the fused kernel's
  decode-in-the-loop schedule.

The decoded weight is a per-call workspace; nothing is cached, so a caller
that mutates the weight or scales sees the change on the next call.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_train.deepspeed.fp8_gemm_triton import _validate
from flag_train.runtime import torch_device_fn
from flag_train.utils import libentry
from flag_train.utils import triton_lang_extension as tle

__all__ = ["fp8_gemm_triton"]

logger = logging.getLogger(__name__)

_DEQUANT_BLOCK = 4096
_FUSED_MAX_M = 32


@libentry()
@triton.jit
def _fused_kernel(
    A,
    B,
    S,
    C,
    ZERO,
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
):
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
        # One scale per k row; ``ZERO`` is a runtime 0, so the column term is a
        # real (BK, BN) blocked tile instead of the broadcast this backend
        # cannot lower.
        scale_row = tl.load(
            S + kk[:, None] * (N // GROUP) + (pn * BN) // GROUP,
            kk[:, None] < K,
            other=0.0,
        )
        scales = scale_row + cols[None, :] * ZERO
        if IS_BF16:
            bits = (((code & 0x80) << 8) | ((code & 0x7F) << 4)) + 0x3C00
            value = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            weight = (value * scales).to(tl.bfloat16)
        else:
            bits = (((code & 0x80) << 8) | ((code & 0x7F) << 7)) + 0x2000
            value = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            weight = (value * scales).to(tl.float16)
        acc += tl.dot(a, weight)

    tl.store(
        C + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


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
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
):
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
        b = tl.load(
            B + kk[:, None] * N + cols[None, :],
            (kk[:, None] < K) & (cols[None, :] < N),
            other=0,
        )
        acc += tl.dot(a, b)

    tl.store(
        C + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def _fused_config(m):
    """``(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)`` for small ``M``."""
    if m <= 16:
        return 16, 128, 128, 8, 1
    return 32, 64, 64, 8, 3


def _gemm_config(m):
    """``(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)`` for the bf16 GEMM."""
    if m <= 64:
        return 64, 128, 64, 8, 2
    if m <= 128:
        return 128, 128, 64, 8, 2
    if m <= 256:
        return 128, 256, 16, 8, 4
    if m <= 1024:
        return 128, 128, 64, 8, 2
    return 128, 256, 16, 8, 4


def fp8_gemm_triton(inp, weight, scale, quantization_group_size):
    """Compute ``[M,K] @ [K,N]`` with fused FP8 decoding and FP32 accumulation.

    See the generic operator for the full contract; the result is numerically
    equivalent, with a per-call decoded weight between the two Triton stages.
    """
    logger.debug("TRAIN_METAX FP8_GEMM_TRITON")
    _validate(inp, weight, scale, quantization_group_size)
    m, k = inp.shape
    n = weight.shape[1]
    out = torch.empty((m, n), dtype=inp.dtype, device=inp.device)
    if m == 0 or n == 0:
        return out

    if m <= _FUSED_MAX_M:
        bm, bn, bk, warps, stages = _fused_config(m)
        # The fused kernel needs every tile inside one quantization group.
        aligned = n % quantization_group_size == 0 and (
            quantization_group_size % bn == 0
        )
        if aligned:
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            with torch_device_fn.device(inp.device):
                _fused_kernel[grid](
                    inp,
                    weight,
                    scale,
                    out,
                    0,  # runtime zero, not folded into the broadcast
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
                    num_warps=warps,
                    num_stages=stages,
                )
            return out

    numel = weight.numel()
    decoded = torch.empty((k, n), dtype=inp.dtype, device=inp.device)
    if numel:
        with torch_device_fn.device(inp.device):
            _dequant_kernel[(triton.cdiv(numel, _DEQUANT_BLOCK),)](
                weight,
                scale,
                decoded,
                numel,
                quantization_group_size,
                inp.dtype == torch.bfloat16,
                _DEQUANT_BLOCK,
                num_warps=4,
            )

    bm, bn, bk, warps, stages = _gemm_config(m)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    with torch_device_fn.device(inp.device):
        _gemm_kernel[grid](
            inp,
            decoded,
            out,
            m,
            n,
            k,
            inp.stride(0),
            inp.stride(1),
            bm,
            bn,
            bk,
            8,
            num_warps=warps,
            num_stages=stages,
        )
    return out
