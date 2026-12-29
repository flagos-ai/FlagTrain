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
"""Ascend WF6-AF16 linear.

The generic implementation is ``flag_train.deepspeed.cuda_wf6af16_linear`` and is
what every backend without an override runs. None of it survives this
backend's compiler (BiShengHIR, CANN 9.0, measured on a 910B4):

* the WIDE_LOAD path casts the uint8 packed-weight pointers to
  ``tl.pointer_type(tl.uint32)``; BiShengHIR rejects the bitwidth-widening
  pointer cast outright (``Casting pointers with unmatched bitwidth!``), and
  uint32 is not a hardware dtype on A2/A3 at all. Worse, the generic wrapper's
  heuristic turns WIDE_LOAD on for exactly the decode token range, so the
  generic path crashes at *compile* time precisely on the shapes it was tuned
  to accelerate.
* the byte path compiles only at BLOCK_K=32 (anything larger blows the 192 KB
  unified buffer: the dequant chain's many (BLOCK_M, BLOCK_K) intermediates
  are each materialized, and multi-buffering doubles them) and then
  *miscomputes*: ``code = (top2 << 4) | low4`` combines two tensors that carry
  different ``tl.interleave`` layouts, and the layout conversion BiShengHIR
  inserts for the ``|`` (or ``+``) scrambles the values -- each operand stored
  on its own is correct, the combination is garbage.

There are three Ascend paths:

* **Large weights, prefill tokens.** The generic-style fused kernel
  dequantizes a weight tile inside every (m, n) program, so prefill shapes
  repeat the whole weight decode once per token tile, and on Ascend the
  decode-sized tiles additionally run far below HBM bandwidth because each
  program is tiny. This backend instead runs a persistent dequant kernel that
  converts the packed weights to a plain row-major fp16 matrix once, followed
  by a standard fp16 GEMM kernel. The dequant kernel keeps a tile's four K
  streams in flight, converts each 6-bit code through the shared exact-fp16
  ``_dequant_fp6`` helper, and packs pairs of fp16 outputs into int32 stores
  with ``tl.join`` so the result is contiguous without the miscompiling
  interleave-combine path. Its persistent loop runs ``CORE_NUM`` programs
  (queried from the device; 40 on a 910B4) because on Ascend each extra
  program costs roughly as much as a small tile, so the loop amortizes that
  cost over the whole weight. Weight rows are processed in chunks that cap the
  fp16 scratch buffer (see ``_FAST_PATH_MAX_WEIGHT_ELEMS``). The fp16 GEMM
  then uses one ``tl.dot`` per K tile over the contiguous matrix, avoiding both
  the four tiny per-stream dots and the stride-4 activation loads that are
  pathologically slow on this backend.

* **Large weights, decode tokens (<= ``_DECODE_MAX_TOKENS``).** For decode the
  row-major interleave in the dequant kernel costs nearly as much as the
  conversion itself, and the GEMM only consumes the weights once. The decode
  path instead keeps the four K-streams as separate contiguous fp16 planes
  (``[4, M, K/4]``), splits the small activation into matching planes once, and
  runs a four-stream GEMM. The dequant kernel still uses the shared
  ``_dequant_fp6`` helper and writes each stream with a contiguous store, so it
  avoids the interleave entirely; the combined weight and activation stream
  scratch is capped at 256 MiB (larger decode weights fall back to the chunked
  row-major path).

* **Small weights.** A direct fused kernel avoids the extra fp16 weight buffer
  and second launch for tensors below the fast-path threshold. Its autotune
  space is what measured correct on a 910B4 (per-config sweep with autotune
  bypassed -- autotune scores speed, not correctness, and a miscompiling
  config would surface only on whichever shape selects it); the benchmarked
  large shapes do not use it. It restructures the unpack into four
  interleave-free K-streams: the four columns packed into each 2-bit-slice
  byte are treated as four separate K-streams end to end, no ``tl.interleave``
  appears, it uses the same ``_dequant_fp6`` helper as the fast path, and the
  split-K plumbing and reduction kernel are the generic code's. The split-K
  choice is Ascend's own: powers of two keep every slice byte-aligned by
  construction, with the same slice-length floor as the generic launcher.

Registration is by name. ``_ascend/deepspeed/__init__.py`` re-exports this
module's ``cuda_wf6af16_linear``, and ``SpecOpRegistrar`` writes it over the
same-named generic function in ``flag_train.deepspeed`` when that package is
imported -- the namespace the tests and the benchmark read the operator from.
"""

import logging

import torch
import triton
import triton.language as tl

import flag_train
from flag_train.deepspeed.cuda_wf6af16_linear import cuda_wf6af16_split_k_reduce_kernel
from flag_train.runtime import torch_device_fn
from flag_train.runtime.backend._ascend.utils import CORE_NUM
from flag_train.utils import libentry
from flag_train.utils import triton_lang_extension as tle

__all__ = ["cuda_wf6af16_linear"]

logger = logging.getLogger(__name__)


def _gemm_configs():
    """Autotune candidates for the small-weight direct fused kernel.

    These are used only below ``_FAST_PATH_MIN_WEIGHT_ELEMS``; larger weights
    go through the persistent dequant + fp16 GEMM path. Every candidate was
    verified correct on a 910B4. The (128, 128) tile exceeds the 192 KiB
    unified buffer (~312 KiB needed by this kernel's dequant intermediates), so
    it is not in the active space. The (16, 16) entry keeps tiny shapes off the
    big tiles' masked-overhead path. Every candidate keeps BLOCK_K=64: the four
    stream dots each reduce over BLOCK_K // 4 = 16 columns, the cube unit's
    minimum, and larger BLOCK_K only grows the unified-buffer footprint without
    widening the tiny-shape path.
    """
    configs = []
    for block_m, block_n, block_k, warps, stages in [
        (128, 16, 64, 4, 1),
        (128, 32, 64, 4, 1),
        (128, 64, 64, 4, 1),
        (64, 64, 64, 4, 2),
        (16, 16, 64, 4, 1),
    ]:
        configs.append(
            triton.Config(
                {"BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k},
                num_warps=warps,
                num_stages=stages,
            )
        )
    return configs


@triton.jit
def _dequant_fp6(code):
    """FP6-E3M2 code to fp16: sign * 2**(e-3) * (1 + m/4), subnormals m*2^-4.

    The signed power of two is constructed directly in fp16 bit form from the
    exponent field and multiplied by the exact fp16 factor (``m * 0.5`` for
    ``e == 0``, else ``1 + m * 0.25``). Every intermediate is exact in fp16, so
    the result matches the FP6-E3M2 value table bit for bit, including signed
    zero; multiplying by the fp16 scale afterwards has the same rounding as
    the CUDA kernel's __hmul chain. All three Ascend paths share this helper.
    """
    pc = code & 0x1C
    p_bits = ((pc + 0x30) << 8) | ((code << 10) & 0x8000)
    p = p_bits.to(tl.int16).to(tl.float16, bitcast=True)
    m = (code & 3).to(tl.float16)
    factor = tl.where(pc == 0, m * 0.5, 1.0 + m * 0.25)
    return p * factor


@triton.jit
def _pack_fp16_pair(lo, hi):
    """Pack two fp16 values into one int32 word (lo in low 16 bits)."""
    lo_bits = lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi_bits = hi.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    return lo_bits | (hi_bits << 16)


@libentry()
@triton.jit
def _cuda_wf6af16_dequant_fp6_ascend_kernel(
    w2_ptr,
    w4_i16_ptr,
    scale_ptr,
    out_i32_ptr,
    M,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Persistent packed-FP6 to row-major fp16 weight conversion.

    ``weights_4bit`` is viewed as int16 so each group of four K columns loads
    one 16-bit word holding its two 4-bit bytes (little endian: even byte in
    the low half). ``out_i32_ptr`` is the fp16 destination viewed as int32:
    every 4-column group is two int32 words, written as one contiguous row
    slice after ``tl.join`` interleaves ``[w0,w1]`` and ``[w2,w3]``. The grid
    is persistent (``CORE_NUM`` programs) because a single tile is far cheaper
    than launching one program per tile on Ascend.
    """
    pid = tle.program_id(0)
    num_programs = tl.num_programs(0)
    K4 = K // 4
    num_tiles_m = tl.cdiv(M, BLOCK_M)
    num_tiles_g = tl.cdiv(K4, BLOCK_G)
    num_tiles = num_tiles_m * num_tiles_g
    om_l = tl.arange(0, BLOCK_M)
    og_l = tl.arange(0, BLOCK_G)

    for tile in range(pid, num_tiles, num_programs):
        pid_m = tile // num_tiles_g
        pid_g = tile % num_tiles_g
        offs_m = pid_m * BLOCK_M + om_l
        offs_g = pid_g * BLOCK_G + og_l
        m_mask = offs_m < M
        g_mask = offs_g < K4
        mask = m_mask[:, None] & g_mask[None, :]

        b2 = tl.load(
            w2_ptr + offs_m[:, None] * K4 + offs_g[None, :],
            mask=mask,
            other=0,
        )
        word = tl.load(
            w4_i16_ptr + offs_m[:, None] * K4 + offs_g[None, :],
            mask=mask,
            other=0,
        )
        scale = tl.load(scale_ptr + offs_m, mask=m_mask, other=0.0)[:, None]
        b2_i32 = b2.to(tl.int32)
        w4_i32 = word.to(tl.int32) & 0xFFFF

        codes0 = (((b2_i32 >> 6) & 3) << 4) | ((w4_i32 & 0xFF) >> 4)
        codes1 = (((b2_i32 >> 4) & 3) << 4) | (w4_i32 & 0xF)
        codes2 = (((b2_i32 >> 2) & 3) << 4) | ((w4_i32 >> 12) & 0xF)
        codes3 = ((b2_i32 & 3) << 4) | ((w4_i32 >> 8) & 0xF)

        w0 = _dequant_fp6(codes0) * scale
        w1 = _dequant_fp6(codes1) * scale
        w2 = _dequant_fp6(codes2) * scale
        w3 = _dequant_fp6(codes3) * scale

        packed01 = _pack_fp16_pair(w0, w1)
        packed23 = _pack_fp16_pair(w2, w3)
        packed = tl.reshape(tl.join(packed01, packed23), (BLOCK_M, 2 * BLOCK_G))
        offs_out = 2 * pid_g * BLOCK_G + tl.arange(0, 2 * BLOCK_G)
        tl.store(
            out_i32_ptr + offs_m[:, None] * (K // 2) + offs_out[None, :],
            packed,
            mask=m_mask[:, None] & (offs_out[None, :] < K // 2),
        )


@libentry()
@triton.jit
def _cuda_wf6af16_linear_fp16_gemm_ascend_kernel(
    out_ptr,
    a_ptr,
    w_ptr,
    out_stride,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Row-major fp16 GEMM ``output = hidden @ weight^T`` for the fast path.

    ``M`` is the number of output channels in this call and ``out_stride``
    the full output row stride (``tokens x out_channels`` output, possibly
    sliced along columns when weights are processed in chunks). ``K`` remains
    the weight row stride for ``w_ptr`` and the activation row stride.
    """
    pid = tle.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        a = tl.load(
            a_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(w), acc)

    tl.store(
        out_ptr + offs_n[:, None] * out_stride + offs_m[None, :],
        acc.to(tl.float16),
        mask=n_mask[:, None] & m_mask[None, :],
    )


@libentry()
@triton.jit
def _cuda_wf6af16_dequant_streams_ascend_kernel(
    w2_ptr,
    w4_i16_ptr,
    scale_ptr,
    out_ptr,
    M,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Persistent packed-FP6 to four K-stream fp16 planes for decode shapes.

    The output is ``[4, M, K / 4]`` contiguous fp16, where plane ``i`` holds
    weight columns ``4*q + i``. Each weight is dequantized and scale-multiplied
    exactly once, but the four streams stay separate instead of being
    interleaved back into row-major order: on Ascend a plain strided store is
    pathologically slow, and the ``tl.join`` interleave needed for row-major
    output costs nearly as much as the decode itself. The stream GEMM consumes
    the four planes directly.
    """
    pid = tle.program_id(0)
    num_programs = tl.num_programs(0)
    K4 = K // 4
    num_tiles_m = tl.cdiv(M, BLOCK_M)
    num_tiles_g = tl.cdiv(K4, BLOCK_G)
    num_tiles = num_tiles_m * num_tiles_g
    plane_stride = M * K4
    om_l = tl.arange(0, BLOCK_M)
    og_l = tl.arange(0, BLOCK_G)

    for tile in range(pid, num_tiles, num_programs):
        pid_m = tile // num_tiles_g
        pid_g = tile % num_tiles_g
        offs_m = pid_m * BLOCK_M + om_l
        offs_g = pid_g * BLOCK_G + og_l
        m_mask = offs_m < M
        g_mask = offs_g < K4
        mask = m_mask[:, None] & g_mask[None, :]

        b2 = tl.load(
            w2_ptr + offs_m[:, None] * K4 + offs_g[None, :],
            mask=mask,
            other=0,
        )
        word = tl.load(
            w4_i16_ptr + offs_m[:, None] * K4 + offs_g[None, :],
            mask=mask,
            other=0,
        )
        scale = tl.load(scale_ptr + offs_m, mask=m_mask, other=0.0)[:, None]
        b2_i32 = b2.to(tl.int32)
        w4_i32 = word.to(tl.int32)

        codes0 = ((b2_i32 >> 2) & 0x30) | ((w4_i32 >> 4) & 0xF)
        codes1 = (b2_i32 & 0x30) | (w4_i32 & 0xF)
        codes2 = ((b2_i32 << 2) & 0x30) | ((w4_i32 >> 12) & 0xF)
        codes3 = ((b2_i32 << 4) & 0x30) | ((w4_i32 >> 8) & 0xF)

        offs_out = offs_m[:, None] * K4 + offs_g[None, :]
        tl.store(
            out_ptr + offs_out,
            _dequant_fp6(codes0) * scale,
            mask=mask,
        )
        tl.store(
            out_ptr + plane_stride + offs_out,
            _dequant_fp6(codes1) * scale,
            mask=mask,
        )
        tl.store(
            out_ptr + 2 * plane_stride + offs_out,
            _dequant_fp6(codes2) * scale,
            mask=mask,
        )
        tl.store(
            out_ptr + 3 * plane_stride + offs_out,
            _dequant_fp6(codes3) * scale,
            mask=mask,
        )


@libentry()
@triton.jit
def _cuda_wf6af16_prepack_activation_ascend_kernel(
    a_ptr,
    out_ptr,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Split activation ``[N, K]`` into the same four fp16 K-stream planes."""
    pid = tle.program_id(0)
    num_programs = tl.num_programs(0)
    K4 = K // 4
    num_tiles_n = tl.cdiv(N, BLOCK_N)
    num_tiles_g = tl.cdiv(K4, BLOCK_G)
    num_tiles = num_tiles_n * num_tiles_g
    plane_stride = N * K4
    on_l = tl.arange(0, BLOCK_N)
    ok_l = tl.arange(0, 4 * BLOCK_G)

    for tile in range(pid, num_tiles, num_programs):
        pid_n = tile // num_tiles_g
        pid_g = tile % num_tiles_g
        offs_n = pid_n * BLOCK_N + on_l
        offs_k = 4 * pid_g * BLOCK_G + ok_l
        n_mask = offs_n < N
        k_mask = offs_k < K
        v = tl.load(
            a_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        # Reshape [N, G*4] -> [N, G, 2, 2] and split last two bits:
        # (a, b) maps to stream 2*a + b (w0, w1, w2, w3).
        t = tl.reshape(v, (BLOCK_N, BLOCK_G, 2, 2))
        even, odd = tl.split(t)
        w0, w2 = tl.split(even)
        w1, w3 = tl.split(odd)
        offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mask = n_mask[:, None] & (offs_g[None, :] < K4)
        offs_out = offs_n[:, None] * K4 + offs_g[None, :]
        tl.store(out_ptr + offs_out, w0, mask=mask)
        tl.store(out_ptr + plane_stride + offs_out, w1, mask=mask)
        tl.store(out_ptr + 2 * plane_stride + offs_out, w2, mask=mask)
        tl.store(out_ptr + 3 * plane_stride + offs_out, w3, mask=mask)


@libentry()
@triton.jit
def _cuda_wf6af16_linear_stream_gemm_ascend_kernel(
    out_ptr,
    a_ptr,
    w_ptr,
    M,
    N,
    K4,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Stream-plane fp16 GEMM for decode shapes: ``output = hidden @ W^T``."""
    pid = tle.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    w_plane_stride = M * K4
    a_plane_stride = N * K4

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, K4, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K4
        for stream in tl.static_range(4):
            w = tl.load(
                w_ptr
                + stream * w_plane_stride
                + offs_m[:, None] * K4
                + offs_k[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a = tl.load(
                a_ptr
                + stream * a_plane_stride
                + offs_n[:, None] * K4
                + offs_k[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, tl.trans(w), acc)

    tl.store(
        out_ptr + offs_n[:, None] * M + offs_m[None, :],
        acc.to(tl.float16),
        mask=n_mask[:, None] & m_mask[None, :],
    )


@triton.jit
def _cuda_wf6af16_linear_gemm_ascend(
    out_ptr,
    a_ptr,
    w2_ptr,
    w4_ptr,
    scale_ptr,
    M,
    N,
    K,
    split_k,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K_MODE: tl.constexpr,
):
    """One tile of ``C = (W * scales) @ A^T`` with FP6 weights unpacked inline.

    Same contract as the generic
    ``flag_train.deepspeed.cuda_wf6af16_linear._cuda_wf6af16_linear_gemm`` minus the
    WIDE_LOAD path; the unpack is restructured into four interleave-free
    K-streams (see the module docstring). ``W`` is the packed FP6 weight
    ``[M, K]`` (2-bit + 4-bit slices), ``A`` the fp16 activation ``[N, K]``
    and ``C`` the fp16 output ``[N, M]``. With ``SPLIT_K_MODE`` each program
    covers a ``K / split_k`` slice and writes its fp32 partial to ``out_ptr``
    viewed as workspace ``[split_k, N, M]``; a follow-up reduction kernel
    produces the fp16 result.
    """
    pid = tle.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_k = pid % split_k
    pid_mn = pid // split_k
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    k_per_split = K // split_k  # the wrapper guarantees split_k divides K
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    scale = tl.load(scale_ptr + offs_m, mask=m_mask, other=0.0)

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        # The four columns packed into each 2-bit-slice byte are one K-stream
        # each; the loop walks them a quarter-tile (BLOCK_K // 4 columns) at a
        # time. offs_q is the first column of each 4-column group.
        offs_q = k0 + 4 * tl.arange(0, BLOCK_K // 4)

        # Unpack stream i's 6-bit codes (see the module docstring). The 2-bit
        # slice is one byte per 4 columns; the 4-bit slice's even bytes hold
        # the low nibbles of the first two of those columns and the odd bytes
        # the last two. Garbage codes from tail bytes beyond k_end are
        # harmless: the matching activation lanes are masked to zero, so the
        # dot cancels them.
        offs_b2 = k0 // 4 + tl.arange(0, BLOCK_K // 4)
        b2 = tl.load(
            w2_ptr + offs_m[:, None] * (K // 4) + offs_b2[None, :],
            mask=m_mask[:, None] & (offs_b2[None, :] * 4 < k_end),
            other=0,
        ).to(tl.int32)
        offs_b4 = k0 // 2 + 2 * tl.arange(0, BLOCK_K // 4)
        b4e = tl.load(
            w4_ptr + offs_m[:, None] * (K // 2) + offs_b4[None, :],
            mask=m_mask[:, None] & (offs_b4[None, :] * 2 < k_end),
            other=0,
        ).to(tl.int32)
        b4o = tl.load(
            w4_ptr + offs_m[:, None] * (K // 2) + offs_b4[None, :] + 1,
            mask=m_mask[:, None] & (offs_b4[None, :] * 2 + 2 < k_end),
            other=0,
        ).to(tl.int32)

        w0 = _dequant_fp6((((b2 >> 6) & 0x3) << 4) | ((b4e >> 4) & 0xF))
        w1 = _dequant_fp6((((b2 >> 4) & 0x3) << 4) | (b4e & 0xF))
        w2 = _dequant_fp6((((b2 >> 2) & 0x3) << 4) | ((b4o >> 4) & 0xF))
        w3 = _dequant_fp6(((b2 & 0x3) << 4) | (b4o & 0xF))
        w0 = w0 * scale[:, None]
        w1 = w1 * scale[:, None]
        w2 = w2 * scale[:, None]
        w3 = w3 * scale[:, None]

        a0 = tl.load(
            a_ptr + offs_n[:, None] * K + offs_q[None, :],
            mask=n_mask[:, None] & (offs_q[None, :] < k_end),
            other=0.0,
        )
        a1 = tl.load(
            a_ptr + offs_n[:, None] * K + offs_q[None, :] + 1,
            mask=n_mask[:, None] & (offs_q[None, :] + 1 < k_end),
            other=0.0,
        )
        a2 = tl.load(
            a_ptr + offs_n[:, None] * K + offs_q[None, :] + 2,
            mask=n_mask[:, None] & (offs_q[None, :] + 2 < k_end),
            other=0.0,
        )
        a3 = tl.load(
            a_ptr + offs_n[:, None] * K + offs_q[None, :] + 3,
            mask=n_mask[:, None] & (offs_q[None, :] + 3 < k_end),
            other=0.0,
        )

        acc = tl.dot(a0, tl.trans(w0), acc)
        acc = tl.dot(a1, tl.trans(w1), acc)
        acc = tl.dot(a2, tl.trans(w2), acc)
        acc = tl.dot(a3, tl.trans(w3), acc)

    if SPLIT_K_MODE:
        tl.store(
            out_ptr + pid_k * N * M + offs_n[:, None] * M + offs_m[None, :],
            acc,
            mask=n_mask[:, None] & m_mask[None, :],
        )
    else:
        tl.store(
            out_ptr + offs_n[:, None] * M + offs_m[None, :],
            acc.to(tl.float16),
            mask=n_mask[:, None] & m_mask[None, :],
        )


# The bare JIT function above is wrapped with the small-weight direct-path
# autotune space; the test suite reads the configs back off this object.
cuda_wf6af16_linear_kernel = libentry()(
    triton.autotune(
        configs=_gemm_configs(),
        key=["M", "N", "K", "split_k"],
    )(_cuda_wf6af16_linear_gemm_ascend)
)


# Weight sizes at or above this threshold take the two-kernel path (persistent
# dequant + fp16 GEMM); below it the direct fused kernel avoids the scratch
# buffer and second launch. The benchmark shapes are all >= 16M elements.
_FAST_PATH_MIN_WEIGHT_ELEMS = 1 << 20
# The fast paths materialize fp16 scratch, so cap it at 256 MiB. The row-major
# path chunks weight rows so its weight buffer holds at most this many fp16
# elements; the decode stream path requires weight_elems + tokens * in_channels
# <= this limit so its weight and activation stream buffers stay within the
# same 256 MiB combined budget.
_FAST_PATH_MAX_WEIGHT_ELEMS = 1 << 27
_DECODE_MAX_TOKENS = 32
_PREPACK_BLOCK_G = 128
_STREAM_GEMM_BLOCK_K = 128
# Largest dequant tile that fits the 192 KiB unified buffer on Ascend910B/A2/A3
# (BLOCK_M * BLOCK_G == 2048 groups; four fp16 streams plus int32 packing
# intermediates). The kernel grid is capped by the device's CORE_NUM, and the
# host narrows BLOCK_G for shallow K.
_DEQUANT_BLOCK_M = 4
_DEQUANT_BLOCK_G = 512


def _pick_split_k(tokens, out_channels, in_channels):
    """Ascend split-K choice for the small-weight direct path, 1 above 64 tokens.

    Uses split-K 16 for up to 16 tokens and 8 for the next decode range, halving
    until the slice starts on a byte-aligned 4-column boundary and is at least
    64 columns long. Powers of two keep every folded weight byte aligned; the
    constraints mirror the generic launcher's (four codes per byte, plus a
    floor on slice length so the follow-up reduction does not eat the win).
    """
    if tokens > 64:
        return 1
    split_k = 16 if tokens <= 16 else 8
    while split_k > 1 and (
        in_channels % (split_k * 4) != 0 or in_channels // split_k < 64
    ):
        split_k //= 2
    return split_k


def cuda_wf6af16_linear(
    output,
    hidden_states,
    weights_2bit,
    weights_4bit,
    scale,
    out_channels=None,
    tokens=None,
    in_channels=None,
):
    """FP6-weight FP16-activation linear: ``output = hidden @ (W * scale)^T``.

    Same contract as the generic ``flag_train.deepspeed.cuda_wf6af16_linear``.
    Large prefill weights take the persistent dequant + fp16 GEMM path, decode
    weights use the four-stream decode path, and small weights use the direct
    fused kernel with an inferred split-K factor (see the module docstring).
    """
    logger.debug("TRAIN_ASCEND CUDA_WF6AF16_LINEAR")

    assert hidden_states.dtype == torch.float16, "activations must be fp16"
    assert output.dtype == torch.float16, "output must be fp16"
    assert scale.dtype == torch.float16, "scales must be fp16"
    assert weights_2bit.dtype == torch.uint8 and weights_4bit.dtype == torch.uint8
    assert (
        hidden_states.device.type == flag_train.device
    ), f"cuda_wf6af16_linear only supports {flag_train.device} tensors"
    for tensor in (output, weights_2bit, weights_4bit, scale):
        assert (
            tensor.device == hidden_states.device
        ), "cuda_wf6af16_linear requires all tensors on the same device"

    tokens = tokens if tokens is not None else hidden_states.shape[0]
    in_channels = in_channels if in_channels is not None else hidden_states.shape[1]
    out_channels = out_channels if out_channels is not None else scale.shape[0]

    assert hidden_states.shape == (tokens, in_channels)
    assert output.shape == (tokens, out_channels)
    assert in_channels % 4 == 0, "in_channels must be a multiple of 4"
    assert weights_2bit.shape == (out_channels, in_channels // 4)
    assert weights_4bit.shape == (out_channels, in_channels // 2)
    # The kernel indexes raw pointers with row-major strides.
    for t in (output, hidden_states, weights_2bit, weights_4bit, scale):
        assert t.is_contiguous(), "cuda_wf6af16_linear requires contiguous tensors"

    if tokens == 0 or out_channels == 0:
        return output

    weight_elems = out_channels * in_channels
    use_fast_path = (
        weight_elems >= _FAST_PATH_MIN_WEIGHT_ELEMS
        # weights_4bit is viewed as int16 below, which needs an even-aligned
        # storage offset; a contiguous slice can still start on an odd byte.
        and weights_4bit.data_ptr() % 2 == 0
        and in_channels <= _FAST_PATH_MAX_WEIGHT_ELEMS
    )
    # For decode-sized token counts the row-major weight materialization spends
    # most of its time interleaving the four streams into one matrix. Keep the
    # streams separate instead: dequant writes four contiguous planes, the
    # small activation is split into matching planes once, and one stream GEMM
    # consumes them. Bound both scratch buffers by the same 256 MiB cap.
    use_stream_path = (
        use_fast_path
        and tokens <= _DECODE_MAX_TOKENS
        and weight_elems + tokens * in_channels <= _FAST_PATH_MAX_WEIGHT_ELEMS
    )

    with torch_device_fn.device(hidden_states.device):
        if use_stream_path:
            k_groups = in_channels // 4
            w_stream = torch.empty(
                (4, out_channels, k_groups),
                dtype=torch.float16,
                device=hidden_states.device,
            )
            a_stream = torch.empty(
                (4, tokens, k_groups),
                dtype=torch.float16,
                device=hidden_states.device,
            )
            dequant_block_g = min(
                _DEQUANT_BLOCK_G,
                max(16, triton.next_power_of_2(k_groups)),
            )
            dequant_tiles = triton.cdiv(k_groups, dequant_block_g) * triton.cdiv(
                out_channels, _DEQUANT_BLOCK_M
            )
            _cuda_wf6af16_dequant_streams_ascend_kernel[
                (min(CORE_NUM, dequant_tiles),)
            ](
                weights_2bit,
                weights_4bit.view(torch.int16),
                scale,
                w_stream,
                out_channels,
                in_channels,
                BLOCK_M=_DEQUANT_BLOCK_M,
                BLOCK_G=dequant_block_g,
            )

            prepack_block_n = max(16, triton.next_power_of_2(tokens))
            prepack_block_g = min(
                _PREPACK_BLOCK_G,
                max(16, triton.next_power_of_2(k_groups)),
            )
            prepack_tiles = triton.cdiv(k_groups, prepack_block_g) * triton.cdiv(
                tokens, prepack_block_n
            )
            _cuda_wf6af16_prepack_activation_ascend_kernel[
                (min(CORE_NUM, prepack_tiles),)
            ](
                hidden_states,
                a_stream,
                tokens,
                in_channels,
                BLOCK_N=prepack_block_n,
                BLOCK_G=prepack_block_g,
            )

            stream_block_n = 16 if tokens <= 16 else 32
            stream_block_m = 256 if tokens <= 16 else 128
            gemm_grid = (
                triton.cdiv(out_channels, stream_block_m)
                * triton.cdiv(tokens, stream_block_n),
            )
            _cuda_wf6af16_linear_stream_gemm_ascend_kernel[gemm_grid](
                output,
                a_stream,
                w_stream,
                out_channels,
                tokens,
                k_groups,
                BLOCK_M=stream_block_m,
                BLOCK_N=stream_block_n,
                BLOCK_K=_STREAM_GEMM_BLOCK_K,
            )
        elif use_fast_path:
            max_rows = max(1, _FAST_PATH_MAX_WEIGHT_ELEMS // in_channels)
            chunk_rows = min(out_channels, max_rows)
            weight_fp16 = torch.empty(
                (chunk_rows, in_channels),
                dtype=torch.float16,
                device=hidden_states.device,
            )
            # Both views are zero-copy metadata changes: weights_4bit's row
            # holds K/2 bytes = K/4 int16 words, each a pair of 4-bit bytes;
            # weight_fp16's row holds K/2 int32 words, each a pair of fp16
            # outputs. K % 4 == 0 guarantees both divisions are exact.
            weight_fp16_i32 = weight_fp16.view(torch.int32)
            block_m = 128
            block_n = 64 if tokens <= 64 else 128
            block_k = 128
            for m_start in range(0, out_channels, chunk_rows):
                m_end = min(m_start + chunk_rows, out_channels)
                m_chunk = m_end - m_start
                w2_chunk = weights_2bit[m_start:m_end]
                w4_chunk = weights_4bit[m_start:m_end]
                scale_chunk = scale[m_start:m_end]
                k_groups = triton.cdiv(in_channels, 4)
                dequant_block_g = min(
                    _DEQUANT_BLOCK_G,
                    max(16, triton.next_power_of_2(k_groups)),
                )
                dequant_tiles = triton.cdiv(k_groups, dequant_block_g) * triton.cdiv(
                    m_chunk, _DEQUANT_BLOCK_M
                )
                dequant_grid = (min(CORE_NUM, dequant_tiles),)
                _cuda_wf6af16_dequant_fp6_ascend_kernel[dequant_grid](
                    w2_chunk,
                    w4_chunk.view(torch.int16),
                    scale_chunk,
                    weight_fp16_i32,
                    m_chunk,
                    in_channels,
                    BLOCK_M=_DEQUANT_BLOCK_M,
                    BLOCK_G=dequant_block_g,
                )

                gemm_grid = (
                    triton.cdiv(m_chunk, block_m) * triton.cdiv(tokens, block_n),
                )
                _cuda_wf6af16_linear_fp16_gemm_ascend_kernel[gemm_grid](
                    output[:, m_start:m_end],
                    hidden_states,
                    weight_fp16,
                    out_channels,
                    m_chunk,
                    tokens,
                    in_channels,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                )
        else:
            split_k = _pick_split_k(tokens, out_channels, in_channels)

            def grid(meta):
                return (
                    triton.cdiv(out_channels, meta["BLOCK_M"])
                    * triton.cdiv(tokens, meta["BLOCK_N"])
                    * split_k,
                )

            if split_k == 1:
                cuda_wf6af16_linear_kernel[grid](
                    output,
                    hidden_states,
                    weights_2bit,
                    weights_4bit,
                    scale,
                    out_channels,
                    tokens,
                    in_channels,
                    split_k,
                    SPLIT_K_MODE=False,
                )
            else:
                workspace = torch.empty(
                    (split_k, tokens, out_channels),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
                cuda_wf6af16_linear_kernel[grid](
                    workspace,
                    hidden_states,
                    weights_2bit,
                    weights_4bit,
                    scale,
                    out_channels,
                    tokens,
                    in_channels,
                    split_k,
                    SPLIT_K_MODE=True,
                )
                total = tokens * out_channels
                cuda_wf6af16_split_k_reduce_kernel[(triton.cdiv(total, 1024),)](
                    workspace,
                    output,
                    total,
                    split_k,
                    BLOCK_SIZE=1024,
                )

    return output
