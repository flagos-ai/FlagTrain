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


"""TransformerEngine mask-map unpermute for ordinary floating tensors."""

import torch
import triton
import triton.language as tl

from flag_train.megatron._autograd import with_backward
from flag_train.runtime import torch_device_fn

__all__ = ["moe_unpermute_mask_map"]


@triton.jit
def _unpermute_kernel(
    inp_ptr,
    rid_ptr,
    prob_ptr,
    pad_ptr,
    out_ptr,
    E: tl.constexpr,
    H: tl.constexpr,
    rid_s0,
    rid_s1,
    inp_s0,
    inp_s1,
    prob_s0,
    prob_s1,
    out_s0,
    out_s1,
    num_hb,
    HAS_PROBS: tl.constexpr,
    HAS_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_h = pid % num_hb
    t = pid // num_hb
    t64 = t.to(tl.int64)

    row = rid_ptr + t64 * rid_s0
    c = tl.load(row + (2 * E) * rid_s1)
    c = tl.minimum(tl.maximum(c, 0), E)

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = h < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for j in range(0, c):
        a = tl.load(row + j * rid_s1)
        e = tl.load(row + (E + j) * rid_s1)
        if HAS_PAD:
            a = a + tl.load(pad_ptr + e)
        v = tl.load(
            inp_ptr + a.to(tl.int64) * inp_s0 + h * inp_s1, mask=hmask, other=0.0
        )
        if HAS_PROBS:
            w = tl.load(prob_ptr + t64 * prob_s0 + e.to(tl.int64) * prob_s1)
            acc += v.to(tl.float32) * w.to(tl.float32)
        else:
            acc += v.to(tl.float32)

    tl.store(
        out_ptr + t64 * out_s0 + h * out_s1,
        acc.to(out_ptr.dtype.element_ty),
        mask=hmask,
    )


@triton.jit
def _unpermute_backward(
    dout,
    inp,
    rows,
    probs,
    pads,
    dx,
    dp,
    E: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    row = rows + token * (2 * E + 1)
    count = tl.load(row + 2 * E)
    for j in range(count):
        dst = tl.load(row + j).to(tl.int64)
        expert = tl.load(row + E + j)
        if pads is not None:
            dst += tl.load(pads + expert)
        weight = 1.0
        if probs is not None:
            weight = tl.load(probs + token * E + expert).to(tl.float32)
        dot = tl.zeros([BLOCK], tl.float32)
        for offset in range(0, H, BLOCK):
            cols = offset + tl.arange(0, BLOCK)
            grad = tl.load(dout + token * H + cols, cols < H, 0.0).to(tl.float32)
            tl.store(dx + dst * H + cols, grad * weight, cols < H)
            if dp is not None:
                value = tl.load(inp + dst * H + cols, cols < H, 0.0)
                dot += grad * value.to(tl.float32)
        if dp is not None:
            tl.store(dp + token * E + expert, tl.sum(dot, 0))


class _Unpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel, inp, rows, probs, n, e, h, pads):
        ctx.save_for_backward(
            inp if ctx.needs_input_grad[3] else None, rows, probs, pads
        )
        ctx.shape = inp.shape
        ctx.experts = e
        return kernel(inp, rows, probs, n, e, h, pads)

    @staticmethod
    def backward(ctx, dout):
        inp, rows, probs, pads = ctx.saved_tensors
        dx = dout.new_zeros(ctx.shape)
        dp = (
            torch.zeros_like(probs, memory_format=torch.contiguous_format)
            if inp is not None
            else None
        )
        if dx.numel() and dout.numel():
            n, h = dout.shape
            with torch_device_fn.device(dx.device):
                _unpermute_backward[(n,)](
                    dout.contiguous(),
                    inp.contiguous() if inp is not None else None,
                    rows.contiguous(),
                    probs.contiguous() if probs is not None else None,
                    pads.contiguous() if pads is not None else None,
                    dx,
                    dp,
                    ctx.experts,
                    h,
                    min(1024, triton.next_power_of_2(h)),
                )
        return None, dx, None, dp, None, None, None, None


@with_backward(_Unpermute, 0, 2)
def moe_unpermute_mask_map(
    inp, row_id_map, merging_probs, num_tokens, num_experts, hidden_size, pad_offsets
):
    if not inp.numel():
        return inp.clone()
    out = inp.new_empty((num_tokens, hidden_size))
    if not out.numel():
        return out

    has_probs = merging_probs is not None
    has_pad = pad_offsets is not None
    prob = merging_probs if has_probs else out
    pad = pad_offsets.contiguous() if has_pad else out
    block_h = max(64, min(1024, triton.next_power_of_2(hidden_size)))
    num_hb = triton.cdiv(hidden_size, block_h)
    with torch_device_fn.device(inp.device):
        _unpermute_kernel[(num_tokens * num_hb,)](
            inp,
            row_id_map,
            prob,
            pad,
            out,
            num_experts,
            hidden_size,
            row_id_map.stride(0),
            row_id_map.stride(1),
            inp.stride(0),
            inp.stride(1),
            prob.stride(0) if has_probs else 0,
            prob.stride(1) if has_probs else 0,
            out.stride(0),
            out.stride(1),
            num_hb,
            HAS_PROBS=has_probs,
            HAS_PAD=has_pad,
            BLOCK_H=block_h,
            num_warps=4,
        )
    return out
