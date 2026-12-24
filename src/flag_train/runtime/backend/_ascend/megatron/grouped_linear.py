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


"""Grouped linear for CANN, keeping TF32 conversion outside the GEMM."""

import torch
import triton
import triton.language as tl

from flag_train.megatron.grouped_linear import _round_tf32, _seq_from
from flag_train.runtime import torch_device_fn

__all__ = ["grouped_linear"]


@triton.jit
def _convert_kernel(src, dst, size, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(src + idx, idx < size, 0.0)
    tl.store(dst + idx, _round_tf32(values), idx < size)


def _operand(x):
    if x.dtype != torch.float32 or not x.numel():
        return x
    result = torch.empty_like(x, memory_format=torch.contiguous_format)
    with torch_device_fn.device(x.device):
        _convert_kernel[(triton.cdiv(x.numel(), 2048),)](
            x.contiguous(), result, x.numel(), 2048
        )
    return result


class _GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, splits, weights, biases):
        # CANN 9.0 cannot lower bitcast-rounded operands inside tl.dot.
        x, w = _operand(inp), _operand(weights)
        ctx.save_for_backward(x, w)
        ctx.splits = splits
        ctx.bias_dtype = None if biases is None else biases.dtype
        if not splits:
            return inp.new_empty((0, weights.size(1)))
        # Preserve the fused bias epilogue and round only once in FP16/BF16.
        return torch.cat(
            [
                (
                    torch.mm(chunk, w[i].T)
                    if biases is None
                    else torch.addmm(biases[i], chunk, w[i].T)
                )
                for i, chunk in enumerate(x.split(splits))
            ]
        )

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        dw = torch.empty_like(w, memory_format=torch.contiguous_format)
        splits = ctx.splits
        for i, (chunk, dy, out) in enumerate(
            zip(x.split(splits), _operand(grad).split(splits), dx.split(splits))
        ):
            if chunk.shape[0]:
                torch.mm(dy, w[i], out=out)
                torch.mm(dy.T, chunk, out=dw[i])
            else:
                dw[i].zero_()
        db = None
        if ctx.bias_dtype is not None and splits:
            db = torch.stack(
                [g.sum(0, dtype=ctx.bias_dtype) for g in grad.split(splits)]
            )
        elif ctx.bias_dtype is not None:
            db = w.new_empty(w.shape[:2], dtype=ctx.bias_dtype)
        return dx, None, dw, db


def grouped_linear(inp, m_splits, weights, biases=None):
    return _GroupedLinear.apply(inp, tuple(_seq_from(m_splits)), weights, biases)
