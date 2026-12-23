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

"""NVIDIA baseline for rms_mlp_gemm.

The baseline is DeepSpeed's fused ``RMSNorm + gated MLP`` used by inference:

    deepspeed.ops.op_builder.InferenceBuilder().load().rms_mlp_gemm_bf16
    (input, residual, weight_interm, weight_out, gamma, epsilon,
     q_scale, q_scale1, q_int8, activation_type, transposed_mode) -> (out, residual)

Source: ``deepspeed/ops/csrc/transformer/inference/csrc/pt_binding.cpp``
(``ds_rms_mlp_gemm``). It normalises ``input + residual``, projects with
``weight_interm`` = [H, 2I], applies the gated activation (the two halves are
gate/up), projects with ``weight_out`` = [I, H] and returns the updated residual.

Two properties matter for collection:

* the kernel writes its outputs into DeepSpeed's shared inference workspace, so
  ``build_inputs`` calls ``allocate_workspace_<dtype>`` for the shape first;
* ``residual`` is updated **in place** (``launch_rms_norm`` writes the
  residual-sum back), hence ``IS_INPLACE`` is True. The collector restores every
  tensor input before each timed iteration, so repeated calls do not accumulate.

FlagTrain does not implement this operator yet. Shapes follow the DeepSpeed
inference decode (batch x 1), a 1024-token batched prefill (8 x 128) and a
2048-token single-sequence prefill; the same points pre_rms_norm.py uses.
Align ``_SHAPES`` with
``benchmark/deepspeed/test_rms_mlp_gemm.py`` once it exists.

Usage:
    python src/nv_baseline/collect_baseline_nvidia.py --check \\
        --ops rms_mlp_gemm --ops-dir baseline --device 6
"""

import torch

OP_NAME = "rms_mlp_gemm"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True  # `residual` is updated in place
MUTATED_INPUTS = (1,)  # residual only: weight_interm/weight_out/gamma are read-only

# No benchmark/deepspeed/test_rms_mlp_gemm.py yet: src/flag_train/deepspeed/ has
# no implementation, so these are the DeepSpeed inference decode/prefill points.
# (batch, seq, hidden, intermediate): llama-style 4096/11008 and 8192/28672.
# Mirrors the rms_qkv_gemm grid so the two can be compared directly: decode
# (1/16/64 concurrent sequences at seq=1, weight-bandwidth-bound, ~2.7x the qkv
# weight) and prefill (128/512/2048 tokens, compute-bound).
#
# Note: unlike pre_rms_norm.py this grid has no (16, 2048, ...) point. DeepSpeed
# sizes the shared workspace as (activation + temp + cache) * max_seq_len with
# temp = batch * heads * max_out_tokens, so a 32768-token batched prefill costs
# ~7.5 GB of workspace for the GEMMs, while 8 x 128 keeps the same 1024 tokens
# with a ~110 MB budget. pre_rms_norm needs no workspace and keeps that point.
_SHAPES = [
    (1, 1, 4096, 11008),
    (16, 1, 4096, 11008),
    (64, 1, 4096, 11008),
    (1, 1, 8192, 28672),
    (1, 128, 4096, 11008),
    (8, 128, 4096, 11008),
    (1, 512, 4096, 11008),
    (1, 2048, 4096, 11008),
    (1, 512, 8192, 28672),
    (1, 2048, 8192, 28672),
]

_EPS = 1e-6
# The workspace budget is the sequence length, not the token total: DeepSpeed
# scales the workspace by batch * max_out_tokens^2, so batch * seq would OOM on
# batched prefill.
_MIN_OUT_TOKENS = 1

_SUFFIX = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}


def _module():
    """DeepSpeed's inference extension (``OpBuilder.load`` caches the module)."""
    try:
        from deepspeed.ops.op_builder import InferenceBuilder

        return InferenceBuilder().load()
    except Exception as exc:
        raise RuntimeError(
            "rms_mlp_gemm baseline requires DeepSpeed's inference extension, "
            f"which could not be loaded: {exc!r}. Install deepspeed and make "
            "sure a CUDA toolkit (nvcc) is on PATH for the JIT build."
        ) from exc


def _activation_type():
    from deepspeed.utils.types import ActivationFuncType

    return int(ActivationFuncType.GATED_SILU)


def native():
    """DeepSpeed's ``rms_mlp_gemm``; the dtype determines the template instance."""
    module = _module()

    def rms_mlp_gemm(
        input,
        residual,
        weight_interm,
        weight_out,
        gamma,
        epsilon,
        q_scale,
        q_scale1,
        q_int8,
        activation_type,
        transposed_mode,
    ):
        kernel = getattr(module, "rms_mlp_gemm_" + _SUFFIX[input.dtype])
        return kernel(
            input,
            residual,
            weight_interm,
            weight_out,
            gamma,
            epsilon,
            q_scale,
            q_scale1,
            q_int8,
            activation_type,
            transposed_mode,
        )

    return rms_mlp_gemm


def grid():
    return [{"shape": shape, "heads": shape[2] // 128} for shape in _SHAPES]


def build_inputs(binding, dtype, device):
    batch, seq, hidden, inter = binding["shape"]
    heads = binding["heads"]
    getattr(_module(), "allocate_workspace_" + _SUFFIX[dtype])(
        hidden, heads, seq, batch, 1, 1, False, 0, seq, _MIN_OUT_TOKENS
    )
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    input = torch.randn(batch, seq, hidden, dtype=dtype, device=device)
    residual = torch.randn(batch, seq, hidden, dtype=dtype, device=device)
    # 1/sqrt(fan_in) scaling, as in a trained layer: with plain randn the gated
    # half-product reaches ~K and the second GEMM overflows fp16 (inf/nan).
    # Latency does not depend on the scale.
    weight_interm = (
        torch.randn(hidden, 2 * inter, dtype=dtype, device=device) / hidden**0.5
    )
    weight_out = torch.randn(inter, hidden, dtype=dtype, device=device) / inter**0.5
    gamma = torch.randn(hidden, dtype=dtype, device=device)
    q_scale = torch.empty(1, dtype=dtype, device=device)
    q_scale1 = torch.empty(1, dtype=dtype, device=device)
    return (
        input,
        residual,
        weight_interm,
        weight_out,
        gamma,
        _EPS,
        q_scale,
        q_scale1,
        False,
        _activation_type(),
        False,
    ), {}


def key_shape(binding):
    batch, seq, hidden, inter = binding["shape"]
    return f"{batch}x{seq}x{hidden}x{inter}"


def config(binding, dtype):
    batch, seq, hidden, inter = binding["shape"]
    return {
        "inputs": {
            "input": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
            "residual": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
            "weight_interm": {"shape": [hidden, 2 * inter], "dtype": str(dtype)},
            "weight_out": {"shape": [inter, hidden], "dtype": str(dtype)},
            "gamma": {"shape": [hidden], "dtype": str(dtype)},
            "epsilon": {"scalar": _EPS},
            "q_scale": {"shape": [1], "dtype": str(dtype)},
            "q_scale1": {"shape": [1], "dtype": str(dtype)},
            "q_int8": {"scalar": False},
            "activation_type": {"scalar": _activation_type()},
            "transposed_mode": {"scalar": False},
        },
        "outputs": {
            "out": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
            "residual": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
        },
        "dims": {
            "B": batch,
            "S": seq,
            "H": hidden,
            "I": inter,
            "heads": binding["heads"],
        },
    }
