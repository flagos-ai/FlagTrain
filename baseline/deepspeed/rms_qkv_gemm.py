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

"""NVIDIA baseline for rms_qkv_gemm.

The baseline is DeepSpeed's fused ``RMSNorm + QKV GEMM`` used by inference:

    deepspeed.ops.op_builder.InferenceBuilder().load().rms_qkv_gemm_bf16
    (input, weight, q_scale, gamma, epsilon, q_int8, transposed) -> (out, norm)

Source: ``deepspeed/ops/csrc/transformer/inference/csrc/pt_binding.cpp``
(``ds_rms_qkv``); the kernel normalises, GEMMs against ``weight`` and returns the
normalised input alongside the projection.

Both outputs are written into DeepSpeed's shared inference workspace and returned
as ``from_blob`` views, so ``build_inputs`` must call ``allocate_workspace_<dtype>``
for the same (batch, seq, hidden, heads); a later kernel call overwrites them.
Inputs themselves are not modified, hence ``IS_INPLACE`` is False.

``q_scale`` is only read for int8 weights, but the binding still requires a CUDA
tensor in that slot: the op_binding wrapper passes a host ``torch.empty(1)``,
which the kernel rejects, so an on-device empty tensor is supplied here.

FlagTrain does not implement this operator yet. Shapes follow the DeepSpeed
inference decode (batch x 1), a 1024-token batched prefill (8 x 128) and a
2048-token single-sequence prefill; the same points pre_rms_norm.py uses.
Align ``_SHAPES`` with
``benchmark/deepspeed/test_rms_qkv_gemm.py`` once it exists.

Usage:
    python src/nv_baseline/collect_baseline_nvidia.py --check \\
        --ops rms_qkv_gemm --ops-dir baseline --device 6
"""

import torch

OP_NAME = "rms_qkv_gemm"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = False  # inputs are read-only; outputs alias the shared workspace

# No benchmark/deepspeed/test_rms_qkv_gemm.py yet: src/flag_train/deepspeed/ has
# no implementation, so these are the DeepSpeed inference decode/prefill points.
# (batch, seq, hidden); heads = hidden // 128 for these llama-style widths.
# Covers the two regimes: weight-bandwidth-bound decode (1/16/64 concurrent
# sequences at seq=1, where the [H, 3H] weight dominates) and compute-bound
# prefill (128/512/2048 tokens), at hidden 4096 and 8192.
#
# Note: unlike pre_rms_norm.py this grid has no (16, 2048, ...) point. DeepSpeed
# sizes the shared workspace as (activation + temp + cache) * max_seq_len with
# temp = batch * heads * max_out_tokens, so a 32768-token batched prefill costs
# ~7.5 GB of workspace for the GEMMs, while 8 x 128 keeps the same 1024 tokens
# with a ~110 MB budget. pre_rms_norm needs no workspace and keeps that point.
_SHAPES = [
    (1, 1, 4096),
    (16, 1, 4096),
    (64, 1, 4096),
    (1, 1, 8192),
    (1, 128, 4096),
    (8, 128, 4096),
    (1, 512, 4096),
    (1, 2048, 4096),
    (1, 512, 8192),
    (1, 2048, 8192),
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
            "rms_qkv_gemm baseline requires DeepSpeed's inference extension, "
            f"which could not be loaded: {exc!r}. Install deepspeed and make "
            "sure a CUDA toolkit (nvcc) is on PATH for the JIT build."
        ) from exc


def native():
    """DeepSpeed's ``rms_qkv_gemm``; the dtype determines the template instance."""
    module = _module()

    def rms_qkv_gemm(input, weight, q_scale, gamma, epsilon, q_int8, transposed):
        kernel = getattr(module, "rms_qkv_gemm_" + _SUFFIX[input.dtype])
        return kernel(input, weight, q_scale, gamma, epsilon, q_int8, transposed)

    return rms_qkv_gemm


def grid():
    return [{"shape": shape, "heads": shape[2] // 128} for shape in _SHAPES]


def build_inputs(binding, dtype, device):
    batch, seq, hidden = binding["shape"]
    heads = binding["heads"]
    # The kernel writes into (and reads its scratch from) the shared workspace.
    getattr(_module(), "allocate_workspace_" + _SUFFIX[dtype])(
        hidden, heads, seq, batch, 1, 1, False, 0, seq, _MIN_OUT_TOKENS
    )
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    input = torch.randn(batch, seq, hidden, dtype=dtype, device=device)
    # 1/sqrt(fan_in): the scale a trained linear layer has, and what keeps the
    # fp16 activations inside the dtype's range (plain randn overflows at
    # K=4096 * 3H). Latency does not depend on the scale.
    weight = torch.randn(hidden, 3 * hidden, dtype=dtype, device=device) / hidden**0.5
    gamma = torch.randn(hidden, dtype=dtype, device=device)
    q_scale = torch.empty(1, dtype=dtype, device=device)
    return (input, weight, q_scale, gamma, _EPS, False, False), {}


def key_shape(binding):
    batch, seq, hidden = binding["shape"]
    return f"{batch}x{seq}x{hidden}"


def config(binding, dtype):
    batch, seq, hidden = binding["shape"]
    return {
        "inputs": {
            "input": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
            "weight": {"shape": [hidden, 3 * hidden], "dtype": str(dtype)},
            "q_scale": {"shape": [1], "dtype": str(dtype)},
            "gamma": {"shape": [hidden], "dtype": str(dtype)},
            "epsilon": {"scalar": _EPS},
            "q_int8": {"scalar": False},
            "transposed": {"scalar": False},
        },
        "outputs": {
            "out": {"shape": [batch, seq, 3 * hidden], "dtype": str(dtype)},
            "norm": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
        },
        "dims": {"B": batch, "S": seq, "H": hidden, "heads": binding["heads"]},
    }
