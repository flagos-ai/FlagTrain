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

"""NVIDIA baseline for pre_rms_norm.

The baseline is DeepSpeed's fused ``residual + RMSNorm`` that runs before the
inference QKV GEMM:

    deepspeed.ops.op_builder.InferenceBuilder().load().pre_rms_norm
    (vals, residual, gamma, epsilon) -> (norm, residual_out)

Source: ``deepspeed/ops/csrc/transformer/inference/csrc/rms_norm.cu``
(``launch_pre_rms_norm``), bound in ``csrc/pt_binding.cpp::ds_pre_rms_norm``.

The binding allocates both outputs with ``at::empty_like`` and never touches the
shared inference workspace, so ``IS_INPLACE`` is false and no
``allocate_workspace`` call is needed -- unlike ``rms_qkv_gemm`` and
``rms_mlp_gemm``, whose outputs alias the workspace and whose MLP variant also
updates ``residual`` in place.

FlagTrain does not implement this operator yet. The shapes below are DeepSpeed's
inference decode (batch x 1) and prefill (batch x 2048) points with the llama-3
style hidden sizes, so they can be reused as the reference grid once the Triton
port and ``benchmark/deepspeed/test_pre_rms_norm.py`` land; align ``_SHAPES``
with that benchmark when it exists.

Usage:
    python src/nv_baseline/collect_baseline_nvidia.py --check \
        --ops pre_rms_norm --ops-dir baseline --device 3
    python src/nv_baseline/collect_baseline_nvidia.py --ops pre_rms_norm \
        --ops-dir baseline --device 3 --output op_flagtrain_pre_rms_norm_h800.json
"""

import torch

OP_NAME = "pre_rms_norm"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = False

# No benchmark/deepspeed/test_pre_rms_norm.py yet: src/flag_train/deepspeed/ has
# no implementation, so these are the DeepSpeed inference decode/prefill points.
# (batch, seq, hidden). Pure bandwidth: covers concurrent decode streams (1/16/64
# at seq=1), a token sweep at one hidden width (128/1024/2048/8192), a batched
# prefill (8 x 128), and a wide hidden (8192).
_SHAPES = [
    (1, 1, 4096),
    (16, 1, 4096),
    (64, 1, 4096),
    (1, 128, 4096),
    (1, 1024, 4096),
    (1, 2048, 4096),
    (1, 8192, 4096),
    (8, 128, 4096),
    (16, 2048, 4096),
    (1, 2048, 8192),
]

_EPS = 1e-6


def native():
    """DeepSpeed's ``pre_rms_norm`` binding; raise when it cannot be loaded."""
    try:
        from deepspeed.ops.op_builder import InferenceBuilder

        return InferenceBuilder().load().pre_rms_norm
    except Exception as exc:
        raise RuntimeError(
            "pre_rms_norm baseline requires DeepSpeed's inference extension, "
            f"which could not be loaded: {exc!r}. Install deepspeed and make "
            "sure a CUDA toolkit (nvcc) is on PATH for the JIT build."
        ) from exc


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def build_inputs(binding, dtype, device):
    batch, seq, hidden = binding["shape"]
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    vals = torch.randn(batch, seq, hidden, dtype=dtype, device=device)
    residual = torch.randn(batch, seq, hidden, dtype=dtype, device=device)
    gamma = torch.randn(hidden, dtype=dtype, device=device)
    return (vals, residual, gamma, _EPS), {}


def key_shape(binding):
    batch, seq, hidden = binding["shape"]
    return f"{batch}x{seq}x{hidden}"


def config(binding, dtype):
    batch, seq, hidden = binding["shape"]
    return {
        "inputs": {
            "vals": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
            "residual": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
            "gamma": {"shape": [hidden], "dtype": str(dtype)},
            "epsilon": {"scalar": _EPS},
        },
        "outputs": {
            "norm": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
            "residual_out": {"shape": [batch, seq, hidden], "dtype": str(dtype)},
        },
        "dims": {"B": batch, "S": seq, "H": hidden},
    }
