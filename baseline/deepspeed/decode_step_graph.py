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

"""NVIDIA baseline for decode_step_graph.

The baseline is the full-step decode kernel of DeepSpeed's fused-GLU extension,
the one mounted inside a CUDA graph by
``deepspeed/runtime/rollout/hybrid_engine_rollout.py`` (``decode_step_graph``):

    deepspeed.ops.op_builder.FusedGLUBuilder().load().decode_step_graph
    (logits, token_out, write_pos, mask, out_buf) -> None

Source: ``csrc/module_inject/fused_glu.cu``. One call does everything a decode
step needs outside the model: argmax over the last-token logits with
``torch.argmax``'s first-index tie rule, store the token in ``out_buf`` at
``write_pos``, advance ``write_pos``, and reveal exactly the next attention-mask
slot.

The operator is stateful: it mutates all four buffers (``token_out``,
``write_pos``, ``mask``, ``out_buf``), which is why ``IS_INPLACE`` is True -- the
collector restores those tensors before every timed iteration, so ``write_pos``
never walks past ``max_len`` (which would make the kernel write out of bounds).

Only CUDA bf16 logits are accepted (the kernel is bf16-only), and it serves
single-sequence decode with ``batch`` rows handled independently.

FlagTrain does not implement this operator yet; the grid covers the b=1 mounted
path plus the batched form the upstream tests exercise.

Usage:
    python src/nv_baseline/collect_baseline_nvidia.py --check \\
        --ops decode_step_graph --ops-dir baseline --device 6
"""

import torch

OP_NAME = "decode_step_graph"
DTYPES = [torch.bfloat16]
IS_INPLACE = True  # token_out / write_pos / mask / out_buf are updated in place
MUTATED_INPUTS = (1, 2, 3, 4)  # logits is read-only

# No benchmark/deepspeed/test_decode_step_graph.py yet: src/flag_train/deepspeed/
# has no implementation, so these are the forms the upstream tests exercise.
# (batch, vocab) with the token buffer / mask depth used by one rollout step.
# One argmax over the whole vocab dominates the kernel, so the grid varies the
# two things that move it: vocab width (32k llama-2, 128k llama-3, 151k
# qwen2/llama-3.1, 256k gemma) and concurrent decode rows (1/4/16/64).
_SHAPES = [
    (1, 32000),
    (1, 128256),
    (1, 151936),
    (1, 256000),
    (4, 151936),
    (16, 151936),
    (64, 151936),
]

_MAX_LEN = 512


def native():
    """DeepSpeed's fused-GLU extension; raise when it cannot be loaded."""
    try:
        from deepspeed.ops.op_builder import FusedGLUBuilder

        return FusedGLUBuilder().load().decode_step_graph
    except Exception as exc:
        raise RuntimeError(
            "decode_step_graph baseline requires DeepSpeed's fused_glu extension, "
            f"which could not be loaded: {exc!r}. Install deepspeed and make sure a "
            "CUDA toolkit (nvcc) is on PATH for the JIT build."
        ) from exc


def grid():
    return [{"shape": shape, "max_len": _MAX_LEN} for shape in _SHAPES]


def build_inputs(binding, dtype, device):
    batch, vocab = binding["shape"]
    max_len = binding["max_len"]
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    logits = torch.randn(batch, vocab, dtype=dtype, device=device)
    token_out = torch.zeros(batch, 1, dtype=torch.long, device=device)
    write_pos = torch.zeros(batch, dtype=torch.long, device=device)
    mask = torch.zeros(batch, 1, 1, max_len, dtype=torch.bool, device=device)
    out_buf = torch.zeros(batch, max_len, dtype=torch.long, device=device)
    return (logits, token_out, write_pos, mask, out_buf), {}


def key_shape(binding):
    batch, vocab = binding["shape"]
    return f"{batch}x{vocab}_len{binding['max_len']}"


def config(binding, dtype):
    batch, vocab = binding["shape"]
    max_len = binding["max_len"]
    return {
        "inputs": {
            "logits": {"shape": [batch, vocab], "dtype": str(dtype)},
            "token_out": {"shape": [batch, 1], "dtype": "torch.int64"},
            "write_pos": {"shape": [batch], "dtype": "torch.int64"},
            "mask": {"shape": [batch, 1, 1, max_len], "dtype": "torch.bool"},
            "out_buf": {"shape": [batch, max_len], "dtype": "torch.int64"},
        },
        "outputs": {
            "token_out": {"shape": [batch, 1], "dtype": "torch.int64"},
            "write_pos": {"shape": [batch], "dtype": "torch.int64"},
            "mask": {"shape": [batch, 1, 1, max_len], "dtype": "torch.bool"},
            "out_buf": {"shape": [batch, max_len], "dtype": "torch.int64"},
        },
        "dims": {"B": batch, "V": vocab, "max_len": max_len},
    }
