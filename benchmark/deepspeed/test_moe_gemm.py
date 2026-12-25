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
"""Performance benchmark for the MoE GEMM operator.

The kernel is timed against DeepSpeed's native ``moe_gemm`` on backends that
can load it. When the baseline is unavailable, ``torch_op`` is ``None`` and
``--base-data`` supplies the comparison through the scaling factor
(``vs_base``). Correctness lives in ``tests/deepspeed/test_moe_gemm.py``.

Run with ``pytest -m moe_gemm``.
"""

import contextlib
import io
import warnings

import pytest
import torch

import flag_train

from .. import base

# Must match baseline/deepspeed/moe_gemm.py::_CASES.
_IDENTITY = 6
_CASES = [
    ((1, 1, 4096, 1792), _IDENTITY, False),
    ((1, 1, 4096, 1792), 0, True),
    ((1, 128, 4096, 1792), _IDENTITY, True),
    ((1, 128, 4096, 1792), 2, True),
    ((2, 256, 4096, 1792), _IDENTITY, True),
    ((2, 256, 4096, 1792), 1, True),
    ((1, 128, 7168, 512), _IDENTITY, False),
    ((1, 128, 7168, 512), 2, True),
    ((8, 64, 7168, 512), _IDENTITY, True),
    ((8, 64, 7168, 512), 0, True),
    ((2, 128, 4096, 384), _IDENTITY, True),
    ((2, 128, 4096, 384), 1, True),
]

_SHAPES = list(dict.fromkeys(shape for shape, _, _ in _CASES))

# DeepSpeed's kernel is a CUDA extension.
_DEEPSPEED_BASELINE_VENDORS = {"nvidia"}

_DEEPSPEED_UNAVAILABLE_MSG = (
    "Its kernel ships prebuilt in DeepSpeed's CUTLASS extension "
    "(InferenceCutlassBuilder), which has to carry this GPU's compute "
    "capability."
)


class MoEGEMMBenchmark(base.GenericBenchmark):
    DEFAULT_SHAPES = _SHAPES
    DEFAULT_SHAPE_DESC = "experts, tokens_per_expert, K, N"

    def set_shapes(self, shape_file=None):
        self.shapes = list(_SHAPES)

    def set_more_shapes(self):
        return []

    def get_input_iter(self, dtype):
        """Every ``_CASES`` row in one iterator, so each dtype gets one table."""
        for shape, activation, has_bias in _CASES:
            yield from self.input_fn(shape, dtype, self.device, activation, has_bias)


def _probe_deepspeed_moe_gemm(op):
    """Run one benchmark shape so a load that cannot execute fails here."""
    experts, tokens, k, n = 1, 1, 4096, 1792
    dtype = torch.float16
    device = flag_train.device
    x = torch.randn((experts * tokens, k), dtype=dtype, device=device)
    weights = torch.randn((experts, k, n), dtype=dtype, device=device)
    rows = torch.arange(1, experts + 1, dtype=torch.int64, device=device) * tokens
    output = torch.empty((experts * tokens, n), dtype=dtype, device=device)
    op(output, x, weights, None, rows, _IDENTITY)
    flag_train.runtime.torch_device_fn.synchronize()


def _load_deepspeed_moe_gemm():
    """``(op, reason)`` -- ``op`` is ``None`` when there is not a usable one."""
    if flag_train.vendor_name not in _DEEPSPEED_BASELINE_VENDORS:
        return None, None

    try:
        # Importing DeepSpeed probes every op builder and prints a warning for
        # each CUDA extension when the image has no ``nvcc``. Those probes run
        # whether or not this baseline can use any of them, so keep that
        # expected output out of the benchmark log.
        with contextlib.redirect_stdout(io.StringIO()):
            from deepspeed.inference.v2.inference_utils import ActivationType
            from deepspeed.ops.op_builder import InferenceCutlassBuilder

            moe_gemm_op = InferenceCutlassBuilder().load().moe_gemm
    except Exception as exc:  # noqa: BLE001
        return None, f"could not be loaded: {exc!r}"

    def torch_op(output, x, weights, biases, rows, activation):
        moe_gemm_op(
            output,
            x,
            weights,
            biases,
            rows,
            ActivationType(activation),
        )
        return output

    try:
        _probe_deepspeed_moe_gemm(torch_op)
    except Exception as exc:  # noqa: BLE001
        return None, f"loaded but does not run here: {exc!r}"

    return torch_op, None


# Resolve once so first-use JIT compilation is not timed.
torch_op, _DEEPSPEED_REASON = _load_deepspeed_moe_gemm()

if torch_op is not None:
    _BASELINE = "deepspeed moe_gemm"
else:
    _BASELINE = "none (no on-machine baseline; --base-data is the only comparison)"
    if flag_train.vendor_name in _DEEPSPEED_BASELINE_VENDORS:
        warnings.warn(
            f"{flag_train.vendor_name!r} is expected to use DeepSpeed's "
            f"moe_gemm as its baseline, but it {_DEEPSPEED_REASON}. "
            f"This run has no on-machine baseline; --base-data is the only "
            f"comparison. {_DEEPSPEED_UNAVAILABLE_MSG}",
            stacklevel=2,
        )


def _train_op(output, x, weights, biases, rows, activation):
    """FlagTrain's argument order; benchmark args stay in DeepSpeed's order."""
    return flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases, activation)


def input_fn(shape, dtype, device, activation, has_bias=True):
    """Build one benchmark case with equal token counts per expert."""
    torch.manual_seed(0)
    experts, tokens, k, n = shape
    x = torch.randn(
        (experts * tokens, k),
        dtype=dtype,
        device=device,
    )
    weights = torch.randn(
        (experts, k, n),
        dtype=dtype,
        device=device,
    )
    biases = (
        torch.randn(
            (experts, n),
            dtype=dtype,
            device=device,
        )
        if has_bias
        else None
    )
    rows = torch.arange(1, experts + 1, dtype=torch.int64, device=device) * tokens
    output = torch.empty(
        (experts * tokens, n),
        dtype=dtype,
        device=device,
    )
    yield (output, x, weights, biases, rows, activation)


@pytest.mark.moe_gemm
@pytest.mark.skipif(
    flag_train.vendor_name
    not in ("nvidia", "hygon", "metax", "thead", "iluvatar", "ascend"),
    reason="Unsupported accelerator",
)
def test_moe_gemm_perf():
    """Time every case; each dtype's rows share one table."""
    print(f"\nBaseline: {_BASELINE}")
    bench = MoEGEMMBenchmark(
        input_fn=input_fn,
        op_name="moe_gemm",
        torch_op=torch_op,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.set_train(_train_op)
    bench.run()
