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
"""Performance benchmark for the mixed_moe_gemm operator.

The baseline is DeepSpeed's CUTLASS ``mixed_moe_gemm`` binding on the backends
that ship it -- the kernel this port is a port *of*. When it cannot be loaded,
there is no on-machine baseline: a dequantization plus per-expert PyTorch GEMM
is a correct implementation, not a competitor, so it is not timed;
``torch_op`` is ``None`` and ``--base-data`` is the only comparison. The same
composition is still used as an untimed correctness check in the input
builder.

``test_mixed_moe_gemm_perf`` mirrors the baseline's model-level cases: every
shape runs with the epilogue and bias state the baseline pairs it with, and
both bit widths are swept.
"""

import math
import warnings

import pytest
import torch
import torch.nn.functional as F

import flag_train
from flag_train.runtime import device as runtime_device
from flag_train.runtime import torch_device_fn

from .. import base

# Must match baseline/deepspeed/mixed_moe_gemm.py::_CASES. Each shape is
# paired with its own epilogue and bias state: one GPU's share of Mixtral
# 8x7B, DeepSeek-V3 and Qwen MoE deployments.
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

# All four epilogues the runner instantiates.
_ACTIVATIONS = [0, 1, 2, 6]
_ACT_IDS = ["gelu", "relu", "silu", "identity"]

# (activation, has_bias) -> the shapes the baseline pairs with that scenario.
_SCENARIO_SHAPES = {}
for _shape, _activation, _has_bias in _CASES:
    _SCENARIO_SHAPES.setdefault((_activation, _has_bias), []).append(_shape)

_ACT_IDS_BY_VALUE = dict(zip(_ACTIVATIONS, _ACT_IDS))
_SCENARIO_PARAMS = [
    pytest.param(
        (activation, has_bias),
        shapes,
        id=f"{_ACT_IDS_BY_VALUE[activation]}-{'bias' if has_bias else 'no_bias'}",
    )
    for (activation, has_bias), shapes in _SCENARIO_SHAPES.items()
]


class MixedMoEGEMMBenchmark(base.GenericBenchmark):
    DEFAULT_SHAPES = _SHAPES
    DEFAULT_SHAPE_DESC = "experts, tokens_per_expert, K, N"

    def __init__(self, *args, shapes=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._selected_shapes = shapes

    def set_shapes(self, shape_file=None):
        shapes = self._selected_shapes
        self.shapes = list(_SHAPES if shapes is None else shapes)

    def set_more_shapes(self):
        return []


# Backends on which DeepSpeed's CUTLASS MoE GEMM is expected to be usable.
# It ships as a CUDA extension, so only a backend that can compile and execute
# one can host it.
_DEEPSPEED_BASELINE_VENDORS = {"nvidia", "hygon"}

_DEEPSPEED_UNAVAILABLE_MSG = (
    "Its kernel ships prebuilt in DeepSpeed's CUTLASS extension "
    "(InferenceCutlassBuilder), which has to carry this GPU's compute "
    "capability. Install a build that does, or drop the backend from "
    "_DEEPSPEED_BASELINE_VENDORS."
)


def _pack_weights(signed, num_bits):
    """Signed q -> DeepSpeed's unsigned offset-binary bytes (uint8)."""
    if num_bits == 8:
        return (signed.to(torch.int16) + 128).to(torch.uint8)
    nibbles = (signed.to(torch.int16) + 8).to(torch.uint8)
    return (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).to(torch.uint8)


def _logical_weight(weights, num_bits, n):
    """Expose the packed weight through the logical ``[E, K, N]`` view.

    Both DeepSpeed's binding and this port take 4-bit weights through that
    shape and address the ``E*K*N/2`` bytes by pointer; 8-bit weights already
    have it. The trailing slack absorbs any over-read from the kernel's
    internal tiling. The packed bytes stay offset-binary either way.
    """
    if num_bits == 8:
        return weights

    if n % 2:
        raise RuntimeError(f"mixed_moe_gemm 4-bit weights need an even N, got N={n}")
    packed = weights.reshape(-1)
    size = packed.numel()
    buffer = torch.zeros(size + 128, dtype=torch.uint8, device=weights.device)
    buffer[:size] = packed
    return torch.as_strided(buffer, (*weights.shape[:-1], n), (0, 0, 1))


def _probe_deepspeed_mixed_moe_gemm(op):
    """Call the binding once per bit width, so a load that cannot run fails here."""
    experts, tokens, k, n = 2, 2, 1024, 1024
    device = runtime_device.name
    dtype = torch.float16
    scales = torch.rand((experts, n), dtype=dtype, device=device)
    biases = torch.randn((experts, n), dtype=dtype, device=device)
    rows = torch.arange(1, experts + 1, dtype=torch.int64, device=device) * tokens
    x = torch.randn((experts * tokens, k), dtype=dtype, device=device)
    output = torch.empty((experts * tokens, n), dtype=dtype, device=device)

    for num_bits, limit in ((8, 128), (4, 8)):
        signed = torch.randint(
            -limit, limit, (experts, k, n), dtype=torch.int8, device=device
        )
        flag_weights = _pack_weights(signed, num_bits)
        weight = _logical_weight(flag_weights, num_bits, n)
        op(output, x, weight, scales, biases, rows, num_bits, 6)

    torch_device_fn.synchronize()


def _load_deepspeed_mixed_moe_gemm():
    """``(op, reason)`` -- ``op`` is ``None`` when there is not a usable one."""
    if flag_train.vendor_name not in _DEEPSPEED_BASELINE_VENDORS:
        return None, None

    try:
        from deepspeed.ops.op_builder import InferenceCutlassBuilder

        op = InferenceCutlassBuilder().load().mixed_moe_gemm
    except Exception as exc:  # noqa: BLE001
        return None, f"could not be loaded: {exc!r}"

    try:
        _probe_deepspeed_mixed_moe_gemm(op)
    except Exception as exc:  # noqa: BLE001
        return None, f"loaded but does not run here: {exc!r}"

    return op, None


# Resolved once, at module import time.
_DEEPSPEED_ORACLE, _DEEPSPEED_REASON = _load_deepspeed_mixed_moe_gemm()

_WHY = (
    f"{flag_train.vendor_name!r} is expected to use DeepSpeed's mixed_moe_gemm "
    f"as its baseline, which {_DEEPSPEED_REASON}. {_DEEPSPEED_UNAVAILABLE_MSG}"
)

if _DEEPSPEED_ORACLE is not None:
    _BASELINE = "deepspeed mixed_moe_gemm"
    torch_op = _DEEPSPEED_ORACLE
else:
    _BASELINE = "none (no on-machine baseline; --base-data is the only comparison)"
    if flag_train.vendor_name in _DEEPSPEED_BASELINE_VENDORS:
        warnings.warn(
            f"{_WHY} This run has no on-machine baseline; a torch composition "
            f"is not timed, so --base-data is the only comparison.",
            stacklevel=2,
        )
    torch_op = None


def _reference(output, x, weights, scales, biases, rows, num_bits, activation):
    """Untimed oracle: unpacking, dequantization, bias, and activation.

    Benchmark workloads allocate equally many tokens to every expert, so row
    boundaries are known from shapes; no device-to-host copies are timed.
    """
    experts, n = scales.shape
    if num_bits == 4:
        # ``weights`` is the logical [E, K, N] view; recover the packed
        # [E, K, N/2] bytes behind it for the nibble decoder.
        packed_n = n // 2
        k = x.shape[1]
        weights = torch.as_strided(
            weights,
            (*weights.shape[:-1], packed_n),
            (k * packed_n, packed_n, 1),
        )
        unsigned = weights.to(torch.int16)
        low = unsigned & 15
        high = (unsigned >> 4) & 15
        values = torch.stack((low, high), dim=-1).flatten(-2)[..., :n]
        signed = values - 8
    else:
        signed = weights.to(torch.int16) - 128
    dequantized = (signed.float() * scales.float()[:, None, :]).to(x.dtype)
    tokens_per_expert = x.shape[0] // experts
    for expert in range(experts):
        start = expert * tokens_per_expert
        end = start + tokens_per_expert
        result = torch.matmul(x[start:end], dequantized[expert]).float()
        if biases is not None:
            result = result + biases[expert].float()
        if activation == 0:
            result = F.gelu(result)
        elif activation == 1:
            result = F.relu(result)
        elif activation == 2:
            result = F.silu(result)
        output[start:end].copy_(result)
    return output


def _train_op(output, x, weights, scales, biases, rows, num_bits, activation):
    """FlagTrain's order; the benchmark args stay in DeepSpeed's binding order."""
    return flag_train.deepspeed.mixed_moe_gemm(
        output,
        x,
        weights,
        scales,
        rows,
        biases,
        num_bits=num_bits,
        activation=activation,
    )


def input_fn(shape, dtype, device, num_bits, activation, has_bias=True):
    torch.manual_seed(0)
    experts, tokens, k, n = shape
    limit = 2 ** (num_bits - 1)
    signed = torch.randint(
        -limit, limit, (experts, k, n), dtype=torch.int8, device=device
    )
    weights = _logical_weight(_pack_weights(signed, num_bits), num_bits, n)
    scales = (torch.rand((experts, n), device=device) / (limit * math.sqrt(k))).to(
        dtype
    )
    biases = torch.randn((experts, n), dtype=dtype, device=device) if has_bias else None
    rows = torch.arange(1, experts + 1, dtype=torch.int64, device=device) * tokens
    x = torch.randn((experts * tokens, k), dtype=dtype, device=device)
    output = torch.empty((experts * tokens, n), dtype=dtype, device=device)
    args = (output, x, weights, scales, biases, rows, num_bits, activation)
    expected = _reference(*args).clone()
    _train_op(*args)
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)
    yield args


@pytest.mark.mixed_moe_gemm
@pytest.mark.skipif(
    flag_train.vendor_name
    not in ("nvidia", "hygon", "metax", "thead", "iluvatar", "ascend", "mthreads"),
    reason="Unsupported accelerator",
)
@pytest.mark.parametrize("num_bits", [4, 8])
@pytest.mark.parametrize("scenario, shapes", _SCENARIO_PARAMS)
def test_mixed_moe_gemm_perf(num_bits, scenario, shapes):
    activation, has_bias = scenario

    def make_inputs(shape, dtype, device):
        yield from input_fn(shape, dtype, device, num_bits, activation, has_bias)

    print(f"\nBaseline: {_BASELINE}")
    print(f"Scenario: activation={activation}, has_bias={has_bias}")
    bench = MixedMoEGEMMBenchmark(
        input_fn=make_inputs,
        op_name="mixed_moe_gemm",
        torch_op=torch_op,
        dtypes=[torch.float16, torch.bfloat16],
        shapes=shapes,
    )
    bench.set_train(_train_op)
    bench.run()
