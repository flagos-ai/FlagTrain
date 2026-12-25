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
"""Correctness tests for the MoE GEMM operator.

The operator multiplies each expert-ordered block of rows by that expert's
weight, adds optional bias/activation, and writes in place. Tests cover routing
boundaries, tiling tails, strides, empty dimensions, graph replay, large K,
chained layers, argument validation, and the scenarios used by the performance
benchmark.

The oracle is a CPU FP64 torch composition; DeepSpeed's native kernel is used
when available. Run with ``pytest -m moe_gemm``.
"""

import contextlib
import functools
import io

import pytest
import torch
import torch.nn.functional as F

import flag_train
from flag_train.runtime import torch_device_fn

from .. import accuracy_utils as utils

# DeepSpeed ActivationType ids.
_ACTIVATIONS = {0: F.gelu, 1: F.relu, 2: F.silu, 6: lambda x: x}
_ACT_NAMES = {0: "gelu", 1: "relu", 2: "silu", 6: "identity"}

# Boundary-focused (counts, K, N): single expert, empty experts, ragged splits,
# non-tile-multiple K/N, fine-grained 128-expert, and larger K/N cases.
_CASES = [
    ([37], 128, 64),
    ([0, 3, 0, 19, 1, 0, 12, 0], 129, 65),
    ([i % 5 for i in range(64)], 33, 31),
    ([7, 35, 129], 127, 129),
    ([i % 3 for i in range(128)], 257, 129),
    ([16] * 128, 64, 64),
    ([0, 3, 0, 19, 1, 0, 12, 0], 512, 1024),
]

# Exact scenarios timed by benchmark/deepspeed/test_moe_gemm.py::_CASES.
# Each entry is ((experts, tokens_per_expert, K, N), activation, has_bias).
_PERF_CASES = [
    ((1, 1, 4096, 1792), 6, False),
    ((1, 1, 4096, 1792), 0, True),
    ((1, 128, 4096, 1792), 6, True),
    ((1, 128, 4096, 1792), 2, True),
    ((2, 256, 4096, 1792), 6, True),
    ((2, 256, 4096, 1792), 1, True),
    ((1, 128, 7168, 512), 6, False),
    ((1, 128, 7168, 512), 2, True),
    ((8, 64, 7168, 512), 6, True),
    ((8, 64, 7168, 512), 0, True),
    ((2, 128, 4096, 384), 6, True),
    ((2, 128, 4096, 384), 1, True),
]

_PERF_CASE_IDS = [
    f"E{experts}-T{tokens}-K{k}-N{n}-{_ACT_NAMES[activation]}-"
    f"{'bias' if has_bias else 'no_bias'}"
    for (experts, tokens, k, n), activation, has_bias in _PERF_CASES
]


def _inputs(counts, k, n, dtype, strided=False):
    """Build operands for one invocation.

    ``counts[e]`` rows go to expert ``e``; ``rows`` is their inclusive cumulative
    ends. With ``strided=True``, input/output are non-contiguous views and the
    surrounding storage is NaN so padding writes can be detected.
    """
    torch.manual_seed(0)
    m, experts = sum(counts), len(counts)
    weights = torch.randn(
        (experts, k, n),
        dtype=dtype,
        device=flag_train.device,
    )
    rows = torch.tensor(counts, dtype=torch.int64, device=flag_train.device).cumsum(0)
    # Build a bias even for no-bias tests: passing None selects HAS_BIAS=False,
    # while a zero bias would only hide a bias-load bug.
    biases = torch.randn((experts, n), dtype=dtype, device=flag_train.device)
    if strided:
        x = torch.randn((2 * m, 2 * k), dtype=dtype, device=flag_train.device)[::2, ::2]
        output = torch.full(
            (2 * m, 2 * n), float("nan"), dtype=dtype, device=flag_train.device
        )[::2, ::2]
    else:
        x = torch.randn((m, k), dtype=dtype, device=flag_train.device)
        output = torch.full((m, n), float("nan"), dtype=dtype, device=flag_train.device)
    return output, x, weights, biases, rows


def _reference(x, weights, biases, counts, activation):
    """CPU FP64 reference for the MoE GEMM contract."""
    x_cpu = x.cpu().double()
    weights_cpu = weights.cpu().double()
    result = torch.empty((x.shape[0], weights.shape[2]), dtype=torch.float64)
    start = 0
    for expert, count in enumerate(counts):
        end = start + count
        values = torch.matmul(x_cpu[start:end], weights_cpu[expert])
        if biases is not None:
            values = values + biases[expert].cpu().double()
        result[start:end] = _ACTIVATIONS[activation](values)
        start = end
    return utils.to_reference(result.to(x.dtype).to(x.device))


@functools.lru_cache(maxsize=None)
def _load_deepspeed_moe_gemm():
    """``(moe_gemm_op, ActivationType)``, or ``(None, None)`` when unavailable.

    Importing DeepSpeed probes every op builder and prints a warning for each
    CUDA extension when the image has no ``nvcc``. The CPU FP64 oracle below
    needs none of them, so keep that expected probe output out of the test log.
    """
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from deepspeed.inference.v2.inference_utils import ActivationType
            from deepspeed.ops.op_builder import InferenceCutlassBuilder

            moe_gemm_op = InferenceCutlassBuilder().load().moe_gemm
    except Exception:
        return None, None
    return moe_gemm_op, ActivationType


def _reference_with_deepspeed(x, weights, biases, counts, activation):
    """Use DeepSpeed's native kernel when available, else the CPU FP64 oracle."""
    moe_gemm_op, activation_type = _load_deepspeed_moe_gemm()
    if moe_gemm_op is None:
        return _reference(x, weights, biases, counts, activation)

    rows = torch.tensor(counts, dtype=torch.int64, device=x.device).cumsum(0)
    reference_output = torch.empty(
        (x.shape[0], weights.shape[2]),
        dtype=x.dtype,
        device=x.device,
    )
    try:
        moe_gemm_op(
            reference_output,
            x,
            weights,
            biases,
            rows,
            activation_type(activation),
        )
    except Exception:
        # The extension loads here but cannot run this case; the CPU FP64
        # oracle still provides the expected values.
        return _reference(x, weights, biases, counts, activation)
    return utils.to_reference(reference_output)


def _assert_close(output, expected, atol=1e-4):
    """Compare against the oracle with dtype-derived tolerances."""
    # Large-K perf shapes accumulate more FP32 reduction error and pass a
    # larger atol.
    utils.train_assert_close(output, expected, output.dtype, atol=atol)


@pytest.mark.moe_gemm
@pytest.mark.parametrize("counts,k,n", _CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", [0, 1, 2, 6])
@pytest.mark.parametrize("has_bias", [False, True])
def test_moe_gemm(counts, k, n, dtype, activation, has_bias):
    """Cover the full shape/dtype/activation/bias cross product."""
    output, x, weights, biases, rows = _inputs(counts, k, n, dtype)
    if not has_bias:
        biases = None
    # Build the oracle before the operator writes into ``output``.
    expected = _reference_with_deepspeed(x, weights, biases, counts, activation)
    result = flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases, activation)
    # Identity, not equality: output must be the caller's buffer.
    assert result is output
    _assert_close(output, expected)


@pytest.mark.moe_gemm
@pytest.mark.parametrize("shape,activation,has_bias", _PERF_CASES, ids=_PERF_CASE_IDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_moe_gemm_perf_shapes(shape, activation, has_bias, dtype):
    """Replay every scenario timed by the performance benchmark."""
    experts, tokens, k, n = shape
    counts = [tokens] * experts
    output, x, weights, biases, rows = _inputs(counts, k, n, dtype)
    if not has_bias:
        biases = None
    expected = _reference_with_deepspeed(x, weights, biases, counts, activation)
    result = flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases, activation)
    assert result is output
    _assert_close(output, expected, atol=2e-3)


@pytest.mark.moe_gemm
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_moe_gemm_strides(dtype):
    """Strided input/output must work and padding must stay untouched."""
    counts = [0, 1, 17, 0, 5]
    output, x, weights, biases, rows = _inputs(counts, 71, 35, dtype, strided=True)
    expected = _reference_with_deepspeed(x, weights, biases, counts, 6)
    # Rebuild the view so the padding storage is reachable from the test body.
    storage = torch.full(
        (2 * sum(counts), 70), float("nan"), dtype=dtype, device=x.device
    )
    output = storage[::2, ::2]
    flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases)
    _assert_close(output, expected)
    assert torch.isnan(storage[1::2]).all()
    assert torch.isnan(storage[::2, 1::2]).all()


@pytest.mark.moe_gemm
@pytest.mark.parametrize(
    "counts,k,n", [([0, 0], 17, 7), ([3, 0, 2], 0, 7), ([3, 0, 2], 17, 0)]
)
def test_moe_gemm_empty_dimensions(counts, k, n):
    """Zero routing/K/N must not launch invalid grids."""
    output, x, weights, biases, rows = _inputs(counts, k, n, torch.float16)
    expected = _reference_with_deepspeed(x, weights, biases, counts, 2)
    result = flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases, 2)
    assert result is output
    _assert_close(output, expected)


@pytest.mark.moe_gemm
def test_moe_gemm_graph_capture():
    """Capture and replay with changed routing."""
    counts = [1, 3, 0, 2]
    output, x, weights, biases, rows = _inputs(counts, 33, 17, torch.float16)
    graph_type = getattr(torch_device_fn, "CUDAGraph", None)
    if graph_type is None:
        graph_type = getattr(torch_device_fn, "NPUGraph", None)
    if graph_type is None:
        pytest.skip("The backend has no graph capture API")
    # Warm up JIT/autotuning before capture.
    stream = torch_device_fn.Stream()
    stream.wait_stream(torch_device_fn.current_stream())
    with torch_device_fn.stream(stream):
        for _ in range(3):
            flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases)
    torch_device_fn.current_stream().wait_stream(stream)
    graph = graph_type()
    with torch_device_fn.graph(graph):
        flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases)
    new_counts = [0, 0, 5, 1]
    rows.copy_(torch.tensor(new_counts, dtype=torch.int64, device=x.device).cumsum(0))
    graph.replay()
    expected = _reference_with_deepspeed(x, weights, biases, new_counts, 6)
    _assert_close(output, expected)


@pytest.mark.moe_gemm
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_moe_gemm_large_k(dtype):
    """K=2048 exercises a long reduction loop."""
    counts = [128]
    output, x, weights, biases, rows = _inputs(counts, 2048, 2048, dtype)
    expected = _reference_with_deepspeed(x, weights, biases, counts, 2)
    flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases, 2)
    _assert_close(output, expected)


@pytest.mark.moe_gemm
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_moe_gemm_two_layers(dtype):
    """Chain two invocations through the same buffers."""
    counts = [0, 2, 17, 1]
    hidden, x, weights, biases, rows = _inputs(counts, 33, 47, dtype)
    output, _, weights2, biases2, _ = _inputs(counts, 47, 19, dtype)
    flag_train.deepspeed.moe_gemm(hidden, x, weights, rows, biases, 2)
    flag_train.deepspeed.moe_gemm(output, hidden, weights2, rows, biases2)
    hidden_ref = _reference_with_deepspeed(x, weights, biases, counts, 2)
    expected = _reference_with_deepspeed(hidden_ref, weights2, biases2, counts, 6)
    _assert_close(output, expected)


@pytest.mark.moe_gemm
@pytest.mark.parametrize(
    "invalid",
    [
        "activation",
        "weight_dtype",
        "weight_dtype_mismatch",
        "rows",
        "bias",
        "weight_shape",
        "device",
    ],
)
def test_moe_gemm_rejects_invalid_inputs(invalid):
    """Each individually invalid operand must raise ValueError/TypeError."""
    output, x, weights, biases, rows = _inputs([3, 1], 17, 9, torch.float16)
    activation = 6
    if invalid == "activation":
        activation = 3
    elif invalid == "weight_dtype":
        weights = weights.float()
    elif invalid == "weight_dtype_mismatch":
        weights = weights.to(torch.bfloat16)
    elif invalid == "rows":
        rows = rows.int()
    elif invalid == "bias":
        biases = biases.float()
    elif invalid == "weight_shape":
        weights = weights[:, :, :1]
    elif invalid == "device":
        weights = weights.cpu()
    with pytest.raises((ValueError, TypeError)):
        flag_train.deepspeed.moe_gemm(output, x, weights, rows, biases, activation)
