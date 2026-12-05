# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark FP8 GEMM against DeepSpeed's native Triton kernel.

The case list is model-driven rather than a sweep over one fixed matrix: three
Level-B model shapes (Llama-3 13B MLP, Llama-2/3 7B down projection, a Mixtral
expert) plus eight Level-A shapes chosen outside those dims to spread
M, K and N. Every M stays below 256: the upstream DeepSpeed wrapper switches
to 256x128 tiles at M >= 256 and requests 263168 B of shared memory, above
H800's 232448 B per-block limit, so those shapes cannot produce a native
baseline. Every case runs for both bf16 and fp16 activations.

The native kernel is the only on-machine baseline, and it is a CUDA extension:
only NVIDIA times it. It is passed as ``torch_op`` on NVIDIA and ``None`` on
other vendors; where no on-machine baseline exists, ``--base-data`` supplies
the comparison. An eager Torch composition is a correctness reference, not a
competitor.
"""

import contextlib
import functools
import io
import warnings

import pytest
import torch

import flag_train

from .. import base

OP_NAME = "fp8_gemm_triton"
DTYPES = [torch.bfloat16, torch.float16]
GROUP_SIZE = 128

# ``(M, K, N)``. Three Level-B model shapes, then eight Level-A shapes chosen
# outside their (K, N) pairs so rows and columns tile differently.
PERF_CASES = [
    # Level B: model-level shapes, capped at M=255 so the upstream kernel keeps
    # its 128x64 tiles instead of switching to the 256x128 tile that does not
    # fit the H800 shared-memory budget.
    (16, 5120, 13824),  # Llama-3 13B MLP, decode batch
    (255, 11008, 4096),  # Llama-2/3 7B down projection, largest supported batch
    (64, 4096, 14336),  # Mixtral expert, small batch
    # Level A: additional shape coverage under the same cap.
    (1, 4096, 11008),  # tiny decode
    (33, 2048, 4096),  # row count just past the 32-row tile
    (129, 5120, 8192),  # just past one 128-row tile
    (255, 4096, 12288),  # largest supported M, fused QKV
    (255, 7168, 2048),  # large K, small N
    (128, 4096, 28672),  # wide N
    (255, 8192, 11008),  # large K
    (64, 3584, 18944),  # Qwen-2.5 7B MLP
]


def make_portable_inputs(m, k, n, dtype, group_size, device):
    """Generate deterministic encoded weights without a quantizer.

    Timing only needs well-formed bytes; the decoder accepts every uint8 code.
    Generating the weight directly as uint8 keeps the host footprint at one
    byte per element for the wide shapes.
    """
    generator = torch.Generator(device="cpu").manual_seed(20260922)
    x = torch.randn(m, k, generator=generator).to(dtype)
    weight = torch.randint(0, 256, (k, n), generator=generator, dtype=torch.uint8)
    groups = (k * n + group_size - 1) // group_size
    scale = 0.125 + 0.125 * torch.rand(groups, 1, generator=generator)
    return x.to(device), weight.to(device), scale.to(device)


# Upstream's kernel ships as a CUDA extension; every other vendor compares
# against ``--base-data`` alone.
_DEEPSPEED_BASELINE_VENDORS = {"nvidia"}


@functools.lru_cache(maxsize=1)
def _load_deepspeed_fp8_gemm():
    if flag_train.vendor_name not in _DEEPSPEED_BASELINE_VENDORS:
        return None
    try:
        # Importing DeepSpeed probes every op builder and prints a warning for
        # each CUDA extension when the image has no nvcc. The pure-Triton
        # kernel used here needs none of them, so keep that expected probe
        # output out of the benchmark log.
        with contextlib.redirect_stdout(io.StringIO()):
            from deepspeed.ops.fp_quantizer.fp8_gemm_triton import matmul_fp8_triton
    except Exception as exc:
        warnings.warn(
            f"DeepSpeed FP8 GEMM could not be loaded: {exc!r}; no on-machine "
            f"baseline, --base-data is the only comparison.",
            stacklevel=2,
        )
        return None
    return matmul_fp8_triton


class Fp8GemmBenchmark(base.GenericBenchmark):
    DEFAULT_SHAPE_DESC = "M, K, N"

    def set_shapes(self, shape_file=None):
        self.shapes = list(PERF_CASES)

    def set_more_shapes(self):
        return []

    def _measure_input(self, inputs, case_id=None):
        args, kwargs = self.unpack_to_args_kwargs(inputs)
        metric = super()._measure_input(inputs, case_id=case_id)
        assert metric.error_msg is None, f"{case_id}: {metric.error_msg}"
        return metric


def fp8_input_fn(shape, dtype, device):
    tensors = make_portable_inputs(*shape, dtype, GROUP_SIZE, device)
    yield (*tensors, GROUP_SIZE)


@pytest.mark.fp8_gemm_triton
@pytest.mark.skipif(not flag_train.runtime.device.support_bf16, reason="BF16 required")
def test_fp8_gemm_triton_perf():
    bench = Fp8GemmBenchmark(
        input_fn=fp8_input_fn,
        op_name=OP_NAME,
        # DeepSpeed's native kernel is the baseline on NVIDIA; other vendors
        # have no native implementation and rely on --base-data.
        torch_op=_load_deepspeed_fp8_gemm(),
        dtypes=DTYPES,
    )
    bench.set_train(flag_train.deepspeed.fp8_gemm_triton)
    bench.run()
