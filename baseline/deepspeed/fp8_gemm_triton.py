# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect the baseline from DeepSpeed's native Triton FP8 GEMM."""

import torch

OP_NAME = "fp8_gemm_triton"
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = False
GROUP_SIZE = 128

# Must match benchmark/deepspeed/test_fp8_gemm_triton.py: three Level-B model
# shapes plus eight Level-A shapes. Every M stays below 256 because the
# upstream wrapper switches to 256x128 tiles at M >= 256, requiring 263168 B
# shared memory (H800 per-block limit: 232448 B).
PERF_CASES = [
    (16, 5120, 13824),
    (255, 11008, 4096),
    (64, 4096, 14336),
    (1, 4096, 11008),
    (33, 2048, 4096),
    (129, 5120, 8192),
    (255, 4096, 12288),
    (255, 7168, 2048),
    (128, 4096, 28672),
    (255, 8192, 11008),
    (64, 3584, 18944),
]


def make_portable_inputs(m, k, n, dtype, group_size, device):
    """Generate deterministic encoded weights without a quantizer.

    Matches the benchmark: the weight is drawn directly as uint8 so the wide
    shapes stay at one byte per element on the host.
    """
    generator = torch.Generator(device="cpu").manual_seed(20260922)
    x = torch.randn(m, k, generator=generator).to(dtype)
    weight = torch.randint(0, 256, (k, n), generator=generator, dtype=torch.uint8)
    groups = (k * n + group_size - 1) // group_size
    scale = 0.125 + 0.125 * torch.rand(groups, 1, generator=generator)
    return x.to(device), weight.to(device), scale.to(device)


def native():
    """Resolve DeepSpeed's FP8 GEMM; fail if the native collector cannot load it."""
    try:
        from deepspeed.ops.fp_quantizer.fp8_gemm_triton import matmul_fp8_triton
    except Exception as exc:
        raise RuntimeError(f"Cannot load DeepSpeed's Triton FP8 GEMM: {exc!r}") from exc
    return matmul_fp8_triton


def grid():
    return [{"shape": shape} for shape in PERF_CASES]


def build_inputs(binding, dtype, device):
    tensors = make_portable_inputs(*binding["shape"], dtype, GROUP_SIZE, device)
    return (*tensors, GROUP_SIZE), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    m, k, n = binding["shape"]
    groups = (k * n + GROUP_SIZE - 1) // GROUP_SIZE
    return {
        "inputs": {
            "activation": {"shape": [m, k], "dtype": str(dtype)},
            "weight": {"shape": [k, n], "dtype": "torch.uint8"},
            "scale": {"shape": [groups, 1], "dtype": "torch.float32"},
            "group_size": {"scalar": GROUP_SIZE},
        },
        "outputs": {"out": {"shape": [m, n], "dtype": str(dtype)}},
        "dims": {"M": m, "K": k, "N": n},
    }
