# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check FP8 GEMM through its public interface against independent arithmetic."""

import contextlib
import io
import math
import warnings

import pytest
import torch

import flag_train

from .. import accuracy_utils as utils

pytestmark = pytest.mark.fp8_gemm_triton

DTYPES = (torch.bfloat16,)
CORE_GROUP_SIZE = 128
ATOL = {torch.bfloat16: 0.025}

# Must match the performance cases in benchmark/deepspeed/test_fp8_gemm_triton.py.
# Every M stays below 256: the upstream wrapper switches to 256x128 tiles at
# M >= 256 and requests more shared memory than an H800 block has.
PERF_CASES = (
    (16, 5120, 13824),  # Llama-3 13B MLP, decode batch
    (255, 11008, 4096),  # Llama-2/3 7B down projection, largest supported batch
    (64, 4096, 14336),  # Mixtral expert, small batch
    (1, 4096, 11008),  # tiny decode
    (33, 2048, 4096),  # just past the 32-row tile
    (129, 5120, 8192),  # just past one 128-row tile
    (255, 4096, 12288),  # largest supported M, fused QKV
    (255, 7168, 2048),  # large K, small N
    (128, 4096, 28672),  # wide N
    (255, 8192, 11008),  # large K
    (64, 3584, 18944),  # Qwen-2.5 7B MLP
)

# Extra functional coverage around the DeepSpeed tile boundaries (M=16, 32,
# 64, 128) and over small K/N. Every M stays below 256, and K/N stay
# multiples of the 128-element quantization group so the upstream scale
# layout is valid.
EXTRA_CASES = (
    (2, 4096, 4096),  # smallest multi-row decode
    (17, 4096, 8192),  # just past the 16-row tile
    (32, 4096, 8192),  # at the 32-row tile
    (48, 4096, 8192),  # middle of the 32-64-row range
    (96, 4096, 8192),  # middle of the 64-128-row range
    (127, 4096, 8192),  # last row before the 128-row tile
    (5, 128, 256),  # minimum K of one group, two N groups
    (64, 1024, 1024),  # small square
)

CORE_CASES = PERF_CASES + EXTRA_CASES

# Upstream DeepSpeed's fp8 GEMM is a CUDA extension: only the NVIDIA backend
# runs it, both as the reference and as a subject of its own check. Every other
# vendor compares FlagTrain against the torch oracle only.
_DEEPSPEED_BASELINE_VENDORS = {"nvidia"}


def make_test_inputs(m, k, n, dtype, group_size, device):
    """Generate deterministic encoded weights without a quantizer."""
    generator = torch.Generator(device="cpu").manual_seed(20260922)
    x = torch.randn(m, k, generator=generator).to(dtype)
    magnitude = torch.randint(32, 88, (k, n), generator=generator, dtype=torch.int32)
    sign = torch.randint(0, 2, (k, n), generator=generator, dtype=torch.int32)
    weight = (magnitude | (sign << 7)).to(torch.uint8)
    groups = (k * n + group_size - 1) // group_size
    scale = 0.125 + 0.125 * torch.rand(groups, 1, generator=generator)
    return x.to(device), weight.to(device), scale.to(device)


def _to_device(*tensors):
    """Move host-built operands to the active backend device."""
    return tuple(t.to(flag_train.device) for t in tensors)


@contextlib.contextmanager
def strict_matmul_context():
    """Keep reference FP32 accumulation precise and restore process settings."""
    # These precision controls belong to CUDA/ROCm, not every PrivateUse1 backend.
    if torch.device(flag_train.device).type != "cuda":
        yield
        return
    backend = torch.backends.cuda.matmul
    names = (
        "allow_tf32",
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
    )
    previous = {
        name: getattr(backend, name) for name in names if hasattr(backend, name)
    }
    try:
        for name in previous:
            setattr(backend, name, False)
        yield
    finally:
        for name, value in previous.items():
            setattr(backend, name, value)


def decode_custom_e4m3(weight, scale, group_size, dtype):
    """Independent arithmetic decoder, not the Triton/CUDA bitcast algorithm.

    Every byte is finite; code 0 is +2**-7 before scale, and exponent 15 is
    normal. This intentionally does NOT use torch.float8_e4m3fn semantics.
    Decode by rows to bound temporary memory for the 4096x8192 core weights.
    """
    k, n = weight.shape
    decoded = torch.empty_like(weight, dtype=dtype)
    scales = scale.reshape(-1)
    for start in range(0, k, 128):
        codes = weight[start : start + 128].to(torch.int32)
        sign = 1.0 - 2.0 * ((codes >> 7) & 1).to(torch.float32)
        exponent = (codes >> 3) & 15
        mantissa = codes & 7
        # (1 + mantissa/8) * 2**(exponent-7), evaluated exactly: shifting the
        # integer is exact in int32/FP32, while device exp2 may approximate even
        # integer powers of two. This stays independent of the kernel's bitcasts.
        magnitude = ((8 + mantissa) << exponent).to(torch.float32) * (1.0 / 1024)
        unscaled = sign * magnitude
        groups = (
            torch.arange(
                start * n,
                start * n + codes.numel(),
                device=weight.device,
                dtype=torch.int32,
            ).reshape_as(codes)
            // group_size
        )
        # The kernel multiplies in FP32 before rounding to the operand dtype.
        # Reproducing that ordering avoids an FP64->FP16 double rounding.
        decoded[start : start + 128] = (unscaled.float() * scales[groups]).to(dtype)
    return decoded


def torch_reference(x, weight, scale, group_size):
    # --ref cpu must move operands before decoding/matmul, not just the result.
    x, weight, scale = (utils.to_reference(t) for t in (x, weight, scale))
    decoded = decode_custom_e4m3(weight, scale, group_size, x.dtype)
    return (x.float() @ decoded.float()).to(x.dtype)


def _load_deepspeed_fp8_gemm():
    """``(op, reason)``: upstream ``matmul_fp8_triton`` on NVIDIA, else ``None``."""
    if flag_train.vendor_name not in _DEEPSPEED_BASELINE_VENDORS:
        return None, "runs only on the NVIDIA backend"
    try:
        # Importing DeepSpeed probes every op builder and prints a warning for
        # each CUDA extension when the image has no nvcc. The pure-Triton
        # kernel used here needs none of them, so keep that expected probe
        # output out of the test log.
        with contextlib.redirect_stdout(io.StringIO()):
            from deepspeed.ops.fp_quantizer.fp8_gemm_triton import matmul_fp8_triton
    except Exception as exc:
        warnings.warn(
            f"{flag_train.vendor_name!r} is expected to use DeepSpeed's "
            f"fp8_gemm_triton as a reference, but it could not be loaded: "
            f"{exc!r}. Falling back to the torch reference only.",
            stacklevel=2,
        )
        return None, f"could not be loaded: {exc!r}"
    return matmul_fp8_triton, None


_DEEPSPEED_FP8_GEMM, _DEEPSPEED_REASON = _load_deepspeed_fp8_gemm()

requires_deepspeed_reference = pytest.mark.skipif(
    _DEEPSPEED_FP8_GEMM is None,
    reason=f"DeepSpeed's fp8_gemm_triton reference {_DEEPSPEED_REASON}.",
)


def core_reference(x, weight, scale, group_size):
    """``(reference, name)``: upstream DeepSpeed when it may run, else torch."""
    if _DEEPSPEED_FP8_GEMM is not None and not utils.TO_CPU:
        return _DEEPSPEED_FP8_GEMM(x, weight, scale, group_size), "deepspeed"
    return torch_reference(x, weight, scale, group_size), "torch"


def _mean_relative_error(actual, reference, *, upcast):
    if upcast:
        actual, reference = actual.float(), reference.float()
    return ((actual - reference).abs() / (actual.abs() + 1e-5)).mean().item()


def assert_fp8_close(actual, reference, *, mean_relative=True):
    """Use repository assertions and a predeclared FP8 GEMM-specific atol.

    Repository rtol is unchanged: BF16 .016 and FP16 .001 (stricter than the
    standalone test's .002). The absolute term handles near-zero cancellation;
    it is fixed before testing, not scaled by K or observed output errors.
    """
    actual, reference = utils.to_reference(actual), utils.to_reference(reference)
    assert torch.isfinite(actual).all(), "candidate/baseline has nonfinite values"
    assert torch.isfinite(reference).all(), "reference has nonfinite values"
    utils.train_assert_close(actual, reference, actual.dtype, atol=ATOL[actual.dtype])
    if mean_relative and actual.numel():
        error = _mean_relative_error(actual, reference, upcast=False)
        assert error < 0.004, f"mean relative error {error:.8g} must be <0.004"
        error = _mean_relative_error(actual, reference, upcast=True)
        assert error < 0.004, f"FP32 mean relative error {error:.8g} must be <0.004"


def assert_fp8_equal(actual, reference):
    utils.train_assert_equal(utils.to_reference(actual), utils.to_reference(reference))


@pytest.mark.parametrize("zero_scale", (False, True))
def test_fp8_gemm_triton_large_decoder_codes(zero_scale):
    """Cover all encodings and flat scales in large-M workspace paths."""
    generator = torch.Generator(device="cpu").manual_seed(20260922)
    x = (torch.randn((512, 128), generator=generator) * 0.25).to(torch.bfloat16)
    weight = (torch.arange(128 * 256) % 256).to(torch.uint8).reshape(128, 256)
    scale = 0.123 + 0.037 * (torch.arange(256, dtype=torch.float32) % 7)
    scale[::7] = 0
    if zero_scale:
        scale.zero_()
    x, weight, scale = _to_device(x, weight, scale)
    actual = flag_train.deepspeed.fp8_gemm_triton(x, weight, scale, 128)
    reference = torch_reference(x, weight, scale, 128)
    if zero_scale:
        assert_fp8_equal(actual, reference)
    else:
        assert_fp8_close(actual, reference, mean_relative=False)


@pytest.mark.parametrize("m", (1, 17, 1024))
def test_fp8_gemm_triton_does_not_cache_inputs(m):
    """Fused and workspace paths must observe input mutations on every call."""
    device = flag_train.device
    x = torch.ones((m, 128), dtype=torch.bfloat16, device=device)
    weight = torch.zeros((128, 128), dtype=torch.uint8, device=device)
    scale = torch.full((128, 1), 1 / 128, dtype=torch.float32, device=device)
    for code, scale_value, activation, expected in (
        (0, 1 / 128, 1, 1 / 128),
        (127, 1 / 128, 1, 480),
        (127, 1 / 64, 1, 960),
        (127, 1 / 64, 0, 0),
    ):
        weight.fill_(code)
        scale.fill_(scale_value)
        x.fill_(activation)
        actual = flag_train.deepspeed.fp8_gemm_triton(x, weight, scale, 128)
        utils.train_assert_equal(
            actual.cpu(), torch.full((m, 128), expected, dtype=x.dtype)
        )


@pytest.fixture(scope="module", autouse=True)
def fp8_environment():
    if not utils.bf16_is_supported:
        pytest.skip("The active backend does not support BF16")
    with strict_matmul_context():
        yield


_CORE_PARAMS = [
    pytest.param(
        (m, k, n, dtype),
        id=f"M{m}-K{k}-N{n}-{str(dtype).removeprefix('torch.')}",
    )
    for dtype in DTYPES
    for m, k, n in CORE_CASES
]


@pytest.fixture(scope="module", params=_CORE_PARAMS)
def core_inputs(request):
    m, k, n, dtype = request.param
    return make_test_inputs(m, k, n, dtype, CORE_GROUP_SIZE, flag_train.device)


@pytest.fixture(scope="module")
def core_case(core_inputs):
    x, weight, scale = core_inputs
    reference, reference_name = core_reference(x, weight, scale, CORE_GROUP_SIZE)
    return x, weight, scale, reference, reference_name


def test_fp8_gemm_triton_candidate_vs_reference(core_case, record_property):
    """DeepSpeed on NVIDIA; the torch oracle on every other backend."""
    x, weight, scale, reference, reference_name = core_case
    record_property("reference", reference_name)
    actual = flag_train.deepspeed.fp8_gemm_triton(x, weight, scale, CORE_GROUP_SIZE)
    assert_fp8_close(actual, reference)


@requires_deepspeed_reference
def test_fp8_gemm_triton_flagtrain_vs_deepspeed(core_inputs):
    """NVIDIA: the candidate must match the upstream kernel on every shape."""
    x, weight, scale = core_inputs
    expected = _DEEPSPEED_FP8_GEMM(x, weight, scale, CORE_GROUP_SIZE)
    actual = flag_train.deepspeed.fp8_gemm_triton(x, weight, scale, CORE_GROUP_SIZE)
    assert_fp8_close(actual, expected)


@requires_deepspeed_reference
def test_fp8_gemm_triton_deepspeed_vs_torch(core_inputs):
    """NVIDIA: check the upstream baseline itself against the torch oracle."""
    x, weight, scale = core_inputs
    actual = _DEEPSPEED_FP8_GEMM(x, weight, scale, CORE_GROUP_SIZE)
    reference = torch_reference(x, weight, scale, CORE_GROUP_SIZE)
    assert_fp8_close(actual, reference)


# All shapes below are tested against the mathematical oracle, not broadened
# into a claim that DeepSpeed's original wrapper supports these extensions.
EDGE_CASES = (
    ("all_256_codes", 1, 1, 256, 128),
    ("tails_mnk_flat_group", 5, 133, 77, 17),
    ("group_crosses_n_tile", 9, 129, 193, 96),
    ("noncontiguous_activation", 7, 65, 71, 23),
    ("negative_activations_and_codes", 4, 31, 67, 19),
    ("zero_scale", 3, 17, 69, 13),
    ("large_decoded_range", 3, 17, 65, 29),
    ("medium_m_before_boundary", 16, 256, 256, 128),
    ("medium_m_at_boundary", 17, 256, 256, 128),
    ("medium_m_tile_end", 32, 256, 256, 128),
    ("medium_m_next_tile", 33, 256, 256, 128),
    ("medium_m_range_end", 64, 256, 256, 128),
    ("medium_m_after_boundary", 65, 256, 256, 128),
    ("noncontiguous_activation_medium_m", 33, 256, 256, 128),
    ("medium_m_unaligned_k", 33, 133, 256, 128),
    ("medium_m_unaligned_n", 33, 256, 193, 128),
    ("medium_m_other_group", 33, 256, 256, 96),
    ("scale_group_spans_n_tiles", 33, 65, 256, 256),
    ("scale_group_larger_than_n_tile", 17, 129, 512, 512),
    ("scale_group_unaligned_tail", 65, 67, 513, 512),
    ("medium_m_last_small_tile", 128, 256, 256, 128),
    ("medium_m_next_large_tile", 129, 256, 256, 128),
    ("large_m_before_boundary", 511, 256, 256, 128),
    ("large_m_at_boundary", 512, 256, 256, 128),
    ("large_m_partial_tiles", 513, 256, 384, 128),
    ("noncontiguous_activation_large_m", 513, 256, 256, 128),
    ("large_m_generic_layout", 512, 133, 77, 17),
    ("large_m_before_workspace", 1023, 256, 256, 128),
    ("large_m_at_workspace", 1024, 256, 256, 128),
    ("large_m_workspace_partial_tile", 1025, 256, 256, 128),
    ("noncontiguous_activation_workspace", 1025, 256, 256, 128),
    ("large_m_workspace_unaligned_k", 1024, 133, 256, 128),
    ("large_m_workspace_other_group", 1024, 256, 256, 96),
    ("empty_m", 0, 17, 19, 7),
    ("empty_n", 3, 17, 0, 7),
    ("empty_k", 3, 0, 19, 7),
)

# Cases whose result must match the oracle bit for bit.
_EXACT_EDGE_CASES = frozenset(
    ("all_256_codes", "zero_scale", "empty_m", "empty_n", "empty_k")
)


def _edge_inputs(name, m, k, n, group_size, dtype):
    """Host-built operands for one edge case, then moved to the device.

    Building on the CPU keeps the same bytes on every vendor, including those
    without device RNG.
    """
    generator = torch.Generator(device="cpu").manual_seed(20260922)
    noncontiguous = name.startswith("noncontiguous_activation")
    shape = (k, m) if noncontiguous else (m, k)
    x = (torch.randn(shape, generator=generator) * 0.5).to(dtype)
    if noncontiguous:
        x = x.t()
        assert not x.is_contiguous()

    index = torch.arange(k * n)
    codes = (index * 73 + 19) % 256
    groups = (k * n + group_size - 1) // group_size
    scales = (8 + 2 * (torch.arange(groups) % 4)).float() / 1024

    if name == "all_256_codes":
        x.fill_(1)
        codes = index % 256
        scales.fill_(1 / 128)
    elif name == "negative_activations_and_codes":
        x = -x.abs() - 0.03125
        codes = 128 + ((index * 37 + 11) % 128)
    elif name == "zero_scale":
        scales.zero_()
    elif name == "large_decoded_range":
        x *= 0.25
        choices = torch.tensor([0x7F, 0xFF, 0x78, 0xF8, 0, 0x80])
        codes = choices[index % choices.numel()]
        scales = torch.tensor([0.25, 0.5, 0.75, 1.0])[torch.arange(groups) % 4]

    weight = codes.to(torch.uint8).reshape(k, n).contiguous()
    # Cover both the usual [groups, 1] layout and a flat scale tensor.
    if name != "group_crosses_n_tile":
        scales = scales.reshape(groups, 1)
    return _to_device(x, weight, scales)


def test_fp8_gemm_triton_oracle_contract():
    codes = torch.arange(256, device=flag_train.device).to(torch.uint8).reshape(1, 256)
    scale = torch.tensor([1 / 128], dtype=torch.float32, device=flag_train.device)
    values = decode_custom_e4m3(
        utils.to_reference(codes), utils.to_reference(scale), 256, torch.float32
    ).reshape(-1)
    assert values[0].item() == math.ldexp(1.0, -14)  # not zero/subnormal
    assert values[120].item() == 2.0  # exponent 15 is finite
    assert values[127].item() == 3.75
    assert values[255].item() == -3.75
    assert torch.isfinite(values).all()
    utils.train_assert_equal(values[:128], -values[128:])
    # Check every encoding exactly against scalar arithmetic, including on
    # backends whose floating-point exp2 is not exact at integer exponents.
    expected = torch.tensor(
        [
            math.ldexp(
                (-1.0 if code & 128 else 1.0) * (8 + (code & 7)),
                ((code >> 3) & 15) - 17,
            )
            for code in range(256)
        ],
        dtype=torch.float32,
        device=values.device,
    )
    utils.train_assert_equal(values, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "name,m,k,n,group_size", EDGE_CASES, ids=[c[0] for c in EDGE_CASES]
)
def test_fp8_gemm_triton_edges(name, m, k, n, group_size, dtype):
    x, weight, scales = _edge_inputs(name, m, k, n, group_size, dtype)
    reference = torch_reference(x, weight, scales, group_size)
    actual = flag_train.deepspeed.fp8_gemm_triton(x, weight, scales, group_size)
    if name in _EXACT_EDGE_CASES:
        assert_fp8_equal(actual, reference)
    elif name == "large_decoded_range":
        # Retain the predeclared standalone large-range policy, not an observed
        # error-derived tolerance. Atol grows with the reference RMS only here.
        rms = reference.cpu().double().square().mean().sqrt().item()
        factor = 0.004 if dtype == torch.bfloat16 else 0.0005
        assert torch.isfinite(actual).all()
        utils.train_assert_close(
            utils.to_reference(actual),
            utils.to_reference(reference),
            dtype,
            atol=max(ATOL[dtype], factor * rms),
        )
    else:
        assert_fp8_close(actual, reference, mean_relative=False)


INVALID_CASES = (
    ("float32_activation", TypeError),
    ("int8_weight", TypeError),
    ("float16_scale", TypeError),
    ("rank1_activation", ValueError),
    ("rank1_weight", ValueError),
    ("incompatible_k", ValueError),
    ("wrong_scale_count", ValueError),
    ("zero_group", ValueError),
    ("negative_group", ValueError),
    ("float_group", ValueError),
    ("bool_group", ValueError),
    ("cpu_activation", ValueError),
    ("noncontiguous_weight", ValueError),
    ("noncontiguous_scale", ValueError),
)

# Each entry turns the valid operands into the one invalid variant it names.
_INVALID_MUTATIONS = {
    "float32_activation": lambda x, w, s, g: (x.float(), w, s, g),
    "int8_weight": lambda x, w, s, g: (x, w.to(torch.int8), s, g),
    "float16_scale": lambda x, w, s, g: (x, w, s.half(), g),
    "rank1_activation": lambda x, w, s, g: (x.reshape(-1), w, s, g),
    "rank1_weight": lambda x, w, s, g: (x, w.reshape(-1), s, g),
    "incompatible_k": lambda x, w, s, g: (x[:, :2], w, s, g),
    "wrong_scale_count": lambda x, w, s, g: (x, w, s[:-1], g),
    "zero_group": lambda x, w, s, g: (x, w, s, 0),
    "negative_group": lambda x, w, s, g: (x, w, s, -4),
    "float_group": lambda x, w, s, g: (x, w, s, 4.0),
    "bool_group": lambda x, w, s, g: (x, w, s, True),
    "cpu_activation": lambda x, w, s, g: (x.cpu(), w, s, g),
    "noncontiguous_weight": lambda x, w, s, g: (x, w.t().contiguous().t(), s, g),
    "noncontiguous_scale": lambda x, w, s, g: (
        x,
        w,
        torch.full((8,), 1 / 128, dtype=torch.float32, device=x.device)[::2],
        g,
    ),
}


@pytest.mark.parametrize("case,error", INVALID_CASES, ids=[c[0] for c in INVALID_CASES])
def test_fp8_gemm_triton_invalid_inputs(case, error):
    device = flag_train.device
    x = torch.ones((2, 3), dtype=torch.bfloat16, device=device)
    weight = torch.arange(15, device=device).to(torch.uint8).reshape(3, 5)
    scale = torch.full((4, 1), 1 / 128, dtype=torch.float32, device=device)
    x, weight, scale, group = _INVALID_MUTATIONS[case](x, weight, scale, 4)
    with pytest.raises(error):
        flag_train.deepspeed.fp8_gemm_triton(x, weight, scale, group)
