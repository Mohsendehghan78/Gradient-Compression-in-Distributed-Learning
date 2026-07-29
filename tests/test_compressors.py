from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gradcomp.compressors import (  # noqa: E402
    FP32_BYTES,
    IdentityCompressor,
    RandomKCompressor,
    SignCompressor,
    TopKCompressor,
    UniformQuantizer,
    WorkerCompressor,
    build_compressor,
    index_width,
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_identity_is_lossless_and_costs_four_bytes_per_element():
    x = torch.randn(7, 11)
    decoded, nbytes = IdentityCompressor().roundtrip(x)
    assert torch.equal(decoded, x)
    assert nbytes == x.numel() * FP32_BYTES


@pytest.mark.parametrize("bits", [8, 6, 4, 2])
def test_quantization_error_is_bounded_by_half_a_step(bits):
    x = torch.randn(2048)
    quantizer = UniformQuantizer(bits=bits)
    payload = quantizer.encode(x)
    decoded = quantizer.decode(payload)
    step = (x.max() - x.min()) / (2**bits - 1)
    assert (decoded - x).abs().max().item() <= step.item() / 2 + 1e-5
    assert decoded.shape == x.shape


def test_quantization_byte_count_matches_analytic_formula():
    x = torch.randn(1000)
    payload = UniformQuantizer(bits=8).encode(x)
    assert payload.nbytes == math.ceil(1000 * 8 / 8) + 4 + 4
    assert UniformQuantizer(bits=8).theoretical_ratio(1000) == pytest.approx(
        4000 / 1008
    )


def test_stochastic_quantization_averages_away_the_bias_of_nearest_rounding():
    x = torch.randn(4096)
    stochastic = UniformQuantizer(bits=4, stochastic=True)
    deterministic = UniformQuantizer(bits=4, stochastic=False)

    trials = 600
    accumulated = torch.zeros_like(x)
    for _ in range(trials):
        accumulated += stochastic.roundtrip(x)[0]
    stochastic_bias = (accumulated / trials - x).abs().mean().item()
    deterministic_bias = (deterministic.roundtrip(x)[0] - x).abs().mean().item()

    assert stochastic_bias < deterministic_bias / 5


def test_stochastic_quantization_bias_shrinks_with_more_samples():
    x = torch.randn(2048)
    quantizer = UniformQuantizer(bits=4, stochastic=True)

    def bias(trials: int) -> float:
        accumulated = torch.zeros_like(x)
        for _ in range(trials):
            accumulated += quantizer.roundtrip(x)[0]
        return (accumulated / trials - x).abs().mean().item()

    assert bias(1600) < bias(25)


def test_deterministic_quantization_is_biased_but_stable():
    x = torch.randn(512)
    quantizer = UniformQuantizer(bits=8)
    first = quantizer.roundtrip(x)[0]
    second = quantizer.roundtrip(x)[0]
    assert torch.equal(first, second)


@pytest.mark.parametrize("value", [3.5, 0.0, -2.25, 1e-7])
@pytest.mark.parametrize("bits", [8, 4, 1])
def test_zero_range_tensor_is_reconstructed_exactly(value, bits):
    x = torch.full((64,), value)
    decoded, _ = UniformQuantizer(bits=bits).roundtrip(x)
    assert torch.allclose(decoded, x, atol=1e-9)


def test_zero_gradient_stays_zero_under_every_compressor():
    x = torch.zeros(256)
    for compressor in (
        IdentityCompressor(),
        UniformQuantizer(bits=8),
        UniformQuantizer(bits=4, stochastic=True),
        TopKCompressor(ratio=0.1),
        RandomKCompressor(ratio=0.1),
        SignCompressor(),
    ):
        decoded, _ = compressor.roundtrip(x)
        assert torch.equal(decoded, x), compressor.name


def test_topk_keeps_exactly_k_largest_magnitudes():
    x = torch.randn(1000)
    compressor = TopKCompressor(ratio=0.1)
    decoded, nbytes = compressor.roundtrip(x)

    assert int((decoded != 0).sum().item()) == 100
    kept = decoded.nonzero().flatten()
    threshold = x.abs().sort(descending=True).values[99]
    assert x[kept].abs().min().item() >= threshold.item() - 1e-6
    assert torch.equal(decoded[kept], x[kept])
    assert nbytes == 100 * FP32_BYTES + 100 * index_width(1000) + 8


def test_topk_preserves_shape_for_conv_kernels():
    x = torch.randn(64, 32, 3, 3)
    decoded, _ = TopKCompressor(ratio=0.05).roundtrip(x)
    assert decoded.shape == x.shape


def test_index_width_shrinks_for_small_tensors():
    assert index_width(1000) == 2
    assert index_width(2**20) == 4


def test_randomk_keeps_k_elements_but_not_the_largest():
    x = torch.arange(1000).float()
    decoded, _ = RandomKCompressor(ratio=0.1).roundtrip(x)
    assert int((decoded != 0).sum().item()) == 100
    top_decoded, _ = TopKCompressor(ratio=0.1).roundtrip(x)
    assert not torch.equal(decoded, top_decoded)


def test_sign_compressor_matches_signs_and_costs_one_bit():
    x = torch.randn(800)
    decoded, nbytes = SignCompressor().roundtrip(x)
    assert torch.equal(decoded.sign(), torch.where(x >= 0, 1.0, -1.0))
    assert decoded.abs().unique().numel() == 1
    assert nbytes == math.ceil(800 / 8) + 4


def test_error_feedback_conserves_the_signal():
    worker = WorkerCompressor(TopKCompressor(ratio=0.1), error_feedback=True)
    x = torch.randn(500)
    decoded, _ = worker.process(0, x)
    assert torch.allclose(decoded + worker.memory[0], x, atol=1e-6)


def test_error_feedback_eventually_transmits_everything():
    worker = WorkerCompressor(TopKCompressor(ratio=0.1), error_feedback=True)
    x = torch.randn(200)
    transmitted = torch.zeros_like(x)
    for _ in range(60):
        decoded, _ = worker.process(0, torch.zeros_like(x))
        transmitted += decoded
    worker.reset()

    worker.memory[0] = x.clone()
    transmitted = torch.zeros_like(x)
    for _ in range(80):
        decoded, _ = worker.process(0, torch.zeros_like(x))
        transmitted += decoded
    assert torch.allclose(transmitted, x, atol=1e-4)


def test_without_error_feedback_no_memory_is_kept():
    worker = WorkerCompressor(TopKCompressor(ratio=0.1), error_feedback=False)
    worker.process(0, torch.randn(100))
    assert worker.memory == {}


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("identity", "identity"),
        ("none", "identity"),
        ("quant:8", "quantize"),
        ("quant:4:stochastic", "quantize"),
        ("topk:0.01", "topk"),
        ("randomk:0.1", "randomk"),
        ("sign", "sign"),
    ],
)
def test_build_compressor_accepts_documented_specs(spec, expected):
    assert build_compressor(spec).name == expected


def test_build_compressor_rejects_unknown_spec():
    with pytest.raises(ValueError):
        build_compressor("magic:9")


def test_quantizer_rejects_out_of_range_bit_widths():
    with pytest.raises(ValueError):
        UniformQuantizer(bits=0)
    with pytest.raises(ValueError):
        UniformQuantizer(bits=17)


def test_topk_rejects_invalid_ratio():
    with pytest.raises(ValueError):
        TopKCompressor(ratio=0.0)
    with pytest.raises(ValueError):
        TopKCompressor(ratio=1.5)


def test_measured_ratio_matches_theoretical_ratio():
    x = torch.randn(4096)
    for compressor in (
        UniformQuantizer(bits=8),
        UniformQuantizer(bits=4),
        TopKCompressor(ratio=0.1),
        SignCompressor(),
    ):
        _, nbytes = compressor.roundtrip(x)
        measured = x.numel() * FP32_BYTES / nbytes
        assert measured == pytest.approx(compressor.theoretical_ratio(x.numel()))
