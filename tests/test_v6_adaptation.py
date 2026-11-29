from copy import deepcopy

import pytest
import torch

from btt25.model import OfficialGRU, gaussian_kernel, smooth_valid
from btt25.phone_word_inference import supported_emission_cache
from btt25.v6_adaptation import AdaptationEncoder


@pytest.mark.parametrize("name", ["first80", "all80", "distill80", "raw_frozen80", "raw_first80",
                                   "wave_frozen80", "wave_first80", "raw_wave_first80", "state_first80", "elapsed80"])
def test_warm_start_and_prefix(name):
    torch.set_num_threads(1)
    torch.manual_seed(71)
    base = OfficialGRU(8, 12, 2, 41, n_layers=3).eval()
    kernel = gaussian_kernel()
    x = torch.randn(1, 103, 8)
    model = AdaptationEncoder(deepcopy(base), name, kernel)
    expected = base(smooth_valid(x, kernel), [1])
    actual = model(x, 1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    short = model(x[:, :56], 1)
    assert short.shape[1] == model.output_length(56)
    torch.testing.assert_close(short, actual[:, :short.shape[1]], atol=2e-6, rtol=2e-5)
    actual.square().sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if name.endswith("_frozen80"):
        assert all("parametrizations" in key or key.startswith("wave.") for key in model.trainable_state())
        extra = model.gru.parametrizations.weight_ih_l0.original
        assert torch.count_nonzero(extra.grad) > 0
        with torch.no_grad():
            extra.add_(extra.grad, alpha=-.01)
        assert not torch.equal(model(x, 1), actual)


@pytest.mark.parametrize("interval", [40, 60])
def test_elapsed_gate_changes_dynamics_at_the_declared_clock(interval):
    torch.set_num_threads(1)
    base = OfficialGRU(8, 12, 2, 41, n_layers=3).eval()
    kernel = gaussian_kernel()
    models = [AdaptationEncoder(deepcopy(base), f"{gate}{interval}", kernel)
              for gate in ("ordinary", "bias", "elapsed")]
    x = torch.randn(1, 81, 8)
    pred = [m(x, 0) for m in models]
    assert all(y.shape[1] == models[0].output_length(81) for y in pred)
    assert not torch.allclose(pred[0], pred[2])
    assert not torch.allclose(pred[1], pred[2])


def test_expanded_decoder_recognizes_registered_v6_cache_only():
    kernel = gaussian_kernel()
    model = AdaptationEncoder(OfficialGRU(8, 12, 2, 41, n_layers=3), "elapsed60", kernel)
    receipt = {"condition": "elapsed60", "contract": model.contract}
    origin = {"hashes": {"v6_adaptation.py": "a" * 64}}
    assert supported_emission_cache(receipt, origin)
    assert not supported_emission_cache(receipt, {})
    assert not supported_emission_cache({**receipt, "condition": "elapsed40"}, origin)
    invalid = {**receipt, "contract": {**model.contract, "blank": 1}}
    assert not supported_emission_cache(invalid, origin)
    assert supported_emission_cache({"contract": {"matrix_version": 1}}, {})
