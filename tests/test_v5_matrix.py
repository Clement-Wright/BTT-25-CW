from copy import deepcopy

import pytest
import torch

from btt25.model import OfficialGRU, gaussian_kernel, smooth_valid
from btt25.v5_matrix import FRONT, GEOMETRY, MatrixEncoder, SPECS, geometry


def test_geometry_full_factorial_and_model_output():
    assert len(GEOMETRY) == 120
    assert len({(s.grid_ms, s.patch, s.stride) for s in GEOMETRY.values()}) == 120
    torch.set_num_threads(1)
    base = OfficialGRU(8, 16, 2, 41, n_layers=3).eval()
    x = torch.randn(1, 91, 8)
    kernel = gaussian_kernel()
    for name in SPECS:
        model = MatrixEncoder(deepcopy(base), name, kernel).eval()
        with torch.no_grad():
            full = model(x, 0)
            prefix = model(x[:, :79], 0)
        assert full.shape == (1, geometry(name, 91), 41)
        assert prefix.shape == (1, geometry(name, 79), 41)
        torch.testing.assert_close(prefix, full[:, :prefix.size(1)], atol=2e-6, rtol=2e-5)
    control = MatrixEncoder(deepcopy(base), "b20_p14_s4", kernel).eval()
    torch.testing.assert_close(control(x, 0), base(smooth_valid(x, kernel), [0]))


@pytest.mark.parametrize("method", ["static_bank", "activity_bank", "spectral_bank", "raw_residual"])
def test_smoothing_initializes_at_exact_baseline_and_learns(method):
    torch.set_num_threads(1)
    base = OfficialGRU(8, 16, 2, 41, n_layers=3)
    x = torch.randn(1, 51, 8)
    kernel = gaussian_kernel()
    name = f"learned20_{method}"
    assert name in FRONT
    model = MatrixEncoder(base, name, kernel)
    y = model.smooth(x)
    torch.testing.assert_close(y, smooth_valid(x, kernel), rtol=0, atol=0)
    y.square().mean().backward()
    gradients = [p.grad for p in model.bank.parameters() if p.grad is not None]
    assert all(g.isfinite().all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
