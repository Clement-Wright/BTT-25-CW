from copy import deepcopy

import pytest
import torch

from btt25.model import OfficialGRU, gaussian_kernel
from btt25.v5_extensions import EXTENSIONS, ExtensionEncoder
from btt25.v5_matrix import MatrixEncoder


@pytest.mark.parametrize("name", EXTENSIONS)
def test_extension_warm_start_causality_and_gradients(name):
    torch.set_num_threads(1)
    torch.manual_seed(1)
    base = OfficialGRU(8, 16, 2, 41, n_layers=3)
    kernel = gaussian_kernel()
    control = MatrixEncoder(deepcopy(base), "learned20", kernel)
    model = ExtensionEncoder(base, name, kernel)
    x = torch.randn(1, 91, 8)
    output = model(x, 0)
    if name == "learned20_event":
        expected = control(x, 0).repeat_interleave(4, dim=1)[:, :output.shape[1]]
        parameter = model.change_logits.weight
    else:
        expected = control(x, 0)
        parameter = model.gru.weight_ih_l0 if name == "learned20_native" else model.bank.controller[-1].weight
    torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-5)
    prefix = model(x[:, :72], 0)
    assert prefix.size(1) == model.output_length(72)
    torch.testing.assert_close(prefix, output[:, :prefix.size(1)], atol=2e-6, rtol=2e-5)
    output.square().mean().backward()
    assert parameter.grad is not None and parameter.grad.isfinite().all()
    assert parameter.grad.abs().sum() > 0
