import torch

from btt25.v5_clock import retention_logit


def test_retention_respects_physical_time_at_initialization():
    original = torch.linspace(-20., 20., 41, dtype=torch.float64)
    assert torch.equal(retention_logit(original, 80), original)
    for interval in (20, 40, 60, 160):
        shifted = retention_logit(original, interval)
        torch.testing.assert_close(shifted.sigmoid().pow(80 / interval), original.sigmoid())
