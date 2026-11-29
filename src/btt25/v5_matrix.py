"""Factorial input geometry and matched smoother controls for T15."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .model import smooth_valid
from .v4_rate import RateEncoder, RateSpec
from .v4_rate_study import parser_for, study


@dataclass(frozen=True)
class MatrixSpec:
    grid_ms: int = 20
    patch: int = 14
    stride: int = 4
    learned_front: bool = False
    smoother: str = "gaussian"


GRIDS = (10, 20, 40)
PATCHES = (8, 9, 10, 11, 14, 16, 20, 21, 25, 30)
STRIDES = (1, 2, 3, 4)
TAPS = {10: 17, 20: 9, 40: 5}

GEOMETRY = {
    f"b{grid}_p{patch}_s{stride}": MatrixSpec(grid, patch, stride)
    for grid, patch, stride in product(GRIDS, PATCHES, STRIDES)
}
FRONT = {
    "learned14": MatrixSpec(learned_front=True),
    **{f"learned{size}": MatrixSpec(patch=size, learned_front=True) for size in (20, 25, 30)},
    **{f"learned20_{method}": MatrixSpec(patch=20, learned_front=True, smoother=method)
       for method in ("mean", "hann", "static_bank", "activity_bank", "spectral_bank", "raw_residual")},
}
SPECS = {**GEOMETRY, **FRONT}
PRIORITY = ("b20_p14_s4", "b20_p20_s4", "learned14", "learned20", "learned20_mean",
            "learned25", "learned30", "learned20_raw_residual", "b20_p30_s4",
            "learned20_hann", "learned20_static_bank", "learned20_activity_bank", "learned20_spectral_bank")


def geometry(name, raw_frames):
    spec = SPECS[name]
    bins = raw_frames * 20 // spec.grid_ms
    return max(0, 1 + (bins - TAPS[spec.grid_ms] + 1 - spec.patch) // spec.stride)


class FilterBank(nn.Module):
    """Mix aligned low-pass views using per-group activity and trailing context."""
    def __init__(self, channels, gaussian, method):
        super().__init__()
        self.method = method
        self.groups = min(8, channels)
        if channels % self.groups:
            raise ValueError("Filter groups must divide the feature count")
        time = torch.arange(9, dtype=gaussian.dtype) - 4
        narrow = torch.exp(-.5 * time.square())
        wide = torch.exp(-.5 * (time / 3).square())
        hann = torch.hann_window(9, periodic=False)
        delta = (time == 0).to(time.dtype)
        kernels = torch.stack((narrow, wide, hann, delta))
        self.register_buffer("alternatives", kernels / kernels.sum(-1, keepdim=True))
        if method == "static_bank":
            self.offset = nn.Parameter(torch.zeros(self.groups, len(kernels)))
        elif method == "raw_residual":
            self.offset = nn.Parameter(torch.zeros(self.groups, 1))
        else:
            width = 6 if method == "spectral_bank" else 4
            self.controller = nn.Sequential(nn.Linear(width, 16), nn.SiLU(), nn.Linear(16, len(kernels)))
            nn.init.zeros_(self.controller[-1].weight)
            nn.init.zeros_(self.controller[-1].bias)

    def forward(self, x, baseline):
        batch, frames, channels = baseline.shape
        base = baseline.reshape(batch, frames, self.groups, -1)
        windows = x.unfold(1, 9, 1).reshape(batch, frames, self.groups, -1, 9)
        if self.method == "raw_residual":
            return (base + self.offset.tanh() * (windows[..., 4] - base)).reshape_as(baseline)
        alternatives = windows @ self.alternatives.T
        if self.method == "static_bank":
            offsets = self.offset
        else:
            derivative = windows.diff(dim=-1)
            speed = derivative.square().mean((-2, -1)).sqrt()
            curvature = derivative.diff(dim=-1).abs().mean((-2, -1))
            variation = windows.var(dim=-1, unbiased=False).mean(-1).sqrt()
            history = F.avg_pool1d(F.pad(speed.transpose(1, 2), (15, 0), mode="replicate"), 16, stride=1)
            stats = [speed, curvature, variation, history.transpose(1, 2)]
            if self.method == "spectral_bank":
                centered = (windows - windows.mean(-1, keepdim=True)) * self.alternatives[2]
                power = torch.fft.rfft(centered, dim=-1).abs().square().mean(-2)
                stats.extend((power[..., 1:3].sum(-1).sqrt(), power[..., 3:].sum(-1).sqrt()))
            offsets = self.controller(torch.stack(stats, -1).log1p())
        weights = offsets.tanh().unsqueeze(-2)
        # Signed residual coefficients allow exact Gaussian initialization and
        # nonzero controller gradients without an overwhelmingly large prior logit.
        return (base + ((alternatives - base.unsqueeze(-1)) * weights).mean(-1)).reshape_as(baseline)


class MatrixEncoder(RateEncoder):
    def __init__(self, official_cpu, condition, kernel_cpu):
        cfg = SPECS[condition]
        spec = RateSpec(cfg.grid_ms, cfg.patch, cfg.stride,
                        front="input_transform" if cfg.learned_front else "official")
        super().__init__(official_cpu, condition, kernel_cpu, spec=spec)
        self.contract.update(smoother=cfg.smoother, matrix_version=1)
        self.method = cfg.smoother
        if self.method == "mean":
            self.kernel.copy_(self.kernel.new_tensor([0, 0, .2, .2, .2, .2, .2, 0, 0]))
        elif self.method == "hann":
            weights = torch.hann_window(len(self.kernel), periodic=False)
            self.kernel.copy_(weights / weights.sum())
        elif self.method != "gaussian":
            self.bank = FilterBank(official_cpu.neural_dim, self.kernel, self.method)

    def output_length(self, frames):
        return geometry(self.condition, frames)

    def smooth(self, x):
        baseline = super().smooth(x)
        return self.bank(x, baseline) if hasattr(self, "bank") else baseline


def main():
    parser = parser_for(SPECS)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    study(args, encoder=MatrixEncoder, conditions=SPECS, length=geometry,
          extra_sources=(Path(__file__),), seed=args.seed)


if __name__ == "__main__":
    main()
