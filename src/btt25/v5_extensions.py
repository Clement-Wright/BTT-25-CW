"""Follow-up controls at the native 20 ms acquisition grid."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import v5_matrix as matrix
from .model import smooth_valid
from .v4_rate_study import parser_for, study


EXTENSIONS = {
    "learned20_native": matrix.SPECS["learned20"],
    "learned20_morlet": matrix.SPECS["learned20"],
    "learned20_event": matrix.SPECS["learned20"],
}


def output_frames(name, frames):
    if name == "learned20_event":
        return max(0, frames - 27)
    return matrix.geometry("learned20", frames)


class MorletSmoother(nn.Module):
    def __init__(self):
        super().__init__()
        time = torch.arange(-4., 5.)
        envelope = torch.exp(-.5 * (time / 2).square())
        frequencies = torch.tensor([6., 12.])[:, None] * .020 * 2 * torch.pi
        real, imaginary = envelope * (frequencies * time).cos(), envelope * (frequencies * time).sin()
        oscillations = torch.cat((real, imaginary))
        oscillations -= oscillations.mean(dim=-1, keepdim=True)
        self.register_buffer("wavelets", oscillations / oscillations.norm(dim=-1, keepdim=True))
        self.controller = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.controller[-1].weight)
        nn.init.zeros_(self.controller[-1].bias)

    def forward(self, features, baseline):
        windows = features.unfold(1, 9, 1)
        batch, frames, channels, _ = windows.shape
        groups = min(8, channels)
        windows = windows.reshape(batch, frames, groups, -1, 9)
        responses = windows @ self.wavelets.T
        power = responses.square().mean(-2)
        amplitude = (power[..., :2] + power[..., 2:] + 1e-8).sqrt()
        history = F.avg_pool1d(F.pad(amplitude.flatten(-2).transpose(1, 2), (15, 0), mode="replicate"),
                               16, stride=1).transpose(1, 2).reshape_as(amplitude)
        coefficients = self.controller(torch.cat((amplitude, history), dim=-1).log1p()).tanh()
        base = baseline.reshape(batch, frames, groups, -1)
        center = windows[..., 4]
        return (base + coefficients * (center - base)).reshape_as(baseline)


class ExtensionEncoder(matrix.MatrixEncoder):
    def __init__(self, parent, condition, kernel):
        super().__init__(parent, "learned20", kernel)
        self.condition = condition
        self.contract.update(condition=condition)
        if condition == "learned20_native":
            width = self.spec.patch
            channels = parent.neural_dim
            interpolation = F.interpolate(torch.eye(width)[None], size=self.base_patch,
                                          mode="linear", align_corners=True)[0].T
            old = self.gru.weight_ih_l0
            widened = torch.einsum("opc,pq->oqc", old.reshape(old.shape[0], self.base_patch, channels),
                                   interpolation).flatten(1)
            self.gru.weight_ih_l0 = nn.Parameter(widened)
            self.gru.input_size = width * channels
            self.base_patch = width
            self.contract["native_projection"] = "full first GRU input matrix"
        elif condition == "learned20_morlet":
            self.bank = MorletSmoother()
            self.contract["smoother"] = "Morlet quadrature residual"
        else:
            channels, hidden = parent.neural_dim, parent.n_units
            self.event = nn.Sequential(nn.Linear(hidden + channels, 96), nn.SiLU())
            self.change_gate = nn.Linear(96, 1)
            self.change_logits = nn.Linear(96, parent.n_classes)
            nn.init.constant_(self.change_gate.bias, -2.)
            nn.init.zeros_(self.change_logits.weight)
            nn.init.zeros_(self.change_logits.bias)
            self.contract.update(emission_ms=20, recurrent_ms=80, transition_head="gated residual")

    def output_length(self, frames):
        return output_frames(self.condition, frames)

    def forward(self, features, day):
        if self.condition != "learned20_event":
            return super().forward(features, day)
        x = smooth_valid(features, self.kernel) @ self.days_w[day] + self.days_b[day]
        x = x + self.project_out(self.project_in(x))
        baseline = F.softsign(x)
        x = baseline + self.activation_mix.tanh() * (x.tanh() - baseline)
        patches = x.unfold(1, self.spec.patch, 1).transpose(-1, -2)
        ticks = patches[:, ::4]
        channels = x.shape[-1]
        anchors = F.interpolate(ticks.flatten(0, 1).transpose(1, 2), size=self.base_patch,
                                mode="linear", align_corners=True).transpose(1, 2).reshape(1, -1, self.base_patch * channels)
        initial = self.h0.expand(self.gru.num_layers, 1, self.gru.hidden_size).contiguous()
        state, _ = self.gru(anchors, initial)
        scores = self.out(state)
        positions = torch.arange(patches.shape[1], device=x.device)
        anchor = positions // 4
        delta = patches[..., -1, :] - patches[:, 4 * anchor, -1, :]
        fast = self.event(torch.cat((state[:, anchor], delta), dim=-1))
        gate = self.change_gate(fast).sigmoid() * (positions % 4 != 0)[None, :, None]
        return scores[:, anchor] + gate * self.change_logits(fast)


def main():
    parser = parser_for(EXTENSIONS)
    args = parser.parse_args()
    study(args, encoder=ExtensionEncoder, conditions=matrix.SPECS,
          length=matrix.geometry, extra_sources=(Path(__file__), Path(matrix.__file__)), seed=20261128)


if __name__ == "__main__":
    main()
