"""Matched adaptation and causal spectral input experiments for the T15 GRU."""
from dataclasses import dataclass
from pathlib import Path
import math

import torch
from torch import nn, Tensor
import torch.nn.functional as F
from torch.nn.utils import parametrize

from .model import output_length, smooth_valid
from .v4_rate import RateEncoder, RateSpec
from .v4_rate_study import parser_for, study
from .v5_clock import retention_logit


@dataclass(frozen=True)
class Adaptation:
    layers: str
    branch: str = "none"
    stride: int = 4
    gate: str = "ordinary"
    distill: bool = False


CONDITIONS = {
    "upper80": Adaptation("upper"),
    "first80": Adaptation("first"),
    "all80": Adaptation("all"),
    "distill80": Adaptation("all", distill=True),
    "raw_frozen80": Adaptation("frozen", "raw"),
    "raw_first80": Adaptation("first", "raw"),
    "mean_first80": Adaptation("first", "mean"),
    "wave_frozen80": Adaptation("frozen", "wave"),
    "wave_first80": Adaptation("first", "wave"),
    "raw_wave_first80": Adaptation("first", "raw_wave"),
    "state_first80": Adaptation("first", "state"),
    **{f"{gate}{20*stride}": Adaptation("all", stride=stride, gate=gate)
       for stride in (2, 3) for gate in ("ordinary", "bias", "elapsed")},
    "elapsed80": Adaptation("all", gate="elapsed"),
}


def length(condition, frames):
    return output_length(frames, effective_kernel=9, patch_size=14, patch_stride=CONDITIONS[condition].stride)


class WaveFeatures(nn.Module):
    """Supply quadrature coefficients at the actual observation time of each patch."""
    bands = ((2., 49), (4., 33), (6., 25), (9., 21), (12., 17), (16., 13))

    def __init__(self, channels):
        super().__init__()
        self.width = min(32, channels)
        self.projection = nn.Linear(channels, self.width, bias=False)
        longest = max(taps for _, taps in self.bands)
        filters = []
        for hz, taps in self.bands:
            t = (torch.arange(taps) - (taps - 1) / 2) * .02
            envelope = torch.exp(-.5 * (t / (.02 * (taps - 1) / 5)).square())
            for trig in (torch.cos, torch.sin):
                carrier = trig(2 * math.pi * hz * t)
                kernel = envelope * (carrier - (carrier * envelope).sum() / envelope.sum())
                filters.append(F.pad(kernel / kernel.norm(), (longest - taps, 0)))
        self.register_buffer("filters", torch.stack(filters))

    def forward(self, raw, anchor):
        projected = self.projection(raw)
        width = self.filters.shape[-1]
        # Raw index 21 is the right edge of the first complete Gaussian/patch window.
        windows = F.pad(projected, (0, 0, width - 1, 0)).unfold(1, width, 1)
        responses = windows[:, anchor] @ self.filters.T
        return responses.flatten(-2)


class KeepOriginalColumns(nn.Module):
    """Freeze the pretrained input columns while learning independent extra columns."""
    def __init__(self, source):
        super().__init__()
        self.register_buffer("source", source.detach().clone())

    def forward(self, appended):
        return torch.cat((self.source, appended), dim=-1)


@torch.jit.script
def adaptive_state(values: Tensor, gains: Tensor) -> Tensor:
    state = values[:, 0]
    states = [state]
    for i in range(1, values.size(1)):
        state = state + gains[:, i] * (values[:, i] - state)
        states.append(state)
    return torch.stack(states, 1)


@torch.jit.script
def elapsed_gru_layer(inputs: Tensor, initial: Tensor, recurrent: Tensor, bias: Tensor,
                      interval_ratio: float) -> Tensor:
    """PyTorch gate order is reset, update, candidate. Scale actual gate retention."""
    hidden = initial
    outputs = torch.jit.annotate(list[Tensor], [])
    for index in range(inputs.size(1)):
        left_r, left_z, left_n = inputs[:, index].chunk(3, -1)
        right_r, right_z, right_n = F.linear(hidden, recurrent, bias).chunk(3, -1)
        update = left_z + right_z
        reset = (left_r + right_r).sigmoid()
        candidate = (left_n + reset * right_n).tanh()
        amount = -torch.expm1(-interval_ratio * F.softplus(-update))
        hidden = hidden + amount * (candidate - hidden)
        outputs.append(hidden)
    return torch.stack(outputs, dim=1)


class AdaptationEncoder(RateEncoder):
    def __init__(self, original, condition, kernel):
        cfg = CONDITIONS[condition]
        super().__init__(original, condition, kernel, spec=RateSpec(stride=cfg.stride))
        if self.base_patch != 14 or len(kernel) != 9:
            raise ValueError("V6 requires the official 14-bin patch and nine-tap kernel")
        self.cfg = cfg
        self.distill = cfg.distill
        self.contract.update(adaptation=cfg.layers, branch=cfg.branch, gate=cfg.gate,
                             recurrent_ms=20 * cfg.stride, emission_ms=20 * cfg.stride,
                             loss="CTC+KL" if cfg.distill else "CTC")
        self.gru.requires_grad_(False)
        self.out.requires_grad_(cfg.layers in {"all", "upper"})
        for name, parameter in self.gru.named_parameters():
            layer = int(name.rsplit("_l", 1)[1])
            parameter.requires_grad_(cfg.layers == "all"
                                     or cfg.layers == "first" and layer == 0
                                     or cfg.layers == "upper" and layer >= self.gru.num_layers - 2)
        channels = original.neural_dim
        side_width = channels if cfg.branch in {"raw", "raw_wave", "state"} else 0
        if cfg.branch in {"wave", "raw_wave"}:
            self.wave = WaveFeatures(channels)
            side_width += self.wave.width * len(self.wave.bands) * 2
        if cfg.branch == "state":
            self.gain_bias = nn.Parameter(torch.zeros(channels))
            self.gain_activity = nn.Parameter(torch.zeros(channels))
        if cfg.branch == "mean":
            self.kernel.copy_(self.kernel.new_tensor([0, 0, .2, .2, .2, .2, .2, 0, 0]))
        if side_width:
            self.extend_input(side_width)
        if cfg.gate == "bias":
            with torch.no_grad():
                for layer in range(self.gru.num_layers):
                    h = self.gru.hidden_size
                    a = getattr(self.gru, f"bias_ih_l{layer}")[h:2*h]
                    b = getattr(self.gru, f"bias_hh_l{layer}")[h:2*h]
                    a.copy_(retention_logit(a + b, 20 * cfg.stride) - b)

    def extend_input(self, side_width):
        source = self.gru
        extended = nn.GRU(source.input_size + side_width, source.hidden_size,
                          source.num_layers, batch_first=True)
        source_state = source.state_dict()
        left = source.weight_ih_l0
        with torch.no_grad():
            for name, dest in extended.named_parameters():
                dest.requires_grad_(getattr(source, name).requires_grad)
                if name == "weight_ih_l0":
                    dest[:, :source.input_size].copy_(left)
                    dest[:, source.input_size:].zero_()
                else:
                    dest.copy_(source_state[name])
        if self.cfg.layers == "frozen":
            # The optimizer and checkpoints then contain only the new columns.
            parametrize.register_parametrization(
                extended, "weight_ih_l0", KeepOriginalColumns(left), unsafe=True)
            extended.parametrizations.weight_ih_l0.original = nn.Parameter(
                left.new_zeros(left.shape[0], side_width))
        self.gru = extended

    def learning_rate(self, name, default):
        if self.cfg.layers == "upper":
            return default
        if not name.startswith(("gru.", "out.")) or "parametrizations" in name:
            return .0003
        return .000015

    def output_length(self, frames):
        return length(self.condition, frames)

    def forward(self, raw, day):
        if raw.ndim != 3 or raw.shape[0] != 1 or not 0 <= day < len(self.days_w):
            raise ValueError("Require one unpadded trial and its checkpoint day")
        if self.output_length(raw.shape[1]) < 1:
            raise ValueError("Trial too short for the chosen smoothing and patch")
        smoothed = smooth_valid(raw, self.kernel)
        aligned = F.softsign(smoothed @ self.days_w[day] + self.days_b[day])
        patches = aligned.unfold(1, 14, self.cfg.stride).transpose(-1, -2).flatten(-2)
        inputs = [patches]
        anchor = torch.arange(patches.shape[1], device=raw.device) * self.cfg.stride + 21
        centre = anchor - 4
        if self.cfg.branch in {"raw", "raw_wave", "state"}:
            view = raw
            if self.cfg.branch == "state":
                differences = (raw - torch.cat((raw[:, :1], raw[:, :-1]), 1)).square()
                recent = F.pad(differences, (0, 0, 4, 0)).unfold(1, 5, 1).mean(-1)
                gain = .05 + .9 * (self.gain_bias + recent.log1p() * self.gain_activity).sigmoid()
                view = adaptive_state(raw, gain)
            inputs.append((view[:, centre] - smoothed[:, centre - 4]) @ self.days_w[day])
        if self.cfg.branch in {"wave", "raw_wave"}:
            inputs.append(self.wave(raw, anchor))
        x = torch.cat(inputs, -1) if len(inputs) > 1 else patches
        initial = self.h0.expand(self.gru.num_layers, 1, self.gru.hidden_size).contiguous()
        if self.cfg.gate != "elapsed":
            return self.out(self.gru(x, initial)[0])
        for layer in range(self.gru.num_layers):
            gates = F.linear(x, getattr(self.gru, f"weight_ih_l{layer}"),
                             getattr(self.gru, f"bias_ih_l{layer}"))
            x = elapsed_gru_layer(gates, initial[layer], getattr(self.gru, f"weight_hh_l{layer}"),
                                  getattr(self.gru, f"bias_hh_l{layer}"), self.cfg.stride / 4.)
        return self.out(x)


def main():
    args = parser_for(CONDITIONS).parse_args()
    study(args, encoder=AdaptationEncoder, conditions=CONDITIONS, length=length,
          extra_sources=(Path(__file__), Path(__file__).with_name("v5_clock.py")), seed=20261128)


if __name__ == "__main__":
    main()
