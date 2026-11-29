"""Adapt the pretrained GRU gate retention to the declared recurrent interval."""
from pathlib import Path

import torch
from torch.nn import functional as F

from btt25 import v5_matrix as matrix
from btt25.v4_rate_study import parser_for, study


SOURCES = {"retention40": "b20_p14_s2", "retention60": "b20_p14_s3"}


def retention_logit(bias, interval_ms):
    if interval_ms <= 0:
        raise ValueError("The update interval must be positive")
    if interval_ms == 80:
        return bias
    log_retention = F.logsigmoid(bias) * (interval_ms / 80.)
    return log_retention - (-log_retention.expm1()).log()


class ClockEncoder(matrix.MatrixEncoder):
    def __init__(self, original, condition, kernel):
        super().__init__(original, SOURCES[condition], kernel)
        self.condition = condition
        interval = self.spec.grid_ms * self.spec.stride
        self.contract.update(condition=condition, recurrent_ms=interval, retention_reference_ms=80,
                             retention_method="update gate bias initialized to equal physical retention")
        hidden = self.gru.hidden_size
        with torch.no_grad():
            for layer in range(self.gru.num_layers):
                a = getattr(self.gru, f"bias_ih_l{layer}")[hidden:2*hidden]
                b = getattr(self.gru, f"bias_hh_l{layer}")[hidden:2*hidden]
                a.copy_(retention_logit(a+b, interval) - b)

    def output_length(self, frames):
        return matrix.geometry(SOURCES[self.condition], frames)


def main():
    args = parser_for(SOURCES).parse_args()
    study(args, encoder=ClockEncoder, conditions=matrix.SPECS, length=matrix.geometry,
          extra_sources=(Path(__file__), Path(matrix.__file__)), seed=20261128)


if __name__ == "__main__":
    main()
