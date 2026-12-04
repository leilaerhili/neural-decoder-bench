"""Compare trained models fairly: same test shots for all, pick the one with fewest errors.

Used to choose settings (training noise level, learning rate) between short
runs. Scored on *test* shots of one cell, never on each run's own validation
set, because runs trained at different noise levels have different
validation sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..decoders.neural import NeuralDecoder
from .runner import evaluate


@dataclass
class Scored:
    checkpoint: str
    failures: int
    shots: int
    train_config: dict

    @property
    def ler(self) -> float:
        return self.failures / self.shots


def score_checkpoints(checkpoints: list[str | Path], noise: str, p: float, shots: int,
                      device: str = "auto") -> list[Scored]:
    """Score every checkpoint on the same `shots` test shots; best (fewest failures) first."""
    out = []
    for ck in checkpoints:
        dec = NeuralDecoder(str(ck), device=device)
        tc = dec.train_config
        r = evaluate(dec, tc["code"], noise, p, tc["basis"], max_shots=shots,
                     max_failures=10**12, batch=min(shots, 10_000))
        out.append(Scored(str(ck), r.failures, r.shots, tc))
    codes = {s.train_config["code"] for s in out}
    if len(codes) > 1:
        raise ValueError(f"checkpoints are for different codes: {codes}")
    return sorted(out, key=lambda s: s.failures)
