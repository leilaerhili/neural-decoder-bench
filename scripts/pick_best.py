"""Score trained models on identical test shots and report the best one.

    python scripts/pick_best.py runs/tune_d5_p0.005 runs/tune_d5_p0.005_lr3e-4 \
        --noise uniform --p 0.003 --shots 200000

Each argument is a run folder (its final.pt is used) or a .pt file.
With --print FIELD, prints only that training setting of the winner
(e.g. --print lr), for use in shell scripts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ndbench.eval.select import score_checkpoints


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--noise", default="uniform")
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, default=200_000)
    ap.add_argument("--print", dest="field", default=None, help="print only this setting of the winner")
    a = ap.parse_args()

    cks = [Path(r) / "final.pt" if Path(r).is_dir() else Path(r) for r in a.runs]
    missing = [str(c) for c in cks if not c.exists()]
    if missing:
        sys.exit(f"missing checkpoints: {missing}")
    ranked = score_checkpoints(cks, a.noise, a.p, a.shots)
    # With --print, the table goes to stderr so stdout holds only the value.
    table = sys.stderr if a.field else sys.stdout
    print(f"{a.noise} p={a.p}, {a.shots:,} identical test shots (best first):", file=table)
    for s in ranked:
        tc = s.train_config
        print(f"  {s.failures:7d} wrong  LER {s.ler:.3e}   p_train={tc['p_train']} lr={tc['lr']} "
              f"H={tc['model']['hidden']} L={tc['model']['layers']}   {s.checkpoint}", file=table)
    if a.field:
        print(ranked[0].train_config[a.field])


if __name__ == "__main__":
    main()
