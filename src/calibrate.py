"""Fit and freeze the penalty calibration on TRAINING instances only.

Reads results/raw/main.csv, keeps instances 0..N_TRAIN-1 of every
(family, size), and writes results/raw/calibration.json:
  kappa          -- one global stabilizer (row-normalized units)
  mu[form|type]  -- one multiplier per (encoding, constraint type)
  joint[type]    -- per-type joint (mu, kappa) optimum (reported, not used)
Every downstream experiment reads this file; held-out instances, other
solvers, QAOA, annealing and hardware never influence it.
"""
from __future__ import annotations

import json

import analysis as A
import config as C


def main():
    df = A.load("main")
    train, _ = A.train_test(df)
    cal = A.fit_calibration(train)
    cal["protocol"] = (f"fit on instances 0..{C.N_TRAIN - 1} of every family "
                       f"and size; SA, {C.NUM_READS} reads")
    with open(C.CALIBRATION, "w") as f:
        json.dump(cal, f, indent=2)
    print(json.dumps(cal, indent=2))


if __name__ == "__main__":
    main()
