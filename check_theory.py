"""Checks Proposition 1 and the chunking corollary against simulation.

Prop 1: P(A >= k) = d (1 - 1/l)^(k-1),  E[A] = d l
Corollary: with re-planning every H steps, the mean age of the information behind
each executed action is (H - 1)/2 + d l.
Run: python check_theory.py   (exits non-zero if any check is off by more than 5%)
"""
import sys
import numpy as np
from losswrap import ge_mask, ages

T, H, K = 300_000, 8, 5
rng = np.random.default_rng(0)
bad = 0
for d, l in [(0.2, 2), (0.2, 10), (0.4, 5), (0.4, 30), (0.56, 2)]:
    m = ge_mask(T, d, l, rng)
    a = ages(m)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])))[::2]
    chunk_age = np.mean(a[::H][:, None] + np.arange(H))
    checks = {
        "loss fraction": (m.mean(), d),
        "burst length": (runs.mean(), l),
        "E[A]": (a.mean(), d * l),
        f"P(A>={K})": ((a >= K).mean(), d * (1 - 1 / l) ** (K - 1)),
        "chunk age": (chunk_age, (H - 1) / 2 + d * l),
    }
    for name, (got, want) in checks.items():
        ok = abs(got - want) <= 0.05 * max(want, 0.05)
        bad += not ok
        print(f"d={d:<4} l={l:<3} {name:<13} sim={got:7.3f} theory={want:7.3f} {'ok' if ok else 'OFF'}")
sys.exit(1 if bad else 0)
