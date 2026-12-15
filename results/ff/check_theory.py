"""Checks the age results in theory.md against simulation.

Prop 1: P(A >= k) = d (1 - 1/l)^(k-1),  E[A] = d l
Prop 3: E[A^2] = d l (2 l - 1)
Prop 4: if the frame is lost at a re-plan, the burst is still on h steps later with
        probability (1 - 1/l)^h, and the expected overrun past h steps is (l - 1)(1 - 1/l)^h.
Corollary: with re-planning every H steps, the mean age of the information behind
each executed action is (H - 1)/2 + d l.
Training sampler: train_pusht.sample_ages draws (A_{t-1}, A_t) with the same joint law as the chain.
Run: python check_theory.py   (exits non-zero if any check is off by more than 5%, 10% for overrun)
"""
import sys
import numpy as np
import torch
from losswrap import ge_mask, ages
from train_pusht import sample_ages

T, H, K = 2_000_000, 8, 5
rng = np.random.default_rng(0); torch.manual_seed(0)
bad = 0
for d, l in [(0.2, 2), (0.2, 10), (0.4, 5), (0.4, 30), (0.56, 2)]:
    m = ge_mask(T, d, l, rng)
    a = ages(m)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])))[::2]
    chunk_age = np.mean(a[::H][:, None] + np.arange(H))
    rem = np.repeat(runs, runs) - a[m]  # further lost steps right after each lost step
    q = 1 - 1 / l
    checks = {
        "loss fraction": (m.mean(), d),
        "burst length": (runs.mean(), l),
        "E[A]": (a.mean(), d * l),
        f"P(A>={K})": ((a >= K).mean(), d * q ** (K - 1)),
        "E[A^2]": ((a.astype(float) ** 2).mean(), d * l * (2 * l - 1)),
        "chunk age": (chunk_age, (H - 1) / 2 + d * l),
    }
    for h in (8, 16):
        checks[f"P(outlast {h})"] = ((rem >= h).mean(), q ** h)
        checks[f"overrun {h}"] = (np.maximum(rem - h, 0).mean(), (l - 1) * q ** h)
    sa = sample_ages(T, "cpu", p_clean=0.0, d=torch.full((T,), d), l=torch.full((T,), float(l))).float().numpy()
    checks["sampler E[A_t]"] = (sa[:, 1].mean(), a.mean())
    checks["sampler E[A_t-1]"] = (sa[:, 0].mean(), a[:-1].mean())
    checks["sampler both 0"] = (((sa[:, 0] == 0) & (sa[:, 1] == 0)).mean(), ((a[:-1] == 0) & (a[1:] == 0)).mean())
    for name, (got, want) in checks.items():
        tol = 0.10 if name.startswith("overrun") else 0.05  # overrun is a rare-event mean, noisier
        ok = abs(got - want) <= tol * max(want, 0.05)
        bad += not ok
        print(f"d={d:<4} l={l:<3} {name:<17} sim={got:8.3f} theory={want:8.3f} {'ok' if ok else 'OFF'}")
sys.exit(1 if bad else 0)
