"""Paired analysis: every condition reuses the same start states (Push-T seed, LIBERO episode index),
so outcomes are compared pair by pair instead of as independent samples.
  - exact McNemar (success) and sign-flip permutation (coverage) for each contrast
  - Holm correction over the 'vs clean' family
  - logistic regression success ~ d + log2(l) [+ clean outcome of the same start state],
    CIs from a bootstrap that resamples start states (keeps the pairing)
Run: python paired_stats.py results/pusht_episodes.csv
"""
import sys
from math import comb
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)


def mcnemar(a, b):  # a, b: bool arrays, paired
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n, k = n10 + n01, min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n10, n01, p


def signflip(x, reps=20000):  # paired differences
    obs = abs(x.mean())
    s = rng.choice([-1, 1], size=(reps, len(x)))
    return float(((np.abs((s * x).mean(1)) >= obs - 1e-12).sum() + 1) / (reps + 1))


def logit_fit(X, y, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        W = p * (1 - p) + 1e-9
        w = w + np.linalg.solve(X.T @ (X * W[:, None]) + 1e-6 * np.eye(len(w)), X.T @ (y - p))
    return w


def holm(ps):
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out


def main():
    df = pd.read_csv(sys.argv[1])
    df["success"] = df.success.astype(bool)
    cov = not (df.max_reward == df.success.astype(float)).all()
    wide_s = df.pivot_table(index="seed", columns=["d", "l"], values="success", aggfunc="first").astype(bool)
    wide_c = df.pivot_table(index="seed", columns=["d", "l"], values="max_reward", aggfunc="first")
    clean = (0.0, 1.0) if (0.0, 1.0) in wide_s.columns else (0.0, 1)


    def contrast(a, b, label):
        n10, n01, p = mcnemar(wide_s[a].values, wide_s[b].values)
        line = (f"{label:<28} success {wide_s[a].mean():.2f} vs {wide_s[b].mean():.2f}  "
                f"discordant {n10}/{n01}  McNemar p={p:.4f}")
        pc = None
        if cov:
            x = (wide_c[a] - wide_c[b]).values
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]
            pc = signflip(x)
            line += f"  | coverage diff {x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] p={pc:.4f}"
        return line, p, pc


    print(f"== Paired contrasts ({sys.argv[1]}, {len(wide_s)} start states) ==")
    lossy = [c for c in wide_s.columns if c != clean]
    res = [contrast(clean, c, f"clean vs {c[0]}/{c[1]:g}") for c in lossy]
    ps = holm(np.array([r[1] for r in res]))
    pcs = holm(np.array([r[2] for r in res])) if cov else None
    for i, (line, _, _) in enumerate(res):
        print(line + f"  [Holm success p={ps[i]:.4f}" + (f", coverage p={pcs[i]:.4f}]" if cov else "]"))
    print("-- primary contrast (stated in advance): long vs short bursts at 40% loss --")
    print(contrast((0.4, 2.0 if (0.4, 2.0) in wide_s.columns else 2), (0.4, 30.0 if (0.4, 30.0) in wide_s.columns else 30), "40%/2 vs 40%/30")[0])
    pair = [c for c in wide_s.columns if (c[0], c[1]) in ((0.2, 10), (0.4, 5))]
    if len(pair) == 2:
        print("-- equal d*l = 2 (prediction P2) --")
        print(contrast(pair[1], pair[0], "40%/5 vs 20%/10")[0])

    print("\n== Logistic regression on lossy episodes, CIs resample start states ==")
    L = df[df.d > 0].copy()
    L["clean_ok"] = L.seed.map(wide_s[clean]).astype(float)
    seeds = L.seed.unique()
    by_seed = {s: g for s, g in L.groupby("seed")}
    for name, cols in [("success ~ d + log2(l)", ["d", "log2l"]),
                       ("success ~ d + log2(l) + clean_ok", ["d", "log2l", "clean_ok"])]:
        def design(g):
            return np.column_stack([np.ones(len(g)), g.d, np.log2(g.l)] + ([g.clean_ok] if "clean_ok" in cols else []))
        w = logit_fit(design(L), L.success.astype(float).values)
        boots = []
        for _ in range(2000):
            g = pd.concat([by_seed[s] for s in rng.choice(seeds, len(seeds))])
            boots.append(logit_fit(design(g), g.success.astype(float).values))
        boots = np.array(boots)
        print(name)
        for j, c in enumerate(["intercept"] + cols):
            lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
            pb = 2 * min((boots[:, j] <= 0).mean(), (boots[:, j] >= 0).mean())
            print(f"   {c:<9} {w[j]:+.3f}  [{lo:+.3f}, {hi:+.3f}]  bootstrap p~{max(pb, 1/2000):.4f}  odds x{np.exp(w[j]):.2f}")


if __name__ == "__main__":
    main()
