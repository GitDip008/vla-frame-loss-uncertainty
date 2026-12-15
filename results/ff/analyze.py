"""Summary table: success (95% Wilson CI), coverage (95% bootstrap CI), realised loss, burst length
in seconds (Push-T 10 Hz, LIBERO 20 Hz), AUROC of spread for predicting failure,
and the d*l / tail predictions. Works on any episodes CSV with columns
d, l, success, spread_max.  Run: python analyze.py results/pusht_episodes.csv
"""
import sys
import numpy as np
import pandas as pd


def auroc(score, positive):
    """P(score of a random positive > score of a random negative), ties count half."""
    s, y = np.asarray(score, float), np.asarray(positive, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def wilson(k, n, z=1.96):
    p, den = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(path):
    df = pd.read_csv(path)
    df["fail"] = ~df["success"].astype(bool)
    # Early-warning score: mean spread over the first 10 re-plans only. spread_max is biased
    # because failed episodes run longer and so get more chances at a high maximum.
    rp = pd.read_csv(path.replace("_episodes", "_replans"))
    early = rp.groupby(["d", "l", "seed"]).head(10).groupby(["d", "l", "seed"])["spread"].mean()
    df = df.join(early.rename("spread_early"), on=["d", "l", "seed"])
    hz = 20 if "smolvla" in path else 10
    print(f"{'d':>4} {'l':>3} {'burst s':>7} {'real d':>6} {'d*l':>5} {'n':>4} {'success':>8} {'95% CI':>13} "
          f"{'coverage':>9} {'95% CI':>13} {'AUROC early':>11}")
    for (d, l), g in df.groupby(["d", "l"]):
        lo, hi = wilson(g["success"].sum(), len(g)); clo, chi = boot_ci(g["max_reward"])
        print(f"{d:>4} {l:>3} {(l / hz if d else 0):>7.1f} {g['realised_loss'].mean():>6.3f} {d * l:>5.1f} {len(g):>4} "
              f"{g['success'].mean():>8.2f} [{lo:.2f}, {hi:.2f}] "
              f"{g['max_reward'].mean():>9.3f} [{clo:.3f}, {chi:.3f}] {auroc(g['spread_early'], g['fail']):>11.2f}")
    print(f"\nPooled AUROC, failure predicted by spread: early {auroc(df['spread_early'], df['fail']):.2f}, "
          f"mean {auroc(df['spread_mean'], df['fail']):.2f}, max {auroc(df['spread_max'], df['fail']):.2f} (max is length-biased)")
    print(f"Spearman, realised mean age vs coverage (episode level, P3 predicts negative): "
          f"{df['mean_age'].rank().corr(df['max_reward'].rank()):.3f}")
    a = df[(df.d == 0.2) & (df.l == 10)]["success"].mean()
    b = df[(df.d == 0.4) & (df.l == 5)]["success"].mean()
    if not (np.isnan(a) or np.isnan(b)):
        print(f"Same d*l = 2: success d=0.2,l=10 -> {a:.2f}  vs  d=0.4,l=5 -> {b:.2f}  "
              f"(P1 predicts equal, P2 predicts the first is lower)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/pusht_episodes.csv")
