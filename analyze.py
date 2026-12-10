"""Summary table: success (95% bootstrap CI), AUROC of spread for predicting failure,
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


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(path):
    df = pd.read_csv(path)
    df["fail"] = ~df["success"].astype(bool)
    print(f"{'d':>4} {'l':>3} {'d*l':>5} {'n':>3} {'success':>8} {'95% CI':>13} {'AUROC':>6}")
    for (d, l), g in df.groupby(["d", "l"]):
        lo, hi = boot_ci(g["success"])
        print(f"{d:>4} {l:>3} {d * l:>5.1f} {len(g):>3} {g['success'].mean():>8.2f} "
              f"[{lo:.2f}, {hi:.2f}] {auroc(g['spread_max'], g['fail']):>6.2f}")
    print(f"\nPooled AUROC (spread_max predicts failure, all conditions): {auroc(df['spread_max'], df['fail']):.2f}")
    a = df[(df.d == 0.2) & (df.l == 10)]["success"].mean()
    b = df[(df.d == 0.4) & (df.l == 5)]["success"].mean()
    if not (np.isnan(a) or np.isnan(b)):
        print(f"Same d*l = 2: success d=0.2,l=10 -> {a:.2f}  vs  d=0.4,l=5 -> {b:.2f}  "
              f"(P1 predicts equal, P2 predicts the first is lower)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/pusht_episodes.csv")
