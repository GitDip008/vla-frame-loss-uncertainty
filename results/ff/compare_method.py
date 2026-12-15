"""Does the age-aware policy fix the problem? Paired comparison against the baseline policy.

Every policy is evaluated on the same start states and the same loss masks (seed 100000+i), so
each (condition, seed) is a pair. Per condition: success and coverage of each policy, exact
McNemar on success, Holm over conditions. Pooled over the lossy conditions: per start state,
mean difference (method - baseline), sign-flip test over start states (keeps the pairing).

Run: python compare_method.py results/pusht_episodes.csv results/pusht_episodes_stale.csv results/pusht_episodes_age.csv
"""
import sys
import numpy as np
import pandas as pd
from paired_stats import mcnemar, signflip, holm


def wide(path, col):
    df = pd.read_csv(path)
    return df.pivot_table(index="seed", columns=["d", "l"], values=col, aggfunc="first").astype(float)


def main(base_path, *method_paths):
    bs, bc = wide(base_path, "success"), wide(base_path, "max_reward")
    for path in method_paths:
        ms, mc = wide(path, "success"), wide(path, "max_reward")
        conds = [c for c in bs.columns if c in ms.columns]
        print(f"== {path} vs {base_path} ({len(bs)} start states) ==")
        print(f"{'condition':<10} {'base succ':>9} {'new succ':>9} {'better/worse':>12} {'McNemar p':>10} {'Holm p':>7}"
              f" {'base cov':>9} {'new cov':>8}")
        res = [mcnemar(ms[c].values.astype(bool), bs[c].values.astype(bool)) for c in conds]
        hp = holm(np.array([r[2] for r in res]))
        for c, (n10, n01, p), h in zip(conds, res, hp):
            name = "clean" if c[0] == 0 else f"{c[0]:g}/{c[1]:g}"
            print(f"{name:<10} {bs[c].mean():>9.2f} {ms[c].mean():>9.2f} {f'{n10}/{n01}':>12} {p:>10.4f} {h:>7.4f}"
                  f" {bc[c].mean():>9.3f} {mc[c].mean():>8.3f}")
        lossy = [c for c in conds if c[0] > 0]
        for label, b, m in (("success", bs, ms), ("coverage", bc, mc)):
            x = (m[lossy] - b[lossy]).mean(axis=1).values  # per start state, averaged over lossy conditions
            print(f"Pooled lossy {label}: {b[lossy].values.mean():.3f} -> {m[lossy].values.mean():.3f}, "
                  f"diff {x.mean():+.3f}, sign-flip p={signflip(x):.4f}")
        clean = [c for c in conds if c[0] == 0]
        worst = max(lossy, key=lambda c: c[0] * c[1])
        if clean:
            print(f"Drop from clean to {worst[0]:g}/{worst[1]:g}: base {bs[clean[0]].mean() - bs[worst].mean():+.2f}, "
                  f"new {ms[clean[0]].mean() - ms[worst].mean():+.2f} (success)")
        print()


if __name__ == "__main__":
    main(*sys.argv[1:])
