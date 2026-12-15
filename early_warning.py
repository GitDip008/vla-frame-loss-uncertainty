"""Early warning: can failure be predicted at re-plan j, before it happens?

At re-plan j, use only what is known by then (re-plans 0..j) for episodes still running.
Scores: spread (mean so far), age (mean frame age so far: a free counter, the receiver
knows which frames it held), and both together (logistic model, 5-fold CV over start states).
Label: the episode eventually fails. Lossy conditions only.
Run: python early_warning.py pusht   -> results/{name}_early_warning.txt
"""
import sys
import numpy as np
import pandas as pd

name = sys.argv[1]
step = {"pusht": 8, "smolvla": 10}[name]
rp = pd.read_csv(f"results/{name}_replans.csv")
ep = pd.read_csv(f"results/{name}_episodes.csv")
rp, ep = rp[rp.d > 0], ep[ep.d > 0]
fail = {(r.d, r.l, r.seed): not bool(r.success) for r in ep.itertuples()}
rp["j"] = rp.groupby(["d", "l", "seed"]).cumcount()


def auroc(score, y):  # Mann-Whitney, ties averaged
    r = pd.Series(score).rank().values
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def logit_cv(X, y, groups, folds=5, iters=50):
    out, g = np.empty(len(y)), np.unique(groups)
    fold_of = dict(zip(g, np.random.default_rng(0).permutation(len(g)) % folds))
    f = np.array([fold_of[x] for x in groups])
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    X = np.column_stack([np.ones(len(X)), X])
    for k in range(folds):
        tr, te = f != k, f == k
        w = np.zeros(X.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-X[tr] @ w))
            w += np.linalg.solve(X[tr].T @ (X[tr] * (p * (1 - p) + 1e-9)[:, None]) + 1e-3 * np.eye(len(w)),
                                 X[tr].T @ (y[tr] - p))
        out[te] = X[te] @ w
    return out


def boot_ci(score, y, reps=2000, rng=np.random.default_rng(1)):
    v = [auroc(score[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(reps))]
    return np.nanpercentile(v, [2.5, 97.5])


lines = [f"== Early warning, {name}: AUROC for 'this episode will fail', lossy conditions ==",
         "j = re-plans seen, t = steps elapsed. Only episodes still running at j are scored.",
         f"{'j':>3} {'t':>4} {'n':>4} {'fail':>4} | {'spread':>18} | {'age counter':>18} | {'spread + age':>18} | spread within cond"]
for j in [0, 1, 3, 5, 10, 15, 20]:
    sub = rp[rp.j <= j]
    alive = rp[rp.j == j][["d", "l", "seed"]]
    g = sub.merge(alive, on=["d", "l", "seed"]).groupby(["d", "l", "seed"]).agg(spread=("spread", "mean"), age=("age", "mean")).reset_index()
    if len(g) < 10:
        continue
    y = np.array([fail[(r.d, r.l, r.seed)] for r in g.itertuples()])
    s, a = g.spread.values, g.age.values
    c = logit_cv(np.column_stack([s, a]), y.astype(float), g.seed.values)
    within = np.nanmean([auroc(h.spread.values, np.array([fail[(r.d, r.l, r.seed)] for r in h.itertuples()]))
                         for _, h in g.groupby(["d", "l"])])
    cell = lambda x: f"{auroc(x, y):.2f} [{boot_ci(x, y)[0]:.2f},{boot_ci(x, y)[1]:.2f}]"
    lines.append(f"{j:>3} {j * step:>4} {len(y):>4} {y.sum():>4} | {cell(s):>18} | {cell(a):>18} | {cell(c):>18} | {within:.2f}")
txt = "\n".join(lines); print(txt)
open(f"results/{name}_early_warning.txt", "w").write(txt + "\n")
