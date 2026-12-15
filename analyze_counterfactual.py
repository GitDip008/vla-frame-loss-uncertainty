"""Analyse results/pusht_counterfactual.csv (stale vs fresh frame, same step, same noise).
Prints action error vs frame age (tests Proposition 2: linear growth) and spread stale vs fresh
(does the policy's uncertainty notice staleness?). Writes figures/pusht_counterfactual.png.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("results/pusht_counterfactual.csv")
rng = np.random.default_rng(0)
bins = [0, 1, 2, 4, 8, 16, 32, 1000]
labels = ["0", "1", "2-3", "4-7", "8-15", "16-31", "32+"]
df["bin"] = pd.cut(df.age, bins=bins, right=False, labels=labels)
g = df.groupby("bin", observed=True)
tab = pd.DataFrame({"n": g.size(), "err_mean": g.act_err.mean(), "err_p90": g.act_err.quantile(0.9),
                    "spread_fresh": g.spread_fresh.mean(), "spread_stale": g.spread_stale.mean()})
print("== Action error from staleness, by frame age (normalised action units) ==")
print(tab.round(4).to_string())

st = df[df.age > 0]
a, e = st.age.values.astype(float), st.act_err.values
lin = (a @ e) / (a @ a); sq = (np.sqrt(a) @ e) / a.sum()
r2 = lambda pred: 1 - ((e - pred) ** 2).sum() / ((e - e.mean()) ** 2).sum()
print(f"\nThrough-origin fits on stale steps (n={len(st)}): err = {lin:.4f}*age  R2={r2(lin * a):.3f}   "
      f"err = {sq:.4f}*sqrt(age)  R2={r2(sq * np.sqrt(a)):.3f}")
rk = lambda x: pd.Series(x).rank().values
print(f"Spearman(age, err) on stale steps: {np.corrcoef(rk(a), rk(e))[0, 1]:.3f}")

per_ep = st.assign(diff=st.spread_stale - st.spread_fresh).groupby(["d", "l", "seed"])["diff"].mean().values
obs = per_ep.mean()
flips = np.abs((rng.choice([-1, 1], size=(20000, len(per_ep))) * per_ep).mean(1))
p = ((flips >= abs(obs)).sum() + 1) / 20001
print(f"\nSpread, same step, stale minus fresh: {obs:+.5f} (mean of {len(per_ep)} episode means, "
      f"relative {obs / st.spread_fresh.mean():+.1%}), sign-flip p={p:.4f}")
print(f"Spearman(spread_stale, act_err) on stale steps: {np.corrcoef(rk(st.spread_stale.values), rk(e))[0, 1]:.3f}  "
      f"(does spread track the error staleness causes?)")

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
x = np.arange(len(tab))
ax[0].plot(x, tab.err_mean, "o-", label="mean"); ax[0].plot(x, tab.err_p90, "s--", label="90th percentile")
ax[0].set_xticks(x, tab.index); ax[0].set_xlabel("Frame age (steps, log-spaced bins)"); ax[0].set_ylabel("Action error vs fresh frame")
ax[0].set_title("Error grows with frame age"); ax[0].legend()
ax[1].plot(x, tab.spread_fresh, "o-", label="fresh frame"); ax[1].plot(x, tab.spread_stale, "s--", label="stale frame")
ax[1].set_xticks(x, tab.index); ax[1].set_xlabel("Frame age (steps)"); ax[1].set_ylabel("Sampling spread")
ax[1].set_title("Spread drops on stale frames"); ax[1].legend(); ax[1].set_ylim(0, None)
fig.tight_layout(); fig.savefig("figures/pusht_counterfactual.png", dpi=150)
print("wrote figures/pusht_counterfactual.png")
