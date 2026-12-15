"""Figures for one results set. Run: python plots.py pusht   (or smolvla)
Writes figures/{name}_heatmap.png, {name}_age.png, {name}_roc.png
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import auroc

name = sys.argv[1] if len(sys.argv) > 1 else "pusht"
df = pd.read_csv(f"results/{name}_episodes.csv")
rp = pd.read_csv(f"results/{name}_replans.csv")
df["fail"] = ~df["success"].astype(bool)
early = rp.groupby(["d", "l", "seed"]).head(10).groupby(["d", "l", "seed"])["spread"].mean()
df = df.join(early.rename("spread_early"), on=["d", "l", "seed"])
os.makedirs("figures", exist_ok=True)
clean = df[df.d == 0]
lossy = df[df.d > 0]

# 1. Heatmap: success and coverage over loss rate x burst length
ds, ls = sorted(lossy.d.unique()), sorted(lossy.l.unique())
binary = bool((df["max_reward"] == df["success"].astype(float)).all())  # LIBERO: coverage is just success
panels = [("success", "Success rate")] + ([] if binary else [("max_reward", "Coverage")])
fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.2), squeeze=False)
for ax, (col, label) in zip(axes[0], panels):
    M = np.full((len(ds), len(ls)), np.nan)
    for i, d in enumerate(ds):
        for j, l in enumerate(ls):
            g = lossy[(lossy.d == d) & (lossy.l == l)]
            if len(g):
                M[i, j] = g[col].mean()
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    for i in range(len(ds)):
        for j in range(len(ls)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "not run", ha="center", va="center", color="grey", fontsize=8)
            else:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] < np.nanmean(M) else "black")
    ax.set_xticks(range(len(ls)), [f"{l:g}" for l in ls]); ax.set_yticks(range(len(ds)), [f"{d:.0%}" for d in ds])
    ax.set_xlabel("Mean burst length (frames)"); ax.set_ylabel("Loss rate")
    ax.set_title(f"{label} (clean: {clean[col].mean():.2f})")
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout(); fig.savefig(f"figures/{name}_heatmap.png", dpi=150); plt.close(fig)

# 2. Realised frame age vs outcome, binned
bins = [-0.01, 0.5, 1, 2, 4, 8, 1e9]
lab = ["0-0.5", "0.5-1", "1-2", "2-4", "4-8", "8+"]
lossy = lossy.assign(age_bin=pd.cut(lossy.mean_age, bins, labels=lab))
g = lossy.groupby("age_bin", observed=True)
fig, ax = plt.subplots(figsize=(5, 3.2))
x = np.arange(len(g))
if not binary:
    ax.plot(x, g["max_reward"].mean(), "o-", label="Coverage")
ax.plot(x, g["success"].mean(), "s-", label="Success")
for xi, n in zip(x, g.size()):
    ax.annotate(f"n={n}", (xi, 0.02), ha="center", fontsize=7)
ax.set_xticks(x, list(g.groups.keys())); ax.set_ylim(0, 1.05)
ax.set_xlabel("Mean age of the frame acted on (frames)"); ax.legend(loc="upper right", fontsize=8)
r = lossy.mean_age.rank().corr(lossy.max_reward.rank())
ax.set_title(f"Older frames, worse outcome (Spearman {r:.2f})")
fig.tight_layout(); fig.savefig(f"figures/{name}_age.png", dpi=150); plt.close(fig)

# 3. ROC of sampling spread as a failure predictor (all conditions pooled)
fig, ax = plt.subplots(figsize=(3.6, 3.4))
for col, lbl in [("spread_early", "Early spread (first 10 re-plans)"), ("spread_mean", "Mean spread")]:
    s, y = df[col].values, df["fail"].values
    th = np.unique(s)[::-1]
    tpr = [np.mean(s[y] >= t) for t in th]; fpr = [np.mean(s[~y] >= t) for t in th]
    ax.plot([0] + fpr, [0] + tpr, label=f"{lbl}, AUROC {auroc(s, y):.2f}")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("Does spread predict failure?"); ax.legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(f"figures/{name}_roc.png", dpi=150); plt.close(fig)
print("wrote figures/" + name + "_{heatmap,age,roc}.png")
