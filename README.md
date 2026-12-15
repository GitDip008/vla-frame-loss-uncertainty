# Frozen frames: robot policies under bursty camera loss

When a robot's camera stream drops frames in bursts, the policy keeps acting on the last frame that arrived and has no signal that the frame is stale. This project measures how much that costs flow-matching policies, tests whether the policy's own sampling spread warns of failure, and derives simple bounds on how stale the frame is.

- **Part A:** a flow-matching policy for state-based Push-T, written and trained from scratch here.
- **Part B:** the pretrained vision-language-action model SmolVLA (`lerobot/smolvla_libero`, about 450M parameters) on LIBERO-Object, evaluated (not trained) under the same loss.

It extends my earlier work on time-series classifiers under bursty wireless packet loss from classification to closed-loop control.

## Loss model

Gilbert-Elliott two-state chain (GOOD / LOSS), started from its stationary distribution. Loss rate $d$ and mean burst length $\ell$ set the two transition probabilities. A lost frame is replaced by the last delivered frame. Only camera-derived inputs are dropped (Push-T: block keypoints, LIBERO: both camera images). Robot state is always fresh. The bursts are synthetic. They are not fitted to a measured camera link.

Conditions: clean, $d \in \{20\%, 40\%\}$ x $\ell \in \{2, 10, 30\}$ frames, plus $d = 40\%, \ell = 5$ (same $d\ell$ as $20\%, 10$).

## Theory (short version)

Full statements and proofs: [theory.md](theory.md). Checked against simulation by `check_theory.py`.

1. The frame the policy acts on is on average $d\ell$ frames old, and $P(\text{age} \ge k) = d(1-1/\ell)^{k-1}$.
2. For a Lipschitz policy in a scene that changes at most $v$ per frame, the action error is at most proportional to that age, in mean and in tail.
3. A policy that executes $H$ actions per plan already acts on information $(H-1)/2$ frames old on average, so loss only shows once $d\ell$ is comparable to that.
4. At the same mean age, longer bursts give a larger mean-square age: $E[\text{age}^2] = d\ell(2\ell-1)$, so 38 for 20%/10 against 18 for 40%/5.
5. If the frame is lost at a re-plan, the burst outlasts the next $h$ steps with probability $(1-1/\ell)^h$. At 40%/30 that is 58% even for the full 16-step chunk, so no chunk length absorbs long bursts. The policy has to act well on a frame it knows is old.

## Results: Part A, Push-T (100 episodes per condition)

| Loss rate (realised) | Burst length | $d\ell$ | Success [95% CI] | Coverage [95% CI] |
|---|---|---|---|---|
| clean | - | 0 | 0.48 [0.38, 0.58] | 0.891 [0.834, 0.938] |
| 20% (20.8%) | 2 (0.2 s) | 0.4 | 0.57 [0.47, 0.66] | 0.921 [0.873, 0.963] |
| 20% (20.4%) | 10 (1 s) | 2 | 0.52 [0.42, 0.62] | 0.895 [0.842, 0.945] |
| 20% (20.4%) | 30 (3 s) | 6 | 0.46 [0.37, 0.56] | 0.836 [0.770, 0.894] |
| 40% (40.5%) | 2 (0.2 s) | 0.8 | 0.44 [0.35, 0.54] | 0.866 [0.807, 0.923] |
| 40% (40.4%) | 5 (0.5 s) | 2 | 0.45 [0.36, 0.55] | 0.874 [0.814, 0.929] |
| 40% (40.8%) | 10 (1 s) | 4 | 0.39 [0.30, 0.49] | 0.858 [0.797, 0.911] |
| 40% (38.6%) | 30 (3 s) | 12 | 0.35 [0.26, 0.45] | 0.814 [0.752, 0.869] |

Push-T runs at 10 Hz. Success intervals are Wilson intervals, coverage intervals are bootstrap.

![Success and coverage heatmap](figures/pusht_heatmap.png)

**Findings**

- **Older frames, worse outcomes.** Over the 700 lossy episodes, the realised mean frame age correlates negatively with coverage (Spearman $-0.25$, permutation $p < 0.001$).
- **Burst length matters at a fixed loss rate.** At both loss rates, success and coverage fall as bursts get longer. Every condition uses the same 100 start states, so the analysis is paired: a logistic regression of success on $d$ and $\log_2 \ell$, with intervals from resampling start states, gives an odds ratio of 0.90 per doubling of burst length [95% CI 0.81, 0.98], $p \approx 0.02$, on top of the loss-rate effect. Single paired contrasts against clean are not significant after Holm correction ([results/pusht_paired.txt](results/pusht_paired.txt)).
- **Equal $d\ell$, similar cost.** $20\%/10$ and $40\%/5$ give 0.52 and 0.45 success (overlapping intervals). This is consistent with prediction P1 and gives no support for the heavier-tail prediction P2.
- **Sampling spread is a weak failure signal.** AUROC 0.63 for mean spread over the whole episode. As an early warning (only re-plans seen so far, only episodes still running) it stays at chance: 0.53 to 0.56 over the first 80 steps ([results/pusht_early_warning.txt](results/pusht_early_warning.txt)).
- Mild loss ($20\%/2$) scored above clean. The paired test does not separate them ($p = 0.20$), so this is noise.

**Stale vs fresh on the same step.** `counterfactual_pusht.py` replays all 700 lossy episodes exactly (same seeds, masks and noise, and every outcome matches the main run) and, at each re-plan, also feeds the policy the fresh observation with the same noise draws. The only difference between the two calls is staleness ([results/pusht_counterfactual_summary.txt](results/pusht_counterfactual_summary.txt)).

- **Proposition 2 holds: the action error grows with frame age** (Spearman 0.49 over 6,964 stale re-plans). It grows more slowly than linearly: a $\sqrt{A}$ fit explains more than a linear one ($R^2$ 0.28 vs 0.20), as expected for a scene that does not drift at a constant rate (theory.md, prior work). The linear bound is an upper bound, not the shape.
- **The policy is more confident on stale frames, not less.** On the same step, spread with the stale frame is 7.6% lower than with the fresh one (sign-flip test over 685 episodes, $p < 10^{-4}$), and 29% lower once the frame is 32+ steps old. Spread barely tracks the error that staleness causes (Spearman 0.13).

![Stale vs fresh](figures/pusht_counterfactual.png)

![Frame age vs outcome](figures/pusht_age.png) ![ROC](figures/pusht_roc.png)

## Results: Part B, SmolVLA on LIBERO-Object (20 episodes per condition)

Pretrained `lerobot/smolvla_libero`, LIBERO-Object task ids 0-4, 4 episodes each, run through LeRobot's own `lerobot-eval` (Kaggle T4). The patch changes only the camera images (loss channel) and adds K = 4 extra chunk samples for the spread. The policy acts on the first sample as usual. Success counts match LeRobot's own `eval_info.json` in every condition.

| Loss rate (realised) | Burst length | $d\ell$ | Success [95% Wilson CI] |
|---|---|---|---|
| clean | - | 0 | 0.85 [0.64, 0.95] |
| 40% (39.2%) | 2 (0.1 s) | 0.8 | 0.95 [0.76, 0.99] |
| 40% (37.3%) | 5 (0.25 s) | 2 | 0.90 [0.70, 0.97] |
| 20% (19.3%) | 10 (0.5 s) | 2 | 0.75 [0.53, 0.89] |
| 40% (34.6%) | 30 (1.5 s) | 12 | 0.50 [0.30, 0.70] |

LIBERO runs at 20 Hz, so the same burst length in frames is half as long in seconds as on Push-T. Realised loss is below nominal in the long-burst condition because a 20-episode sample of 30-frame bursts is noisy.

![SmolVLA success](figures/smolvla_heatmap.png)

**Findings**

- **Short bursts are absorbed, long bursts are not.** At 40% loss, success stays at 0.95 and 0.90 with bursts of 2 and 5 frames, and falls to 0.50 with bursts of 30 frames (1.5 s at 20 Hz). SmolVLA executes 10 actions per plan, so short freezes fall inside a chunk, as the chunking corollary predicts. This was the contrast stated in advance, and it is significant on the paired test: all 9 start states that change outcome go from success at $\ell = 2$ to failure at $\ell = 30$ (exact McNemar $p = 0.004$, [results/smolvla_paired.txt](results/smolvla_paired.txt)).
- **Older frames, worse outcomes**, more strongly than on Push-T: Spearman $-0.47$ between realised frame age and success over the 80 lossy episodes (permutation $p < 0.001$).
- **Equal $d\ell$:** 20%/10 gives 0.75 and 40%/5 gives 0.90. The direction matches the heavier-tail prediction P2 (longer bursts hurt more at the same mean age), but the intervals overlap, so it is not established.
- **Spread does not notice stale frames.** Mean spread on frozen steps is no higher than on fresh steps in any condition (40%/30: 0.043 frozen vs 0.047 fresh). The model is as confident on a stale frame as on a fresh one.
- **Spread detects failing episodes, but late, and a free age counter warns earlier.** Mean spread over the whole episode separates failures (AUROC 0.86), but that is detection after the fact, since failed episodes run longer. As an early warning (only re-plans seen so far, only episodes still running) spread is near chance for the first 50 steps (0.50 to 0.55), and within a single loss condition it never beats chance. The mean frame age so far, which the receiver gets for free because it knows which frames it held, reaches AUROC 0.74 [0.58, 0.87] after 30 steps ([results/smolvla_early_warning.txt](results/smolvla_early_warning.txt)). Combining the two in a small cross-validated model does not beat age alone at this sample size.

![Frame age vs outcome](figures/smolvla_age.png) ![ROC](figures/smolvla_roc.png)

## Part A method: an age-aware policy

Proposition 4 says long bursts outlast any chunk, so the policy has to act on frames it knows are old. The receiver knows each frame's age for free. Two variants of the same flow-matching policy, same data and training budget as the baseline:

- **stale:** trained on stale observations. Each training sample draws a random Gilbert-Elliott channel ($d \sim U(0.1, 0.6)$, $\ell$ log-uniform in $[1.5, 50]$, clean with probability 0.25) and the block keypoints are replaced by the last delivered frame. The two history slots get the exact joint law of consecutive ages (checked in `check_theory.py`). Agent position stays fresh, as at test time.
- **stale + age:** the same, plus $\log(1 + \text{age})$ of each history slot as an input.

The test channels are the same 7 lossy conditions and start states as the baseline, so every comparison is paired (`compare_method.py`: McNemar per condition with Holm correction, and a sign-flip test over start states pooled across lossy conditions). The comparison of the two variants separates the effect of training on stale data from the effect of knowing the age.

**Results** (100 paired start states per condition, one training run per variant, trained and evaluated on Kaggle T4, [results/pusht_method.txt](results/pusht_method.txt)):

| Condition | Success: base / stale / stale + age | Coverage: base / stale / stale + age |
|---|---|---|
| clean | 0.48 / 0.45 / 0.52 | 0.891 / 0.868 / 0.955 |
| 20%/2 | 0.57 / 0.49 / 0.56 | 0.921 / 0.894 / 0.957 |
| 20%/10 | 0.52 / 0.41 / 0.50 | 0.895 / 0.866 / 0.944 |
| 20%/30 | 0.46 / 0.41 / 0.39 | 0.836 / 0.850 / 0.922 |
| 40%/2 | 0.44 / 0.43 / 0.46 | 0.866 / 0.892 / 0.956 |
| 40%/5 | 0.45 / 0.43 / 0.47 | 0.874 / 0.823 / 0.939 |
| 40%/10 | 0.39 / 0.39 / 0.35 | 0.858 / 0.861 / 0.922 |
| 40%/30 | 0.35 / 0.30 / 0.33 | 0.814 / 0.791 / 0.904 |

- **The method does not remove the cost of loss.** No per-condition success difference is significant (all Holm $p = 1$). The cost of loss, lossy minus clean on the same start states, is unchanged for both variants (coverage: $-0.024$ base, $-0.015$ stale, $-0.020$ stale + age, $p \ge 0.6$). Longer bursts still hurt at a fixed loss rate: odds ratio 0.85 per doubling of burst length for stale + age, 0.89 for stale, against 0.90 for the baseline.
- **Stale + age gets higher coverage everywhere, including on clean frames** (0.955 against 0.891, $p = 0.04$, and $+0.069$ pooled over lossy conditions, $p = 0.005$). Because the gain is the same with and without loss, it is a general effect of this training run (regularisation, or a better training seed), not robustness to loss.
- **Training on stale frames fixes the uncertainty blindness.** Within the same episode, the baseline's spread is 9.9% lower on frames 8 or more steps old than on fresh ones ($p < 10^{-4}$): it is more confident on stale input. After training on stale frames the spread is 7.8% higher on old frames ($p = 0.001$), and with the age input it is 62% higher ($p < 10^{-4}$, Spearman with age $+0.21$ against $-0.05$). Spread also separates failed from successful episodes better: AUROC of mean spread 0.81 (stale) and 0.72 (stale + age) against 0.63. As an early warning only the stale variant improves (0.65 against 0.54).
- **Why success does not improve.** During a long burst the block position is simply unknown. The policy sees the robot's own position but not where the block went, and a two-frame history cannot track it. Knowing that the frame is old tells the policy to be uncertain, but not where the block is. Recovering performance needs state estimation through the burst (a predictive model of the scene), which Proposition 4 says is unavoidable for long bursts.

## What the two parts show together

Both policies lose performance as the frame they act on gets older, and at a fixed loss rate longer bursts do more damage, so loss rate is the wrong summary of a link. The policy's own uncertainty does not help: on Push-T, the same step with a stale frame gives lower spread than with the fresh one, while the action error grows with age. A plain count of how old the frame is, which the receiver gets for free, warns of failure earlier than spread on SmolVLA. Training on stale frames, with or without the age as an input, turns this around on Push-T: the spread then rises on old frames instead of falling. It does not recover the lost performance, because acting well during a long burst needs an estimate of the scene the camera no longer shows. That is the open problem: policies that predict the hidden state through a burst, with uncertainty that grows with frame age.

## Limitations

- Simulation only, synthetic bursts, one benchmark per part.
- SmolVLA: 20 episodes per condition on 5 tasks and 5 of the 8 conditions (Kaggle GPU time). Intervals are wide. Only the long-burst drop is clearly outside them.
- The stale-vs-fresh comparison was run on Push-T only. On SmolVLA, frozen and fresh steps are compared descriptively (different steps), not on the same step.
- Early-warning AUROCs on SmolVLA rest on 18 failures, so intervals are wide.
- The age-aware variants were each trained once (one seed). Differences between training runs of this size can be several points, so only effects that are consistent across conditions (the loss gap, the spread change) are interpreted.
- Push-T clean success is 48% for the small policy trained here. Absolute numbers are not comparable to published Push-T results. Only the differences between conditions are of interest.
- Sampling spread uses K = 8 (Push-T, normalised action units) and K = 4 (SmolVLA, the model's chunk units). Do not compare spread magnitudes across the two parts. It is one cheap uncertainty estimate among many.
- Only one LIBERO suite (Object, 5 tasks). Results may not carry over to longer-horizon suites such as LIBERO-10.
- The theory restates standard results (cited in theory.md) and is loose. It gives scaling, not values.

## Reproduce

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python check_theory.py
.venv\Scripts\python train_pusht.py --steps 100000      # about 15 min on a GTX 1060
.venv\Scripts\python eval_pusht.py --episodes 100       # about 20 min
.venv\Scripts\python analyze.py
.venv\Scripts\python plots.py pusht
.venv\Scripts\python paired_stats.py results/pusht_episodes.csv
.venv\Scripts\python early_warning.py pusht
.venv\Scripts\python counterfactual_pusht.py --episodes 100   # about 30 min
.venv\Scripts\python analyze_counterfactual.py
# age-aware method (about 35 min training + 40 min eval on a GTX 1060)
.venv\Scripts\python train_pusht.py --steps 100000 --stale --out checkpoints/pusht_fm_stale.pt
.venv\Scripts\python train_pusht.py --steps 100000 --stale --age_input --out checkpoints/pusht_fm_age.pt
.venv\Scripts\python eval_pusht.py --episodes 100 --ckpt checkpoints/pusht_fm_stale.pt --tag _stale
.venv\Scripts\python eval_pusht.py --episodes 100 --ckpt checkpoints/pusht_fm_age.pt --tag _age
.venv\Scripts\python compare_method.py results/pusht_episodes.csv results/pusht_episodes_stale.csv results/pusht_episodes_age.csv
```

Part B: import `kaggle/smolvla_frame_loss.ipynb` into Kaggle (GPU T4, Internet on) and run all cells.

Versions used: Part A Python 3.11.9, PyTorch 2.14.1+cu126, gymnasium 1.4.0, gym-pusht 0.1.8, numpy 2.4.6 (GTX 1060). Part B Kaggle Python 3.12, LeRobot 0.7.0 (`lerobot[smolvla,libero]==0.7.0`), Kaggle's preinstalled PyTorch.

## Files

| File | Purpose |
|---|---|
| `losswrap.py` | Gilbert-Elliott mask, frame age, stale-frame hold |
| `check_theory.py` | Checks Propositions 1, 3, 4, the chunking corollary and the training-time age sampler by simulation ([results/check_theory.txt](results/check_theory.txt)) |
| `theory.md` | Propositions, proofs, predictions, limits |
| `fm_policy.py`, `train_pusht.py` | Flow-matching policy and training on `lerobot/pusht_keypoints` (`--stale`, `--age_input` for the age-aware method) |
| `compare_method.py` | Paired comparison of the age-aware policies against the baseline |
| `eval_pusht.py`, `analyze.py`, `plots.py` | Closed-loop evaluation, statistics, figures |
| `paired_stats.py` | Paired McNemar / sign-flip tests, logistic regression with start-state bootstrap |
| `early_warning.py` | Failure prediction from what is known at re-plan j: spread vs frame-age counter |
| `counterfactual_pusht.py`, `analyze_counterfactual.py` | Same step, stale vs fresh frame, same noise: action error and spread |
| `kaggle/patch_eval.py`, `kaggle/smolvla_frame_loss.ipynb` | SmolVLA run: wraps `lerobot-eval` with the loss channel and K-sample spread |
| `results/`, `figures/` | Raw CSVs, summaries, figures |
