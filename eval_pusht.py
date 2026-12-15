"""Closed-loop evaluation of the flow-matching Push-T policy under bursty frame loss.

The camera-derived part of the observation (block keypoints) goes through the loss channel.
The robot's own position (proprioception) is always fresh. The policy re-plans every
EXEC steps; at each re-plan it draws K action chunks with different noise and executes the
first one. Spread = std across the K chunks (normalised units) over the executed steps.

Age-aware checkpoints (trained with --age_input, obs_dim 19) are detected from the weights and get
log(1 + frame age) appended to each observation; the receiver knows the age because it knows
which frames it held.

Run: python eval_pusht.py --episodes 20 --k 8
     python eval_pusht.py --episodes 100 --ckpt checkpoints/pusht_fm_age.pt --tag _age
Writes results/pusht_episodes{tag}.csv and results/pusht_replans{tag}.csv
"""
import argparse, math, os
from collections import deque
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the env)
from fm_policy import FlowPolicy
from losswrap import ge_mask, ages, StaleHold

N_OBS, H, EXEC, MAX_STEPS = 2, 16, 8, 300
CONDITIONS = [(0.0, 1)] + [(d, l) for d in (0.2, 0.4) for l in (2, 10, 30)] + [(0.4, 5)]


def run_episode(env, pol, d, l, seed, k, dev, age_input=False):
    rng = np.random.default_rng(seed)
    mask = ge_mask(MAX_STEPS + 1, d, l, rng)
    mask[0] = False  # the first frame is always delivered (StaleHold needs something to hold)
    age = ages(mask)
    hold = StaleHold(mask)
    obs, _ = env.reset(seed=seed)
    gen = torch.Generator(device=dev).manual_seed(seed)

    def received(o):
        a = age[hold.t]  # age of the frame the policy gets at this step
        env_state, _ = hold(o["environment_state"])
        x = np.concatenate([env_state, o["agent_pos"]])
        return np.append(x, math.log1p(a)) if age_input else x

    hist = deque([received(obs)] * N_OBS, maxlen=N_OBS)
    rows, max_r, success, t = [], 0.0, False, 0
    while t < MAX_STEPS and not success:
        o = torch.tensor(np.array(hist), dtype=torch.float32, device=dev)
        chunks = pol.sample(o, k=k, generator=gen)                      # [k, H, 2]
        spread = pol.norm_act(chunks[:, :EXEC]).std(0).mean().item() if k > 1 else 0.0
        rows.append({"t": t, "age": int(age[t]), "spread": spread})
        for a in chunks[0, :EXEC].cpu().numpy():
            obs, r, term, trunc, info = env.step(a)
            t += 1
            max_r = max(max_r, float(r))
            success = bool(info.get("is_success", term))
            hist.append(received(obs))
            if term or trunc or success or t >= MAX_STEPS:
                break
    return success, max_r, rows, mask[:t].mean() if t else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/pusht_fm.pt")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--only_clean", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the output CSVs, e.g. _age")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(args.ckpt, map_location=dev)
    obs_dim = sd["obs_lo"].shape[0]                                   # 18, or 19 with the age input
    pol = FlowPolicy(obs_dim=obs_dim, n_obs=N_OBS, horizon=H).to(dev)
    pol.load_state_dict(sd); pol.eval()
    env = gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos", max_episode_steps=MAX_STEPS)
    os.makedirs("results", exist_ok=True)
    eps, reps = [], []
    for d, l in (CONDITIONS[:1] if args.only_clean else CONDITIONS):
        for i in range(args.episodes):
            seed = 100_000 + i  # same start states in every condition
            ok, max_r, rows, loss = run_episode(env, pol, d, l, seed, args.k, dev, age_input=obs_dim == 19)
            sp = [r["spread"] for r in rows]
            eps.append({"d": d, "l": l, "seed": seed, "success": ok, "max_reward": max_r, "realised_loss": loss,
                        "spread_max": max(sp), "spread_mean": float(np.mean(sp)),
                        "mean_age": float(np.mean([r["age"] for r in rows]))})
            reps += [{"d": d, "l": l, "seed": seed, **r} for r in rows]
        sub = [e for e in eps if e["d"] == d and e["l"] == l]
        print(f"d={d} l={l:<2}  success {np.mean([e['success'] for e in sub]):.2f}  "
              f"coverage {np.mean([e['max_reward'] for e in sub]):.2f}", flush=True)
        pd.DataFrame(eps).to_csv(f"results/pusht_episodes{args.tag}.csv", index=False)
        pd.DataFrame(reps).to_csv(f"results/pusht_replans{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
