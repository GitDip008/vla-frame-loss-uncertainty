"""Stale vs fresh, same step, same noise (tests Proposition 2 and the spread claim directly).

Replays the lossy Push-T evaluation exactly (same seeds, same masks, same noise, so outcomes
match results/pusht_episodes.csv). At every re-plan it also feeds the policy the FRESH
observation history with the SAME K noise draws. The only difference between the two
calls is staleness, so:
  act_err      = mean L2 distance between stale and fresh executed actions (normalised units)
  spread_stale = spread the policy actually reported
  spread_fresh = spread it would have reported with a fresh frame
Run: python counterfactual_pusht.py --episodes 100 --k 8   -> results/pusht_counterfactual.csv
"""
import argparse
from collections import deque
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
import gym_pusht  # noqa: F401
from fm_policy import FlowPolicy
from losswrap import ge_mask, ages, StaleHold
from eval_pusht import N_OBS, H, EXEC, MAX_STEPS, CONDITIONS


def run(env, pol, d, l, seed, k, dev):
    rng = np.random.default_rng(seed)
    mask = ge_mask(MAX_STEPS + 1, d, l, rng); mask[0] = False
    age = ages(mask); hold = StaleHold(mask)
    obs, _ = env.reset(seed=seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    fresh_of = lambda o: np.concatenate([o["environment_state"], o["agent_pos"]])
    def stale_of(o):
        es, _ = hold(o["environment_state"]); return np.concatenate([es, o["agent_pos"]])
    hs, hf = deque([stale_of(obs)] * N_OBS, maxlen=N_OBS), deque([fresh_of(obs)] * N_OBS, maxlen=N_OBS)
    rows, success, t = [], False, 0
    while t < MAX_STEPS and not success:
        noise = torch.randn(k, H * 2, device=dev, generator=gen)  # identical draw to eval_pusht
        cs = pol.sample(torch.tensor(np.array(hs), dtype=torch.float32, device=dev), k=k, noise=noise)
        cf = pol.sample(torch.tensor(np.array(hf), dtype=torch.float32, device=dev), k=k, noise=noise.clone())
        ns, nf = pol.norm_act(cs[:, :EXEC]), pol.norm_act(cf[:, :EXEC])
        rows.append({"t": t, "age": int(age[t]), "act_err": (ns - nf).norm(dim=-1).mean().item(),
                     "spread_stale": ns.std(0).mean().item(), "spread_fresh": nf.std(0).mean().item()})
        for a in cs[0, :EXEC].cpu().numpy():
            obs, r, term, trunc, info = env.step(a); t += 1
            success = bool(info.get("is_success", term))
            hs.append(stale_of(obs)); hf.append(fresh_of(obs))
            if term or trunc or success or t >= MAX_STEPS:
                break
    return success, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pol = FlowPolicy(obs_dim=18, n_obs=N_OBS, horizon=H).to(dev)
    pol.load_state_dict(torch.load("checkpoints/pusht_fm.pt", map_location=dev)); pol.eval()
    env = gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos", max_episode_steps=MAX_STEPS)
    out = []
    for d, l in CONDITIONS[1:]:
        for i in range(a.episodes):
            ok, rows = run(env, pol, d, l, 100_000 + i, a.k, dev)
            out += [{"d": d, "l": l, "seed": 100_000 + i, "success": ok, **r} for r in rows]
        df = pd.DataFrame(out); print(f"d={d} l={l}: rows {len(df)}", flush=True)
        df.to_csv("results/pusht_counterfactual.csv", index=False)


if __name__ == "__main__":
    main()
