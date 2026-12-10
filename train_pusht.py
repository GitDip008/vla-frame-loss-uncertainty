"""Train the flow-matching policy on lerobot/pusht_keypoints (state-based Push-T demos).

Observation = [block keypoints (16), agent position (2)], last 2 steps.
Target = next 16 actions. Chunks that run past the episode end repeat the last action.
Run: python train_pusht.py --steps 60000
"""
import argparse, glob, time
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from fm_policy import FlowPolicy

N_OBS, H = 2, 16


def load_windows():
    root = snapshot_download("lerobot/pusht_keypoints", repo_type="dataset", allow_patterns=["data/*", "meta/*"])
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True))])
    df = df.sort_values(["episode_index", "frame_index"])
    obs_all, act_all = [], []
    for _, ep in df.groupby("episode_index"):
        o = np.concatenate([np.stack(ep["observation.environment_state"]), np.stack(ep["observation.state"])], 1)
        a = np.stack(ep["action"])
        T = len(ep)
        for t in range(T):
            oi = [max(t - j, 0) for j in range(N_OBS - 1, -1, -1)]  # oldest first, pad with first frame
            ai = [min(t + j, T - 1) for j in range(H)]
            obs_all.append(o[oi]); act_all.append(a[ai])
    return (torch.tensor(np.array(obs_all), dtype=torch.float32),
            torch.tensor(np.array(act_all), dtype=torch.float32), df["episode_index"].nunique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", default="checkpoints/pusht_fm.pt")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    obs, act, n_ep = load_windows()
    print(f"{n_ep} episodes, {len(obs)} windows, obs {tuple(obs.shape[1:])}, act {tuple(act.shape[1:])}, device {dev}")
    pol = FlowPolicy(obs_dim=obs.shape[-1], n_obs=N_OBS, horizon=H).to(dev)
    pol.set_stats(obs.reshape(-1, obs.shape[-1]).to(dev), act.reshape(-1, act.shape[-1]).to(dev))
    obs, act = obs.to(dev), act.to(dev)
    opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    t0, run = time.time(), 0.0
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(obs), (args.batch,), device=dev)
        loss = pol.loss(obs[idx], act[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run = 0.99 * run + 0.01 * loss.item() if step > 1 else loss.item()
        if step % 2000 == 0 or step == args.steps:
            print(f"step {step:6d}  loss {run:.4f}  {time.time() - t0:6.0f}s", flush=True)
            import os; os.makedirs("checkpoints", exist_ok=True)
            torch.save(pol.state_dict(), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
