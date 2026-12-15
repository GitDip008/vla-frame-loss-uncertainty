"""Train the flow-matching policy on lerobot/pusht_keypoints (state-based Push-T demos).

Observation = [block keypoints (16), agent position (2)], last 2 steps.
Target = next 16 actions. Chunks that run past the episode end repeat the last action.

Age-aware variant (the method, theory.md Prop 4):
  --stale       train on stale observations: per sample, draw a Gilbert-Elliott channel
                (d ~ U(0.1, 0.6), l log-uniform in [1.5, 50], clean with prob 0.25) and replace
                the block keypoints by the last delivered frame. Agent position stays fresh,
                as at test time. The two history slots get consistent ages (exact stationary law).
  --age_input   also give the policy log(1 + frame age) of each history slot (obs_dim 19).

Run: python train_pusht.py --steps 100000
     python train_pusht.py --steps 100000 --stale --out checkpoints/pusht_fm_stale.pt
     python train_pusht.py --steps 100000 --stale --age_input --out checkpoints/pusht_fm_age.pt
"""
import argparse, glob, math, os, time
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from fm_policy import FlowPolicy

N_OBS, H, N_KP = 2, 16, 16
MAX_LOG_AGE = math.log1p(300)  # normalisation range of the age feature (episodes are 300 steps)


def load_frames():
    """Per-frame obs [N, 18] and actions [N, 2], with each frame's episode start and end index."""
    root = snapshot_download("lerobot/pusht_keypoints", repo_type="dataset", allow_patterns=["data/*", "meta/*"])
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True))])
    df = df.sort_values(["episode_index", "frame_index"])
    obs = np.concatenate([np.stack(df["observation.environment_state"]), np.stack(df["observation.state"])], 1)
    ep = df["episode_index"].to_numpy()
    start = np.searchsorted(ep, ep, side="left"); end = np.searchsorted(ep, ep, side="right") - 1
    t = lambda x, dt=torch.float32: torch.tensor(np.asarray(x), dtype=dt)
    return t(obs), t(np.stack(df["action"])), t(start, torch.long), t(end, torch.long), len(np.unique(ep))


def sample_ages(B, dev, p_clean=0.25, d=None, l=None):
    """Ages [B, N_OBS] (oldest slot first) of the two history slots under a random GE channel.
    Stationary law: A_t = 0 w.p. 1-d, else Geometric(1/l) >= 1. If A_t >= 1 then A_{t-1} = A_t - 1.
    If A_t = 0 the previous state was LOSS w.p. p_en (the chain is reversible), then A_{t-1} ~ Geom(1/l)."""
    if d is None:
        d = torch.empty(B, device=dev).uniform_(0.1, 0.6)
        l = torch.exp(torch.empty(B, device=dev).uniform_(math.log(1.5), math.log(50)))
    p_en = (d / (l * (1 - d))).clamp(max=1.0)
    geom = lambda: (torch.log1p(-torch.rand(B, device=dev)) / torch.log1p(-1 / l)).floor() + 1
    a_now = torch.where(torch.rand(B, device=dev) < d, geom(), torch.zeros(B, device=dev))
    a_prev = torch.where(a_now > 0, a_now - 1,
                         torch.where(torch.rand(B, device=dev) < p_en, geom(), torch.zeros(B, device=dev)))
    a = torch.stack([a_prev, a_now], 1).long()
    return torch.where(torch.rand(B, 1, device=dev) < p_clean, torch.zeros_like(a), a)


def batch(obs, act, start, end, idx, stale, age_input):
    """Windows for frame indices idx. Same windows as the original fixed dataset when stale is off."""
    j = torch.arange(N_OBS - 1, -1, -1, device=idx.device)                 # 1, 0: oldest first
    o_idx = torch.maximum(idx[:, None] - j, start[idx][:, None])          # pad with the first frame
    a_idx = torch.minimum(idx[:, None] + torch.arange(H, device=idx.device), end[idx][:, None])
    o = obs[o_idx].clone()
    age = torch.zeros_like(o_idx)
    if stale:
        held = torch.maximum(o_idx - sample_ages(len(idx), idx.device), start[idx][:, None])
        age = o_idx - held                                                 # first frame is always delivered
        o[..., :N_KP] = obs[held][..., :N_KP]                              # only the camera part goes stale
    if age_input:
        o = torch.cat([o, torch.log1p(age.float())[..., None]], -1)
    return o, act[a_idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--stale", action="store_true")
    ap.add_argument("--age_input", action="store_true")
    ap.add_argument("--out", default="checkpoints/pusht_fm.pt")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    obs, act, start, end, n_ep = [x.to(dev) if torch.is_tensor(x) else x for x in load_frames()]
    obs_dim = obs.shape[-1] + args.age_input
    print(f"{n_ep} episodes, {len(obs)} windows, obs_dim {obs_dim}, stale {args.stale}, device {dev}")
    pol = FlowPolicy(obs_dim=obs_dim, n_obs=N_OBS, horizon=H).to(dev)
    stats_obs = obs
    if args.age_input:  # age feature normalised over [0, log(1 + 300)]
        stats_obs = torch.cat([obs, torch.linspace(0, MAX_LOG_AGE, len(obs), device=dev)[:, None]], -1)
    pol.set_stats(stats_obs, act)
    opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, run = time.time(), 0.0
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(obs), (args.batch,), device=dev)
        loss = pol.loss(*batch(obs, act, start, end, idx, args.stale, args.age_input))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run = 0.99 * run + 0.01 * loss.item() if step > 1 else loss.item()
        if step % 2000 == 0 or step == args.steps:
            print(f"step {step:6d}  loss {run:.4f}  {time.time() - t0:6.0f}s", flush=True)
            torch.save(pol.state_dict(), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
