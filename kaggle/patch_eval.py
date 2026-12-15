"""Runs LeRobot's own `lerobot-eval` with two patches and no other changes:

1. Bursty frame loss: every env that make_env returns is wrapped. Camera images go through a
   Gilbert-Elliott channel (losswrap.ge_mask); a lost frame is replaced by the last delivered
   one. Robot state is never dropped. One mask per episode, seeded by the episode counter, so
   every condition sees the same seeds in the same order.
2. Sampling uncertainty: SmolVLAPolicy._get_action_chunk draws UNC_K chunks with fresh flow-
   matching noise, logs their spread, and returns the first (the policy acts as normal).

Settings come from env vars: LOSS_D, LOSS_L, UNC_K, UNC_OUT. All other args go to lerobot-eval.
Writes UNC_OUT/episodes.json and UNC_OUT/replans.json.
"""
import atexit, json, os, sys
import numpy as np
import torch
from losswrap import ge_mask

D, L = float(os.environ.get("LOSS_D", 0)), float(os.environ.get("LOSS_L", 1))
K, OUT = int(os.environ.get("UNC_K", 4)), os.environ.get("UNC_OUT", "unc")
S = {"ep": -1, "t": 0, "mask": None, "last": None, "age": 0}
EPISODES, REPLANS = [], []

try:
    import lerobot.scripts.lerobot_eval as ev
except ImportError:
    import lerobot.scripts.eval as ev
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def is_image(path):
    return any(s in path for s in ("pixels", "image"))


def grab(obs, path=""):
    """Copy of all image leaves of a (nested) observation dict."""
    if isinstance(obs, dict):
        return {k: grab(v, f"{path}/{k}") for k, v in obs.items()}
    return np.array(obs, copy=True) if is_image(path) else None


def put(obs, held, path=""):
    if isinstance(obs, dict):
        return {k: put(v, held[k], f"{path}/{k}") for k, v in obs.items()}
    return held if is_image(path) else obs


def find(info, key):
    if isinstance(info, dict):
        if key in info:
            return np.any(np.asarray(info[key]))
        return any(find(v, key) for v in info.values())
    return False


def wrap(env):
    if isinstance(env, dict):
        return {k: wrap(v) for k, v in env.items()}
    if isinstance(env, (list, tuple)):
        return type(env)(wrap(v) for v in env)
    if not (hasattr(env, "step") and hasattr(env, "reset")):
        return env
    reset0, step0 = env.reset, env.step

    def reset(*a, **k):
        obs, info = reset0(*a, **k)
        S["ep"] += 1; S["t"] = 0; S["age"] = 0
        S["mask"] = ge_mask(5000, D, L, np.random.default_rng(10_000 + S["ep"]))
        S["mask"][0] = False
        S["last"] = grab(obs)
        EPISODES.append({"ep": S["ep"], "success": False, "lost": 0, "steps": 0})
        return obs, info

    def step(action):
        obs, r, term, trunc, info = step0(action)
        S["t"] += 1
        e = EPISODES[-1]
        e["steps"] += 1
        e["success"] = bool(e["success"] or find(info, "is_success"))
        if S["mask"][S["t"]]:
            obs = put(obs, S["last"]); S["age"] += 1; e["lost"] += 1
        else:
            S["last"] = grab(obs); S["age"] = 0
        return obs, r, term, trunc, info

    env.reset, env.step = reset, step
    return env


make_env0 = ev.make_env
ev.make_env = lambda *a, **k: wrap(make_env0(*a, **k))

chunk0 = SmolVLAPolicy._get_action_chunk


def chunk(self, batch, *a, **k):
    k.pop("noise", None)
    outs = [chunk0(self, dict(batch), *a, **k) for _ in range(K)]
    n = self.config.n_action_steps
    A = torch.stack(outs)[:, :, :n].float()
    REPLANS.append({"ep": S["ep"], "t": S["t"], "age": S["age"], "spread": A.std(0).mean().item() if K > 1 else 0.0})
    return outs[0]


SmolVLAPolicy._get_action_chunk = chunk


@atexit.register
def save():
    os.makedirs(OUT, exist_ok=True)
    json.dump({"d": D, "l": L, "k": K, "episodes": EPISODES}, open(f"{OUT}/episodes.json", "w"))
    json.dump(REPLANS, open(f"{OUT}/replans.json", "w"))
    print(f"[patch_eval] d={D} l={L}: {len(EPISODES)} episodes, "
          f"success {np.mean([e['success'] for e in EPISODES]) if EPISODES else float('nan'):.2f}, "
          f"{len(REPLANS)} re-plans -> {OUT}")


if __name__ == "__main__":
    sys.argv = ["lerobot-eval"] + sys.argv[1:]
    ev.main()
