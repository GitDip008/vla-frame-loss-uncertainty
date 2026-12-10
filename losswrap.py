"""Gilbert-Elliott burst loss with stale-frame hold.

Textbook chain: the state is drawn first and the frame is lost iff the state is LOSS.
GOOD -> LOSS with p_en, LOSS -> GOOD with p_ex. Started from the stationary
distribution, so loss fraction d = p_en / (p_en + p_ex) and mean burst length
l = 1 / p_ex hold from the first step.

A lost frame is replaced by the last frame that arrived. A frame after a burst is
passed through unchanged (no catch-up noise).
"""
import numpy as np


def ge_mask(T, d, l, rng):
    """Bool mask of length T, True = frame lost."""
    out = np.zeros(T, dtype=bool)
    if d <= 0:
        return out
    p_ex = 1.0 / l
    p_en = p_ex * d / (1.0 - d)
    if not 0 < p_en <= 1:
        raise ValueError(f"d={d}, l={l} gives p_en={p_en:.3f}, outside (0, 1]")
    s = rng.random() < d  # stationary start
    for t in range(T):
        out[t] = s
        s = (rng.random() >= p_ex) if s else (rng.random() < p_en)
    return out


def ages(mask):
    """Age of the newest delivered frame at each step (0 = current frame arrived).
    If the episode starts inside a burst, age counts from step 0."""
    a = np.zeros(len(mask), dtype=np.int64)
    c = 0
    for t, lost in enumerate(mask):
        c = c + 1 if lost else 0
        a[t] = c
    return a


class StaleHold:
    """Online hold: call with the true observation each step, get what the policy receives.
    Step 0 is always delivered so there is something to hold."""

    def __init__(self, mask):
        self.mask = mask
        self.t = 0
        self.last = None

    def __call__(self, obs):
        lost = self.t > 0 and self.mask[self.t]
        if not lost:
            self.last = obs.copy()
        self.t += 1
        return self.last, lost
