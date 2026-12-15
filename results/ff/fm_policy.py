"""Flow-matching policy for state-based Push-T.

Rectified flow: a = action chunk (H x 2), x0 ~ N(0, I), x_t = (1 - t) x0 + t a,
the network predicts the velocity a - x0. Sampling integrates dx/dt = v from t=0 to 1
with Euler steps. Observations and actions are min-max scaled to [-1, 1].
"""
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))

    def forward(self, x):
        return x + self.net(x)


class FlowPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim=2, n_obs=2, horizon=16, width=512, depth=4):
        super().__init__()
        self.act_dim, self.horizon = act_dim, horizon
        cond = obs_dim * n_obs + 64
        self.t_emb = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.inp = nn.Linear(act_dim * horizon + cond, width)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, act_dim * horizon))
        # normalisation stats, filled by set_stats and saved with the weights
        for k in ("obs_lo", "obs_hi", "act_lo", "act_hi"):
            self.register_buffer(k, torch.zeros(obs_dim if "obs" in k else act_dim))

    def set_stats(self, obs, act):
        self.obs_lo.copy_(obs.min(0).values); self.obs_hi.copy_(obs.max(0).values)
        self.act_lo.copy_(act.min(0).values); self.act_hi.copy_(act.max(0).values)

    def norm_obs(self, o):
        return 2 * (o - self.obs_lo) / (self.obs_hi - self.obs_lo + 1e-6) - 1

    def unnorm_act(self, a):
        return (a + 1) / 2 * (self.act_hi - self.act_lo + 1e-6) + self.act_lo

    def norm_act(self, a):
        return 2 * (a - self.act_lo) / (self.act_hi - self.act_lo + 1e-6) - 1

    def velocity(self, x, t, obs_n):
        """x: [B, H*A] noisy chunk, t: [B, 1], obs_n: [B, n_obs*obs_dim] normalised."""
        h = self.inp(torch.cat([x, obs_n, self.t_emb(t)], -1))
        return self.out(self.blocks(h))

    def loss(self, obs, act):
        """obs: [B, n_obs, obs_dim] raw, act: [B, H, A] raw."""
        B = obs.shape[0]
        o = self.norm_obs(obs).reshape(B, -1)
        a = self.norm_act(act).reshape(B, -1)
        x0 = torch.randn_like(a)
        t = torch.rand(B, 1, device=a.device)
        xt = (1 - t) * x0 + t * a
        return ((self.velocity(xt, t, o) - (a - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, obs, k=1, steps=10, generator=None, noise=None):
        """obs: [n_obs, obs_dim] raw. Returns k action chunks [k, H, A] in raw units."""
        o = self.norm_obs(obs).reshape(1, -1).expand(k, -1)
        x = noise if noise is not None else torch.randn(k, self.horizon * self.act_dim, device=o.device, generator=generator)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((k, 1), i * dt, device=o.device)
            x = x + dt * self.velocity(x, t, o)
        return self.unnorm_act(x.clamp(-1, 1).reshape(k, self.horizon, self.act_dim))
