"""Conditional rectified flow in grayscale display space, noise at t=0, image at t=1."""

import math

import torch
from torch import nn
import torch.nn.functional as F


class Residual(nn.Module):
    def __init__(self, incoming, width, cond):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, incoming),
            nn.SiLU(),
            nn.Conv2d(incoming, width, 3, padding=1),
        )
        self.norm = nn.GroupNorm(8, width)
        self.film = nn.Linear(cond, 2 * width)
        self.out = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        self.skip = (
            nn.Identity() if incoming == width else nn.Conv2d(incoming, width, 1)
        )

    def forward(self, x, cond):
        h = self.norm(self.net(x))
        gain, bias = self.film(cond)[:, :, None, None].chunk(2, dim=1)
        return self.skip(x) + self.out(h * (1 + gain) + bias)


class FlowUNet(nn.Module):
    def __init__(self, base, labels, views):
        super().__init__()
        if base < 8 or base % 8:
            raise ValueError("Base channels must be a positive multiple of eight")
        widths = [base * m for m in (1, 2, 3, 4)]
        cond = 4 * base
        self.register_buffer(
            "frequency", torch.exp(torch.linspace(0, -math.log(10000), base // 2))
        )
        self.time = nn.Sequential(
            nn.Linear(base, cond), nn.SiLU(), nn.Linear(cond, cond)
        )
        self.label = nn.Embedding(labels + 1, cond)
        self.view = nn.Embedding(views + 1, cond)
        self.stem = nn.Conv2d(1, base, 3, padding=1)
        self.enc = nn.ModuleList(Residual(w, w, cond) for w in widths)
        self.down = nn.ModuleList(
            nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip(widths, widths[1:])
        )
        self.norm = nn.LayerNorm(widths[-1])
        self.attn = nn.MultiheadAttention(widths[-1], 4, batch_first=True)
        self.mid = Residual(widths[-1], widths[-1], cond)
        self.dec = nn.ModuleList(
            Residual(a + b, a, cond) for a, b in reversed(list(zip(widths, widths[1:])))
        )
        self.out = nn.Sequential(
            nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, 1, 3, padding=1)
        )

    def forward(self, x, t, label, view):
        phase = t.float()[:, None] * 1000 * self.frequency[None]
        cond = (
            self.time(torch.cat((phase.sin(), phase.cos()), dim=1))
            + self.label(label)
            + self.view(view)
        )
        h = self.stem(x)
        skips = []
        for block, down in zip(self.enc[:-1], self.down):
            h = block(h, cond)
            skips.append(h)
            h = down(h)
        h = self.enc[-1](h, cond)
        size = min(16, h.shape[-1])
        pooled = F.adaptive_avg_pool2d(h, (size, size))
        tokens = self.norm(pooled.flatten(2).transpose(1, 2))
        context = self.attn(tokens, tokens, tokens, need_weights=False)[0]
        context = context.transpose(1, 2).reshape_as(pooled)
        h = self.mid(
            h
            + F.interpolate(
                context, size=h.shape[-2:], mode="bilinear", align_corners=False
            ),
            cond,
        )
        for block, skip in zip(self.dec, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = block(torch.cat((h, skip), dim=1), cond)
        return self.out(h)


def velocity_loss(model, batch, generator, drop=0.0):
    x, y, view = batch
    noise = torch.randn(x.shape, generator=generator, device=x.device)
    t = torch.rand(len(x), generator=generator, device=x.device)
    weight = t[:, None, None, None]
    mixed = (1 - weight) * noise + weight * x
    if drop:
        mask = torch.rand(len(x), generator=generator, device=x.device) < drop
        y, view = y.masked_fill(mask, 0), view.masked_fill(mask, 0)
    return F.mse_loss(model(mixed, t, y, view).float(), x - noise)


@torch.inference_mode()
def integrate(model, x, labels, views, steps=32, guidance=1.0):
    """Explicit second-order Heun integration. Clip only the final displayed output."""
    if steps < 1 or guidance < 0 or not math.isfinite(guidance):
        raise ValueError("Check integration steps and guidance")

    def field(state, time):
        t = state.new_full((len(state),), time)
        cond = model(state, t, labels, views)
        if guidance == 1:
            return cond
        uncond = model(state, t, torch.zeros_like(labels), torch.zeros_like(views))
        return uncond + guidance * (cond - uncond)

    dt = 1 / steps
    for i in range(steps):
        a = field(x, i * dt)
        b = field(x + dt * a, (i + 1) * dt)
        x = x + (0.5 * dt) * (a + b)
    return x
