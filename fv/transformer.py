"""The storyteller: a small transformer that reads the last few actions in order."""
import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from .actions import LENGTH, WIDTH
from .features import BODIES, GOAL_HALF, SUBTYPES, TYPES

NUMBERS = 17  # numbers describing each action, see Windows.batch
CONTEXT = 8   # period (4), clock, goal lead, women, international


def _index(s, names):
    return pd.Categorical(s, categories=names).codes.astype("int8") + 1  # 0 means "none"


def action_arrays(a, women, international):
    """Compact arrays for one competition, one row per action."""
    lead = (a.home_goal.astype(int) - a.away_goal.astype(int)).groupby(a.match_id).cumsum().to_numpy()
    home = a.is_home.to_numpy(bool)
    n = len(a)
    new = np.r_[True, (a.match_id.to_numpy()[1:] != a.match_id.to_numpy()[:-1])
                | (a.period.to_numpy()[1:] != a.period.to_numpy()[:-1])]
    first = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    return {
        "xy": a[["x", "y", "end_x", "end_y"]].to_numpy("float32") / np.float32([LENGTH, WIDTH, LENGTH, WIDTH]),
        "cat": np.column_stack([_index(a.type, TYPES), _index(a.subtype, SUBTYPES), _index(a.body, BODIES)]),
        "flag": np.column_stack([a.success, a.under_pressure]).astype("float32"),
        "home": home, "time": a.time_s.to_numpy("float32"),
        "back": np.minimum(np.arange(n) - first, 127).astype("int8"),  # actions available before this one
        "ctx": np.column_stack([*(a.period.to_numpy() == p for p in (1, 2, 3, 4)), a.time_s / 5400,
                                np.clip(np.where(home, lead, -lead), -3, 3) / 3,
                                np.full(n, women), np.full(n, international)]).astype("float32"),
        "y": a[["scores", "concedes"]].to_numpy("float32")}


class Windows:
    """Holds every action on the device and cuts out histories on the fly."""

    def __init__(self, arrays, device):
        self.t = {k: torch.as_tensor(np.nan_to_num(v) if v.dtype.kind == "f" else np.array(v), device=device)
                  for k, v in arrays.items()}
        self.device = device

    def batch(self, rows, length):
        """Histories ending at `rows`, oldest first, seen from the acting team's side."""
        t = self.t
        ago = torch.arange(length - 1, -1, -1, device=self.device)
        real = ago[None] <= t["back"][rows].long()[:, None]
        at = (rows[:, None] - ago[None]).clamp_min(0)
        same = t["home"][at] == t["home"][rows][:, None]
        xy = t["xy"][at]
        xy = torch.where(same[..., None], xy, 1 - xy)
        m = xy * xy.new_tensor([LENGTH, WIDTH, LENGTH, WIDTH])
        parts = [2 * xy - 1]
        for i in (0, 2):
            dx, dy = LENGTH - m[..., i], m[..., i + 1] - WIDTH / 2
            angle = (torch.atan2(dy + GOAL_HALF, dx) - torch.atan2(dy - GOAL_HALF, dx)).abs()
            dist = torch.hypot(dx, dy)
            parts += [torch.stack([dist / 50 - 1, torch.exp(-dist / 12), angle], -1)]
        move = (m[..., 2:] - m[..., :2]) / 30
        gap = torch.log1p((t["time"][rows][:, None] - t["time"][at]).clamp_min(0))[..., None] / 4
        flag = t["flag"][at]
        centre = (xy[..., 1::2] - .5).abs()
        x = torch.cat([*parts, move, gap, flag, centre], -1)
        return x, t["cat"][at].long(), same.long(), ~real, t["ctx"][rows]


class Storyteller(nn.Module):
    def __init__(self, length, width=128, layers=3, heads=4, drop=0.1):
        super().__init__()
        self.config = dict(length=length, width=width, layers=layers, heads=heads, drop=drop)
        self.numbers = nn.Linear(NUMBERS, width)
        self.kind = nn.Embedding(len(TYPES) + 1, width)
        self.subtype = nn.Embedding(len(SUBTYPES) + 1, width)
        self.body = nn.Embedding(len(BODIES) + 1, width)
        self.side = nn.Embedding(2, width)
        self.place = nn.Parameter(torch.zeros(length, width))
        self.context = nn.Sequential(nn.Linear(CONTEXT, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, drop, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))
        for e in (self.kind, self.subtype, self.body, self.side):
            nn.init.normal_(e.weight, std=0.02)
        self.out[-1].bias.data = torch.tensor([math.log(.0117), math.log(.0031)])

    def forward(self, x, cat, side, missing, ctx):
        h = (self.numbers(x) + self.kind(cat[..., 0]) + self.subtype(cat[..., 1])
             + self.body(cat[..., 2]) + self.side(side) + self.place)
        h = torch.cat([h[:, :-1], h[:, -1:] + self.context(ctx)[:, None]], 1)
        return self.out(self.encoder(h, src_key_padding_mask=missing)[:, -1])


@torch.no_grad()
def predict(model, windows, rows, batch=16384):
    model.eval()
    rows = torch.as_tensor(rows, device=windows.device)
    length = model.config["length"]
    out = []
    for r in rows.split(batch):
        with torch.autocast(windows.device.type, enabled=windows.device.type == "cuda"):
            z = model(*windows.batch(r, length))
        out.append(torch.sigmoid(z.float()))
    return torch.cat(out).cpu().numpy()


def train(windows, fit_rows, tune_rows, length, seed=0, epochs=10, batch=4096, lr=1e-3, patience=2, say=print):
    """Returns the model from the epoch that did best on the tuning matches."""
    torch.manual_seed(seed)
    device = windows.device
    model = Storyteller(length).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    fit_rows = torch.as_tensor(fit_rows, device=device)
    steps = len(fit_rows) // batch
    warm, total = min(1000, steps), steps * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(s / total, 1)))))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    y_tune = windows.t["y"][torch.as_tensor(tune_rows, device=device)].cpu().numpy()
    base = y_tune.mean(0)
    guess = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        order = fit_rows[torch.randperm(len(fit_rows), device=device)]
        for i in range(steps):
            r = order[i * batch:(i + 1) * batch]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z = model(*windows.batch(r, length))
            loss = nn.functional.binary_cross_entropy_with_logits(z.float(), windows.t["y"][r], reduction="none").mean(0).sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
        p = np.clip(predict(model, windows, tune_rows), 1e-7, 1 - 1e-7)
        ll = -(y_tune * np.log(p) + (1 - y_tune) * np.log(1 - p)).mean(0)
        score = (ll / guess).sum()
        say(f"  epoch {ep + 1}: tuning improvement {1 - ll[0] / guess[0]:.4f} scoring, {1 - ll[1] / guess[1]:.4f} conceding")
        if score < best:
            best, bad = score, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model
