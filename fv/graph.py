"""The map reader: a graph attention network over the players in a 360 snapshot.

Nodes are the visible players, plus the ball and the place it goes to. Each player is
linked to the nearest eight others and to both ball nodes.
"""
import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from .actions import LENGTH, WIDTH
from .features import GOAL_HALF, TYPES

MAX_PLAYERS = 23
NEAREST = 8
PER_NODE = 14
PER_ACTION = len(TYPES) + 6


def area_share(polygon):
    """Share of the pitch that the camera could see."""
    p = np.asarray(polygon, dtype="float64").reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2 / (LENGTH * WIDTH))


def snapshot_arrays(a, players, views):
    """`a`: one row per action, unique match_id and action_id. Keeps its order.

    Returns arrays for the actions that have a snapshot, and their positions in `a`.
    """
    has = views[["match_id", "action_id"]].copy()
    has["seen"] = [area_share(v) for v in views["visible_area"]]
    key = a[["match_id", "action_id"]].reset_index(drop=True).reset_index().merge(has, on=["match_id", "action_id"])
    key["slot"] = np.arange(len(key))
    q = players.merge(key[["match_id", "action_id", "slot"]], on=["match_id", "action_id"])
    q = q.sort_values(["slot", "actor"], ascending=[True, False], kind="stable")
    place = q.groupby("slot").cumcount().to_numpy()
    q, place = q[place < MAX_PLAYERS], place[place < MAX_PLAYERS]
    nodes = np.zeros((len(key), MAX_PLAYERS, 5), dtype="float32")
    there = np.zeros((len(key), MAX_PLAYERS), dtype=bool)
    nodes[q["slot"], place] = q[["x", "y", "teammate", "actor", "keeper"]].to_numpy("float32")
    there[q["slot"], place] = True
    b = a.iloc[key["index"].to_numpy()]
    return {
        "nodes": nodes, "there": there, "seen": key["seen"].to_numpy("float32"),
        "ball": b[["x", "y", "end_x", "end_y"]].to_numpy("float32"),
        "type": pd.Categorical(b["type"], categories=TYPES).codes.astype("int64"),
        "pressure": b["under_pressure"].to_numpy("float32"),
        "success": b["success"].to_numpy("float32"),
        "y": b[["scores", "concedes"]].to_numpy("float32")}, key["index"].to_numpy()


def _goal(x, y):
    dx, dy = LENGTH - x, y - WIDTH / 2
    angle = (torch.atan2(dy + GOAL_HALF, dx) - torch.atan2(dy - GOAL_HALF, dx)).abs()
    return torch.hypot(dx, dy), angle


class Snapshots:
    def __init__(self, arrays, device):
        self.device = device
        self.t = {k: torch.as_tensor(np.nan_to_num(v) if v.dtype.kind == "f" else v, device=device)
                  for k, v in arrays.items()}

    def batch(self, rows, mirror=None, players=True):
        """Everything known about the situation except whether the action succeeded."""
        t = self.t
        n, there, ball = t["nodes"][rows], t["there"][rows], t["ball"][rows]
        if not players:
            there = torch.zeros_like(there)
        xy, tags = n[..., :2], n[..., 2:]
        if mirror is not None:                       # the pitch is the same upside down
            m = mirror[:, None]
            xy = torch.stack([xy[..., 0], torch.where(m, WIDTH - xy[..., 1], xy[..., 1])], -1)
            ball = torch.stack([ball[:, 0], torch.where(mirror, WIDTH - ball[:, 1], ball[:, 1]),
                                ball[:, 2], torch.where(mirror, WIDTH - ball[:, 3], ball[:, 3])], -1)
        B = len(rows)
        xy = torch.cat([ball.view(B, 2, 2), xy], 1)
        there = torch.cat([there.new_ones(B, 2), there], 1)
        kind = xy.new_zeros(B, xy.shape[1], 6)
        kind[:, 0, 0] = kind[:, 1, 1] = 1
        kind[:, 2:, 2] = tags[..., 0]; kind[:, 2:, 3] = 1 - tags[..., 0]
        kind[:, 2:, 4:] = tags[..., 1:]
        dist, angle = _goal(xy[..., 0], xy[..., 1])
        to_ball = torch.cdist(xy, xy[:, :2])
        node = torch.cat([kind, xy[..., :1] / LENGTH, xy[..., 1:] / WIDTH, dist[..., None] / 50, angle[..., None],
                          to_ball / 20, torch.exp(-to_ball / 4)], -1)
        # links
        d = torch.cdist(xy, xy)
        far = ~there[:, None, :] | ~there[:, :, None]
        d_players = d[:, 2:, 2:].masked_fill(far[:, 2:, 2:], 1e4)
        kth = d_players.topk(min(NEAREST + 1, d_players.shape[-1]), largest=False).values[..., -1:]
        link = torch.ones_like(far)
        link[:, 2:, 2:] = d_players <= kth
        link &= ~far
        link |= torch.eye(xy.shape[1], dtype=torch.bool, device=self.device)
        side = kind[..., 2] - kind[..., 3]
        rel = (xy[:, None] - xy[:, :, None]) / 20
        edge = torch.cat([rel, d[..., None] / 20, torch.exp(-d[..., None] / 4), (side[:, :, None] * side[:, None])[..., None]], -1)
        move = (ball[:, 2:] - ball[:, :2]) / 30
        action = torch.cat([nn.functional.one_hot(t["type"][rows], len(TYPES)).float(), move,
                            torch.hypot(move[:, 0], move[:, 1])[:, None], (ball[:, 2:3] / LENGTH),
                            t["pressure"][rows][:, None], t["seen"][rows][:, None]], -1)
        return node, edge, link, there, action


class Attention(nn.Module):
    def __init__(self, width, heads, drop):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, heads))
        self.out = nn.Linear(width, width)
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.mix = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(drop)

    def forward(self, h, edge, link):
        B, N, W = h.shape
        q, k, v = self.qkv(self.n1(h)).view(B, N, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(W // self.heads) + self.bias(edge).permute(0, 3, 1, 2)
        s = s.float().masked_fill(~link[:, None], -1e9).softmax(-1).to(v.dtype)
        h = h + self.drop(self.out((s @ v).transpose(1, 2).reshape(B, N, W)))
        return h + self.drop(self.mix(self.n2(h)))


class MapReader(nn.Module):
    """Reads the map, then adjusts the action model's prediction up or down."""

    def __init__(self, width=96, layers=3, heads=4, drop=0.1):
        super().__init__()
        self.config = dict(width=width, layers=layers, heads=heads, drop=drop)
        self.node = nn.Linear(PER_NODE, width)
        self.action = nn.Sequential(nn.Linear(PER_ACTION, width), nn.GELU(), nn.Linear(width, width))
        self.layers = nn.ModuleList(Attention(width, heads, drop) for _ in range(layers))
        self.read = nn.Sequential(nn.LayerNorm(5 * width), nn.Linear(5 * width, width), nn.GELU(), nn.Dropout(drop))
        self.pass_head = nn.Linear(width, 1)
        self.value_head = nn.Sequential(nn.Linear(width + 3, width), nn.GELU(), nn.Linear(width, 2))
        nn.init.zeros_(self.value_head[-1].weight); nn.init.zeros_(self.value_head[-1].bias)

    def forward(self, node, edge, link, there, action):
        act = self.action(action)
        h = self.node(node) + act[:, None]
        for layer in self.layers:
            h = layer(h, edge, link)
        w = there[..., None].to(h.dtype)
        mean = (h * w).sum(1) / w.sum(1)
        top = h.masked_fill(~there[..., None], -1e4).amax(1)
        return self.read(torch.cat([h[:, 0], h[:, 1], mean, top, act], -1))

    def pass_logit(self, z):
        return self.pass_head(z)[:, 0]

    def value_logit(self, z, success, base):
        extra = torch.cat([success[:, None] - .5, (base - base.new_tensor([-4.8, -6.2])) / 1.2], -1)
        return base + self.value_head(torch.cat([z, extra], -1))


def _amp(device):
    return torch.autocast(device.type, enabled=device.type == "cuda")


@torch.no_grad()
def predict(model, snaps, rows, base=None, players=True, batch=4096):
    """Chances to score and concede, or pass success when `base` is None."""
    model.eval()
    out = []
    for r in torch.as_tensor(rows, device=snaps.device).split(batch):
        p = 0
        for flip in (False, True):                   # average both mirror images
            with _amp(snaps.device):
                z = model(*snaps.batch(r, torch.full((len(r),), flip, device=snaps.device), players))
                o = model.pass_logit(z) if base is None else model.value_logit(z, snaps.t["success"][r], base[r])
            p = p + torch.sigmoid(o.float()) / 2
        out.append(p)
    return torch.cat(out).cpu().numpy()


def _loss(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(0)


def train(snaps, base, fit_rows, tune_rows, seed=0, pass_epochs=8, epochs=10, batch=1024, lr=1e-3,
          patience=3, players=True, after_pass=None, say=None):
    """Pass success first (if pass_epochs > 0), then scoring and conceding.

    The second stage learns from snaps.t["y"], which may be chances rather than yes or no.

    `after_pass` is called with the model between the two stages.
    """
    torch.manual_seed(seed)
    device = snaps.device
    model = MapReader().to(device)
    passes = (snaps.t["type"] <= 1).cpu().numpy()    # passes and crosses
    for stage, n_epochs, rate in (("pass", pass_epochs, lr), ("value", epochs, lr / 2)):
        if not n_epochs:
            continue
        keep = (lambda r: r[passes[r]]) if stage == "pass" else (lambda r: r)
        rows, tune = torch.as_tensor(keep(fit_rows), device=device), keep(tune_rows)
        y = snaps.t["success"] if stage == "pass" else snaps.t["y"]
        y_tune = y[torch.as_tensor(tune, device=device)].cpu().numpy()
        opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.05)
        steps = max(len(rows) // batch, 1)
        total, warm = steps * n_epochs, min(200, steps)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, .02 + .98 * .5 * (1 + math.cos(math.pi * min(s / total, 1)))))
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        b = None if stage == "pass" else base

        def score():
            ll = _loss(predict(model, snaps, tune, b, players), y_tune)
            return float(ll) if stage == "pass" else float((ll / start).sum())

        if stage == "value":                         # epoch 0 is the action model, unchanged
            start = _loss(torch.sigmoid(base[torch.as_tensor(tune, device=device)]).cpu().numpy(), y_tune)
        best = np.inf if stage == "pass" else 2.0
        state, bad = {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        for ep in range(n_epochs):
            model.train()
            order = rows[torch.randperm(len(rows), device=device)]
            for i in range(steps):
                r = order[i * batch:(i + 1) * batch]
                with _amp(device):
                    z = model(*snaps.batch(r, torch.rand(len(r), device=device) < .5, players))
                    o = model.pass_logit(z) if stage == "pass" else model.value_logit(z, snaps.t["success"][r], base[r])
                loss = nn.functional.binary_cross_entropy_with_logits(o.float(), y[r], reduction="none").mean(0).sum()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
            s = score()
            if say:
                say(f"    {stage} epoch {ep + 1}: {s:.5f}")
            if s < best:
                best, bad = s, 0
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(state)
        if stage == "pass" and after_pass:
            after_pass(model)
    return model
