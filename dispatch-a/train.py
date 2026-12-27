"""Train the shared MLP. The caller supplies the split by physical pile."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from features import vector
from rules import unique, validate


def js(x):
    return json.dumps(x, allow_nan=False, sort_keys=True, default=lambda v: v.tolist())


def put(p, obj):
    p.write_text(js(obj) + "\n")


def train(rows, out, init=None, seed=8128):
    t = time.time()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assert all(
        r["role"] in ["train", "val"]
        and type(r["success"]) is bool
        and 0 <= r["sim_s"] <= 180.001
        for r in rows
    )
    x = []
    clean = []
    for r in rows:
        d = r["dispatch"]
        validate(d)
        assert d["calibration_k"] == 0 and len(d["candidates"]) == 1
        clean.append(js(d))
        f = vector(d, d["candidates"][0])
        x.append(list(f.values()))
    (out / "features.jsonl").write_text("\n".join(clean) + "\n")
    put(
        out / "labels.json",
        [{k: r[k] for k in ["scene", "role", "success", "sim_s"]} for r in rows],
    )
    tr = np.array([r["role"] == "train" for r in rows])
    x = np.asarray(x)
    assert tr.any() and (~tr).any()
    assert not set(r["scene"] for r in rows if r["role"] == "train") & set(
        r["scene"] for r in rows if r["role"] == "val"
    )
    y = np.array([int(r["success"]) for r in rows])
    s = np.array([r["sim_s"] for r in rows])
    mu = x[tr].mean(0)
    sd = x[tr].std(0)
    sd[sd < 1e-6] = 1
    spec = dict(
        mean=mu, std=sd, names=list(f), time_offset=75.0, time_scale=25.0, clip=4.0
    )
    if init:
        spec = json.loads((Path(init) / "preprocess.json").read_text())
        assert spec["names"] == list(f)
        mu = spec["mean"]
        sd = spec["std"]
    put(out / "preprocess.json", spec)
    X, Y, S = [
        torch.tensor(z, dtype=torch.float32)
        for z in [np.clip((x - mu) / sd, -4, 4), y, (s - 75) / 25]
    ]
    net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 2))
    if init:
        net.load_state_dict(torch.load(Path(init) / "best.pt", weights_only=True))
    initp = torch.cat([p.detach().flatten() for p in net.parameters()])
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.003 if init else 0.01, weight_decay=0.02
    )

    def pairs(m):
        return [
            (i, j)
            for i, j in itertools.permutations(np.flatnonzero(m), 2)
            if rows[i]["scene"] == rows[j]["scene"] and y[i] > y[j]
        ]

    pp = pairs(tr)
    vp = pairs(~tr)

    def loss(z, m, p):
        a = z[:, 0]
        b = z[:, 1]
        ok = m & (y == 1)
        bce = F.binary_cross_entropy_with_logits(a[m], Y[m])
        reg = F.smooth_l1_loss(b[ok], S[ok]) if ok.any() else torch.tensor(0.0)
        rank = (
            F.softplus(torch.stack([a[j] - a[i] for i, j in p])).mean()
            if p
            else torch.tensor(0.0)
        )
        return bce + 0.4 * rank + 0.5 * reg

    curve = []
    best = 1e9
    for ep in range(1, 401):
        L = loss(net(X), tr, pp)
        opt.zero_grad()
        L.backward()
        opt.step()
        with torch.no_grad():
            z = net(X)
            v = float(loss(z, ~tr, vp))
            mae = (
                float(((z[:, 1] - S)[(~tr) & (y == 1)]).abs().mean() * 25)
                if y[~tr].sum()
                else None
            )
        curve.append([ep, L.item(), v, mae])
        if v < best - 1e-7:
            best = v
            epoch = ep
            torch.save(net.state_dict(), out / "best.pt")
        if ep - epoch >= 35:
            break
    net.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    with torch.no_grad():
        z = net(X)
        delta = float(
            (torch.cat([p.flatten() for p in net.parameters()]) - initp).norm()
        )
        w = {k: v.tolist() for k, v in net.state_dict().items()}
        valid = (~tr) & (y == 1)
        meta = dict(
            seed=seed,
            torch=str(torch.__version__),
            init=init,
            n_train=int(tr.sum()),
            n_val=int((~tr).sum()),
            pos_train=y[tr].sum(),
            pos_val=y[~tr].sum(),
            pairs=len(pp),
            valpairs=len(vp),
            epoch=epoch,
            epochs=ep,
            delta=delta,
            wall=time.time() - t,
            loss=best,
            mae=curve[epoch - 1][-1],
            median_baseline_mae=abs(s[valid] - np.median(s[tr & (y == 1)])).mean()
            if valid.any()
            else None,
        )
        put(
            out / "model.json",
            dict(
                weights=w, preprocess=spec, time_only=bool(y[tr].min() == y[tr].max())
            ),
        )
        put(out / "curve.json", curve)
        put(out / "meta.json", meta)
        print(js(meta))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--init", help="Previous training directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory.")
    rows = [
        json.loads(line, object_pairs_hook=unique)
        for line in args.jsonl.read_text().splitlines()
        if line.strip()
    ]
    train(rows, args.out, args.init)
