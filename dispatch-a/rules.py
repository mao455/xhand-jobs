import json
import math
import statistics

from features import five, recovery, requires, vector


def predict(d, c, m):
    f = vector(d, c)
    p = m["preprocess"]
    w = m["weights"]
    assert list(f) == p["names"]
    x = [
        max(-4, min(4, (f[k] - u) / s))
        for k, u, s in zip(p["names"], p["mean"], p["std"])
    ]

    def layer(name, x):
        return [
            sum(i * j for i, j in zip(v, x)) + b
            for v, b in zip(w[name + ".weight"], w[name + ".bias"])
        ]

    a, b = layer("2", [math.tanh(v) for v in layer("0", x)])
    return a, b * 25 + 75


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def keys(d, s):
    assert type(d) is dict and set(d) == set(s.split())


def counts(x):
    assert (
        type(x) is list
        and len(x) == 2
        and all(type(n) is int and n in (1, 2) for n in x)
    )


def check_f(o):
    for k, r in zip(five, [64, 500, 500, 500, 1]):
        assert o[k] is None or numeric(o[k]) and 0 <= o[k] <= r


def validate(d):
    keys(d, "schema phase mode calibration_k order observation candidates")
    k = d["calibration_k"]
    assert type(k) is int and k in (0, 1, 3, 5)
    assert (d["schema"], d["phase"], d["mode"]) == (
        "cap.dispatch.v1",
        "before_first_action",
        "calibrated" if k else "card_only",
    )
    o = d["observation"]
    u = d["order"]
    keys(u, "goal requested_counts total_count_if_public remaining_s")
    counts(u["requested_counts"])
    assert (
        u["goal"] == "sort_then_clear"
        and u["total_count_if_public"] == 8
        and numeric(u["remaining_s"])
        and 0 < u["remaining_s"] <= 180
    )
    keys(o, "profile age_ms q_rad cmd_rad " + " ".join(five))
    check_f(o)
    assert (
        o["profile"] == "xarm7_xhand_v1"
        and numeric(o["age_ms"])
        and 0 <= o["age_ms"] <= 100
    )
    for x in [o["q_rad"], o["cmd_rad"]]:
        assert (
            type(x) is list
            and len(x) == 19
            and all(numeric(y) and abs(y) <= 6.4 for y in x)
        )
    cs = d["candidates"]
    assert type(cs) is list and len(cs) <= 32
    for c in cs:
        keys(
            c,
            "slot goal interface requires hard_checks applicability_claims recovery evidence",
        )
        assert type(c["slot"]) is int and 0 <= c["slot"] < 32
        assert c["goal"] == u["goal"] and c["interface"] == "bin_order.v1"
        assert c["hard_checks"] == [] and c["applicability_claims"] == []
        req = c["requires"]
        assert (
            type(req) is list
            and set(req) <= set(requires)
            and len(req) == len(set(req))
        )
        r = c["recovery"]
        keys(r, " ".join(recovery))
        assert all(x in ("unknown", "yes", "no") for x in r.values())
        e = c["evidence"]
        keys(e, "n full_ok first_ok median_elapsed_s cases")
        assert type(e["cases"]) is list and len(e["cases"]) == e["n"] == k
        assert all(type(e[n]) is int for n in ("n", "full_ok", "first_ok"))
        for b in e["cases"]:
            keys(b, "features requested_counts first_ok full_ok elapsed_s")
            keys(b["features"], " ".join(five))
            check_f(b["features"])
            counts(b["requested_counts"])
            assert (
                all(type(b[i]) is bool for i in ["first_ok", "full_ok"])
                and b["first_ok"] >= b["full_ok"]
            )
            assert numeric(b["elapsed_s"]) and 0 <= b["elapsed_s"] <= 180.001
        for n in ["first_ok", "full_ok"]:
            assert e[n] == sum(x[n] for x in e["cases"])
        assert e["median_elapsed_s"] == (
            statistics.median(x["elapsed_s"] for x in e["cases"]) if k else None
        )
    assert len(set(c["slot"] for c in cs)) == len(cs)


def scores(d, c, m):
    o = d["observation"]
    r = c["recovery"]
    e = c["evidence"]
    k = e["n"]
    hard = (
        any(o[x] is not None and o[x] <= 5 for x in five[1:3])
        or (o[five[3]] or 0) >= 45
    )
    rule = sum(r[x] == "yes" for x in recovery if x != "rearrange" or hard)
    logit, elapsed = predict(d, c, m)

    def dist(v):
        a = [
            ((o[x] - v[x]) / scale) ** 2
            for x, scale in zip(five, [2, 20, 10, 25, 0.05])
            if o[x] is not None and v[x] is not None
        ]
        return sum(a) / len(a) if len(a) >= 3 else math.inf

    def med(cases, default):
        return statistics.median(
            [b["elapsed_s"] for b in cases if b["full_ok"]] or [default]
        )

    p = (1 + e["full_ok"]) / (k + 2)
    t = med(e["cases"], 180)
    nn = sorted(
        [b for b in e["cases"] if math.isfinite(dist(b["features"]))],
        key=lambda b: dist(b["features"]),
    )[:3]
    near = (sum(x["full_ok"] for x in nn) + 3 * p) / (len(nn) + 3)
    rank = -elapsed if m["time_only"] else logit
    mix = (
        [p, -(3 * elapsed + e["full_ok"] * t) / (3 + e["full_ok"])]
        if m["time_only"]
        else [p, logit]
    )
    return dict(
        mlp=[rank] if not k else mix,
        plain=[rank],
        rule=[rule],
        history=[p, -t],
        nearest=[near, -med(nn, t)],
        uniform=[0],
        time_s=elapsed,
        logit=logit,
    )


def choose(d, m, method="mlp"):
    validate(d)
    if not d["candidates"]:
        return None, {}
    sc = {c["slot"]: scores(d, c, m) for c in d["candidates"]}
    best = max(x[method] for x in sc.values())
    slots = [s for s, x in sc.items() if x[method] == best]
    return dict(
        slot=min(slots),
        decision="run",
        confidence="unknown",
        reason_codes=["tie"] if len(slots) > 1 else [],
    ), sc


def unique(pairs):
    d = dict(pairs)
    assert len(d) == len(pairs)
    return d


if __name__ == "__main__":
    import argparse

    if not __debug__:
        raise SystemExit("Validation requires Python without -O.")
    parser = argparse.ArgumentParser(
        description="Select one program from a cap.dispatch.v1 document."
    )
    parser.add_argument("dispatch", type=argparse.FileType("r", encoding="utf-8"))
    parser.add_argument("model", type=argparse.FileType("r", encoding="utf-8"))
    parser.add_argument(
        "--method",
        choices=["mlp", "plain", "history", "nearest", "rule", "uniform"],
        default="mlp",
    )
    args = parser.parse_args()
    d = json.load(args.dispatch, object_pairs_hook=unique)
    m = json.load(args.model, object_pairs_hook=unique)
    pick, _ = choose(d, m, args.method)
    print(json.dumps(pick, allow_nan=False))
    if pick is None:
        raise SystemExit(2)
