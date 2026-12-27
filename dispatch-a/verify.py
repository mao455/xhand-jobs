"""Recompute published selection results and paired comparisons with the standard library."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "report"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def flag(x):
    return {"True": 1, "False": 0}[x]


def close(x, y):
    if not math.isclose(float(x), float(y), abs_tol=1e-9):
        raise ValueError((x, y))


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O.")
    orders = read("orders")
    truth = {(r["scene"], r["author"]): r for r in orders}
    repeat = {(r["scene"], r["author"]): r for r in read("repeat")}
    assert len(orders) == len(truth) == 48 and len(repeat) == 12
    scenes = {f"T{i}" for i in range(1, 9)}
    programs = {r["author"] for r in orders}
    assert len(programs) == 6 and set(truth) == {
        (n, p) for n in scenes for p in programs
    }
    assert set(repeat) == {(n, p) for n in ("T1", "T2") for p in programs}
    groups = defaultdict(dict)

    def key(r):
        return r["lib"], r["k"], r["method"]

    for r in read("choices"):
        n, p = r["scene"], r["program"]
        z = truth[n, p]
        g = groups[key(r)]
        assert n not in g
        assert (r["success"], r["first"], r["correct"]) == (
            z["success"],
            z["first_order"],
            z["correct"],
        )
        close(r["seconds"], z["sim_s"])
        g[n] = z
    assert len(groups) == 112 and all(set(g) == scenes for g in groups.values())
    checked = set()
    for r in read("summary"):
        group = groups[key(r)]
        assert key(r) not in checked
        checked.add(key(r))
        close(r["n"], len(group))
        close(r["coverage"], len(group) / len(scenes))
        for field, source, cast in [
            ("ok", "success", flag),
            ("first", "first_order", flag),
            ("correct", "correct", int),
        ]:
            close(r[field], sum(cast(z[source]) for z in group.values()))
        close(r["mean_s"], mean(float(z["sim_s"]) for z in group.values()))
        merged = []
        for n, z in group.items():
            other = repeat.get((n, z["author"]), z)
            merged.append((float(z["sim_s"]) + float(other["sim_s"])) / 2)
        close(r["merged_mean_s"], mean(merged))
    assert checked == set(groups)
    for r in read("contrasts"):
        a, b = [groups[r["lib"], r["k"], m] for m in ("mlp", r["against"])]
        diff = [flag(a[n]["success"]) - flag(b[n]["success"]) for n in scenes]
        close(r["rescued"], diff.count(1))
        close(r["lost"], diff.count(-1))
        close(r["diff"], mean(diff))
        saved = [
            float(b[n]["sim_s"]) - float(a[n]["sim_s"])
            for n in scenes
            if flag(a[n]["success"]) and flag(b[n]["success"])
        ]
        close(r["both_ok"], len(saved))
        if saved:
            close(r["saved_s"], mean(saved))
    print("PASS: 48 test runs, 12 repeats, 896 decisions, 112 summary rows")
    for lib in ("mixed", "new"):
        for k in ("0", "1", "3", "5"):
            values = {
                m: round(mean(float(z["sim_s"]) for z in groups[lib, k, m].values()), 2)
                for m in ("mlp", "history", "nearest")
            }
            print(lib, k, values)


if __name__ == "__main__":
    main()
