"""Check the public order records and frozen entry points using only Python 3."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, label):
    if not condition:
        raise ValueError(f"Mismatch: {label}")


def score(title, rows, expected):
    actual = sum(int(r["win"]) for r in rows), len(rows)
    check(actual == expected, (title, actual, expected))
    print(f"{title:14} {actual[0]:4} / {actual[1]}")


def main():
    programs = read("policies/versions.csv")
    units = {p["name"]: p for p in programs}
    check(len(units) == len(programs) == 76, "program count")
    for p in programs:
        path = ROOT / "policies" / p["policy_path"]
        check(hashlib.sha256(path.read_bytes()).hexdigest() == p["sha256"], path)
        for module in p["modules"].split():
            check((ROOT / "policies" / module).is_file(), module)

    rows = read("review/tables/逐局.csv")
    keys = {(r["name"], r["case"], r["site"]) for r in rows}
    check(len(keys) == len(rows) == 2016, "unique runs")
    check(len({r["case"] for r in rows}) == 252, "distinct layouts")
    counts = Counter(r["name"] for r in rows)
    check(counts == {k: int(v["episodes"]) for k, v in units.items()}, "run counts")
    for r in rows:
        p = units[r["name"]]
        check(all(p[k] == r[k] for k in ("policy", "task", "group", "level")), r["path"])
        check(r["win"] in ("0", "1"), r["path"])
        for site in ("cedar", "opal"):
            check((r["name"], r["case"], site) in keys, r["path"])

    core = [r for r in rows if r["split"] in ("blind", "confirm", "third")]
    first = [r for r in core if r["split"] == "blind"]
    score("screen", [r for r in first if r["task"] != "C4"], (712, 720))
    score("C4 screen", [r for r in first if r["task"] == "C4"], (144, 144))
    score("confirmation", [r for r in core if r["split"] != "blind"], (568, 576))
    score("core", core, (1424, 1440))
    for split, expected in (("transfer", (377, 384)), ("local", (181, 192))):
        score(split, [r for r in rows if r["split"] == split], expected)

    v1 = [r for r in core if r["level"] == "1"]
    score("V1", v1, (856, 864))
    for site, wins in (("cedar", 432), ("opal", 424)):
        score(site, [r for r in v1 if r["site"] == site], (wins, 432))
    for task in ("C1", "C2", "C3", "A", "B", "C4"):
        subset = [r for r in v1 if r["task"] == task]
        score("V1 " + task, subset, (136 if task == "C3" else 144, 144))
    forks = read("review/tables/诊断-twin.csv")
    check(len(forks) == 240, "C2 branches")
    for row in forks:
        fork = json.loads(row["twin"])
        check(all(fork[k] for k in ("registered_state_equal", "prefix_equal",
                                    "changed_instruction", "other_success")), row["id"])
    audit = read("judge/post/逐项复核.csv")
    base = [r for r in audit if r["mode"] == "base"]
    check(len(audit) == 2196 and len(base) == 2016, "physical review count")
    outcomes = {r["path"]: bool(int(r["win"])) for r in rows}
    check(set(outcomes) == {r["rel"] for r in base}, "physical review coverage")
    for r in base:
        check(r["state_consistent"] == r["integration_consistent"] == "True", r["id"])
        check(r["actual_success"] == str(outcomes[r["rel"]]), r["id"])
    print("Verified 76 policy files, 252 layouts, 2016 runs and 240 paired C2 branches.")


if __name__ == "__main__":
    main()
