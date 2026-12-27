"""只在当前目录生成临时人工样本，调用命令行并重读交付文件。"""
import csv
from itertools import product
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np

import analyze


COLUMNS = "task,start,author,version,site,n,instance,unit,family,reuse,code,used,out".split(",")


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def write_plan(root, name, data):
    with (root/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(data)


def read_table(directory, table, **where):
    with (directory/(table + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]


def single(directory, table, **where):
    found = read_table(directory, table, **where)
    if len(found) != 1:
        raise AssertionError(f"{table} {where} 命中 {len(found)} 行")
    return found[0]


def serial_row(i, ok, n, wall, task):
    return dict(task=int(task), serial=i, cycle=i, cycles=n, success=ok, error="", steps=2,
                sim_s=0.8, policy_s=0.6, ipc_s=0.1, latemax=0.02, late=0, blocked=False,
                render_s=0.1, perception_s=0.2, wall_s=wall, peak_mm=14+i, mode="测试",
                stages={"抓取": i}, retry=0, first_complete_s=.6 if ok else None)


class Sample(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=".", prefix="analysis-fixture-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.results = self.root / "results"
        self.results.mkdir()
        self.exp = self.root / "experiment"
        self.exp.mkdir()
        self.plans = []

    def add(self, unit, states, version="P0", family="standard", wall=1, with_files=True,
            author="甲", start="R", task="1", site="A", instance=None, n=None, edits=None):
        n = n or len(states)
        name = f"artificial/case{len(self.plans)+1}"
        self.plans.append(dict(task=task, start=start, author=author, version=version, site=site,
                               n=str(n), instance=instance or "id"+unit, unit=unit, family=family,
                               reuse="0", code="code", used="used", out=name))
        path = self.exp/name
        path.mkdir(parents=True)
        if states is None:
            return path
        rows = []
        for i, ok in enumerate(states, 1):
            if ok is None:
                continue
            row = serial_row(i, ok, n, wall, task)
            row.update((edits or {}).get(i, {}))
            rows.append(row)
            if with_files:
                d = path/str(i)
                d.mkdir()
                dump(d/"result.json", dict(success=ok, task=int(task), serial=i))
                (d/"judge.jsonl").write_text('{"event":"人工测试"}\n', encoding="utf-8")
                np.savez_compressed(d/"trace.npz", state=np.zeros((2, 3)), final=np.zeros(3),
                                    phase=np.array(["a", "b"]), cmd=np.zeros(2),
                                    action=np.zeros((2, 3)), time=np.array([0., .1]))
        # 故意倒序，防止分析器按数组行号错配。
        dump(path/"receipt.json", dict(start=1234, wall=len(rows)*wall+.3, init=.3, count=len(rows),
                                       steps=2*len(rows), rows=rows[::-1]))
        return path

    def execute(self, *options, name=None, expected=0):
        write_plan(self.results, "planned.csv", self.plans)
        command = [sys.executable, "-B", str(Path(__file__).with_name("analyze.py")), str(self.results), str(self.exp), *options]
        output = self.results/"analysis_report"
        if name:
            output = self.root/name
            command += ["--output", str(output)]
        proc = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, expected, proc.stdout + proc.stderr)
        return output

    def test_pairs_and_separate_families(self):
        # 四种已知结果各一对，三个未知对，两个只排一侧的布局。
        for unit, a, b in [("1", True, False), ("2", False, True), ("3", True, True),
                           ("4", False, False), ("5", None, True), ("6", False, None),
                           ("7", None, None)]:
            self.add(unit, [a], wall=3)
            self.add(unit, [b], version="final", wall=1)
        self.add("8", [True])
        self.add("9", [False], version="final")
        self.add("1", [False], family="new")
        self.add("1", [True], family="new", version="final")
        write_plan(self.results, "planned_b.csv", self.plans[-2:])
        self.plans = self.plans[:-2]
        output = self.execute("--crc")
        p = single(output, "pairs", family="standard", endpoint="chain")
        self.assertEqual((p["a_version"], p["b_version"], p["shared"], p["paired"]),
                         ("P0", "final", "7", "4"))
        for k in ("a_win", "b_win", "both_pass", "both_fail", "a_unknown", "b_unknown",
                  "both_unknown", "a_unplanned", "b_unplanned"):
            self.assertEqual(p[k], "1", k)
        self.assertEqual(float(p["delta"]), 0)
        self.assertAlmostEqual(float(p["sd"]), math.sqrt(2/3))
        self.assertAlmostEqual(float(p["se"]), math.sqrt(1/6))
        self.assertAlmostEqual(float(p["missing_lo"]), -3/7)
        self.assertAlmostEqual(float(p["missing_hi"]), 1/7)
        self.assertEqual(single(output, "examples", pair=p["pair"], endpoint="chain",
                                outcome="a_win")["a_dir"], "artificial/case1/1")
        t = single(output, "paired_metrics", family="standard", endpoint="chain",
                   metric="wall_s_both_pass")
        self.assertEqual((t["n_values"], float(t["mean"]), t["sd"]), ("1", 2, ""))
        q = single(output, "pairs", family="new", endpoint="chain")
        self.assertEqual((q["paired"], q["b_win"], q["se"], q["delta"]), ("1", "1", "", "-1.0"))
        report = (output/"report.md").read_text(encoding="utf-8")
        self.assertIn("标准工件（standard）", report)
        self.assertIn("新工件（new）", report)
        self.assertIn("artificial/case1/1", report)
        self.assertEqual(len(read_table(output, "pairs")), 4)
        self.assertEqual({e["code"] for e in read_table(output, "issues")}, {"MISSING_ROW"})
        self.execute(expected=2)  # 既有输出不可覆盖。

    def test_chain_gaps_and_first_failure(self):
        samples = [[True]*5, [True, False, None, None, None], [True, True, None, None, None],
                   [True, None, False, True, True], [True]*5]
        for i, states in enumerate(samples):
            self.add(str(i), states, wall=2, edits={1: {"serial": 2}} if i == 4 else None)
            self.add(str(i), [True]*5, version="P1")
        o = self.execute("--all-layouts")
        s = single(o, "summary", version="P0", endpoint="chain")
        self.assertEqual([s[k] for k in ("layouts", "passed", "failed", "unknown", "no_failure",
                                        "first_2", "first_unknown")], ["5", "1", "2", "2", "1", "1", "3"])
        gap = single(o, "runs", unit="3", version="P0")
        self.assertEqual((gap["first_fail"], gap["observed_fail"], gap["chain"]), ("unknown", "3", "fail"))
        self.assertEqual(len(read_table(o, "issues", code="MISSING_TAIL")), 6)
        self.assertEqual(len(read_table(o, "issues", code="DUPLICATE_POSITION")), 1)
        self.assertEqual(single(o, "orders", run="r3", pos="5")["status"], "unknown")
        self.assertEqual((s["row_slots"], s["row_n"], s["row_unknown"]), ("25", "16", "9"))
        gap_pair = single(o, "examples", endpoint="chain", layout='["3"]')
        self.assertEqual(gap_pair["a_dir"], "artificial/case7/3")
        p = single(o, "pairs", endpoint="chain")
        self.assertEqual([p[k] for k in ("paired", "b_win", "both_pass", "a_unknown")],
                         ["3", "2", "1", "2"])
        self.assertEqual(single(o, "pairs", endpoint="order_2")["paired"], "3")
        self.assertEqual(len(read_table(o, "examples", endpoint="order_3")), 5)
        t = single(o, "metrics", version="P0", endpoint="chain", metric="wall_s")
        self.assertEqual((t["n_values"], float(t["mean"])), ("1", 10.0))
        self.assertEqual(single(o, "metrics", version="P0", endpoint="chain",
                                metric="receipt_wall")["n_values"], "5")
        self.assertEqual(float(single(o, "metrics", version="P0", endpoint="chain",
                                      metric="peak_mm")["maximum"]), 19.0)
        self.assertEqual(single(o, "metrics", version="P0", endpoint="chain",
                                metric="pass_fraction")["n_values"], "1")

    def test_evidence_and_faults(self):
        path = self.add("1", [True])
        dump(path/"1"/"result.json", {"success": False})
        self.add("2", [True], with_files=False)
        path = self.add("3", [True])
        (path/"1"/"judge.jsonl").write_text("{bad\n", encoding="utf-8")
        np.savez(path/"1"/"trace.npz", state=np.ones(1))
        path = self.add("4", [True])
        (path/"receipt.json").write_text("{", encoding="utf-8")
        self.add("5", None, n=1)
        self.add("6", [False], edits={1: {"error": "人工报错"}})
        self.add("7", [True], edits={1: {"error": "人工报错"}})
        self.add("8", [True], edits={1: {"task": 3}})
        self.add("9", [True], edits={1: {"steps": 0}})
        self.add("10", [True], edits={1: {"success": "false"}})
        self.add("11", [True], edits={1: {"wall_s": None}})
        self.add("12", [True], edits={1: {"serial": 8}})
        o = self.execute()
        s = single(o, "summary", endpoint="chain")
        self.assertEqual((s["passed"], s["failed"], s["unknown"]), ("3", "1", "8"))
        issues = {e["code"] for e in read_table(o, "issues")}
        for code in ("RESULT_DISAGREES", "MISSING_TRACE", "INVALID_TRACE", "INVALID_JUDGE",
                     "BAD_RECEIPT", "MISSING_RECEIPT", "ORPHAN_EVIDENCE", "ROW_ERROR",
                     "SUCCESS_WITH_ERROR", "TASK_MISMATCH", "ZERO_STEP_PASS", "NO_VERDICT",
                     "BAD_METRIC", "INVALID_POSITION"):
            self.assertIn(code, issues)
        strict = self.execute("--strict-evidence", name="strict")
        row = single(strict, "summary", endpoint="chain")
        self.assertEqual((row["passed"], row["failed"], row["unknown"]), ("1", "1", "10"))
        self.assertEqual(single(strict, "orders", run="r11")["judge_lines"], "1")

    def test_identity_collision_and_alternate_keys(self):
        self.add("u", [True], instance="A")
        self.add("u", [False], instance="B")
        self.add("u", [True], instance="A", version="P4")
        self.add("", [True], instance="C")
        self.add("v", [True], instance="D", version="extra")
        self.plans.append(dict(self.plans[0]))
        self.plans.append(dict(self.plans[-2], author="乙"))
        o = self.execute()
        s = single(o, "summary", endpoint="chain", version="P0")
        self.assertEqual((s["unkeyed"], s["ambiguous"], s["unknown"]), ("1", "1", "1"))
        p = single(o, "pairs", a_version="P0", b_version="P4", endpoint="chain")
        self.assertEqual((p["paired"], p["a_unknown"], p["delta"]), ("0", "1", ""))
        self.assertEqual(len(read_table(o, "issues", code="SHARED_OUT")), 2)
        self.assertEqual(len(read_table(o, "issues", code="REPEATED_PLAN")), 1)
        o = self.execute("--layout", "instance", name="by-instance")
        s = single(o, "summary", endpoint="chain", version="P0")
        self.assertEqual((s["layouts"], s["passed"], s["failed"]), ("3", "2", "1"))
        self.assertEqual(single(o, "pairs", a_version="P0", b_version="P4", endpoint="chain")["paired"], "1")

    def test_complete_arm_matrix(self):
        for i, v in enumerate(["P0", "P1", "P4", "final", "native", "extra"]):
            self.add("L", [True], version=v, task="4", family="甲类", site="AB"[i % 2],
                     start="GR"[i % 2], author=str(i), edits={1: {"serial": 9}})
        self.add("L", [True], task="2", family="甲类")
        self.add("L", [True]*5, task="4", family="甲类")
        self.add("L", [False], task="3", family="未定义")
        o = self.execute("--order-field", "cycle", "--new", "甲类")
        self.assertEqual(len(read_table(o, "summary", endpoint="chain")), 9)
        self.assertEqual(len(read_table(o, "pairs", endpoint="chain")), 15)
        self.assertTrue(all(p["both_pass"] == "1" for p in read_table(o, "pairs")))
        report = (o/"report.md").read_text(encoding="utf-8")
        self.assertIn("新工件（甲类）", report)
        self.assertIn("类别未知（未定义）", report)

    def test_plan_limits(self):
        self.add("1", [True])
        self.plans.append(dict(self.plans[0], out="../forbidden", unit="2"))
        self.plans.append(dict(self.plans[0], task="9", unit="3"))
        (self.results/"planned_bad.csv").write_text("task\n1\n", encoding="utf-8")
        o = self.execute(expected=1)
        self.assertTrue(json.loads((o/"manifest.json").read_text())["incomplete_plan"])
        self.assertEqual(len(read_table(o, "issues", code="BAD_HEADER")), 1)
        self.assertEqual(len(read_table(o, "issues", code="BAD_PLAN")), 1)
        self.assertEqual(len(read_table(o, "issues", code="BAD_OUT")), 1)
        s = single(o, "summary", endpoint="chain")
        self.assertEqual((s["passed"], s["unknown"]), ("1", "1"))
        self.assertIn("计划不完整", (o/"report.md").read_text(encoding="utf-8"))

    def test_corrupt_zip_member(self):
        path = self.add("a", [True])/"1"/"trace.npz"
        self.add("b", [True])
        with ZipFile(path) as z:
            offset = z.getinfo("state.npy").header_offset
        buf = bytearray(path.read_bytes())
        offset += 30 + sum(struct.unpack_from("<HH", buf, offset+26))
        buf[offset] |= 6  # 在自造文件内设置无效的 DEFLATE 块类型。
        path.write_bytes(buf)
        o = self.execute("--crc", "--strict-evidence")
        self.assertEqual(single(o, "issues", code="INVALID_TRACE")["run"], "r1")
        self.assertEqual(single(o, "runs", run="r1")["chain"], "unknown")
        self.assertEqual(single(o, "runs", run="r2")["chain"], "pass")

    def test_disjoint_layouts_and_no_receipts(self):
        self.add("a", None, n=5)
        self.add("b", None, n=5, version="extra")
        o = self.execute()
        self.assertEqual(len(read_table(o, "orders", status="unknown")), 10)
        self.assertEqual(len(read_table(o, "summary", known_rate="")), 12)
        p = single(o, "pairs", endpoint="chain")
        self.assertEqual([p[k] for k in ("shared", "paired", "a_unplanned", "b_unplanned",
                                        "delta", "se", "missing_lo")], ["0", "0", "1", "1", "", "", ""])


class Exhaustive(unittest.TestCase):
    states = ("pass", "fail", "unknown")

    @staticmethod
    def completions(states):
        # 仅作测试真值。枚举所有与已知单号相容的完整序列。
        return product(*[(True, False) if s == "unknown" else (s == "pass",) for s in states])

    def test_all_five_order_states(self):
        for states in product(self.states, repeat=5):
            r = analyze.Run("r1", "sample", {"n": "5"}, "u")
            r.orders = [analyze.Observation(status=s) for s in states]
            analyze.combine(r)
            positions = {str(p.index(False)+1) if False in p else "none"
                         for p in self.completions(states)}
            first = next(iter(positions)) if len(positions) == 1 else "unknown"
            chain = "pass" if positions == {"none"} else ("unknown" if "none" in positions else "fail")
            self.assertEqual((r.first, r.chain.status), (first, chain), states)

    def test_all_three_layout_pairs(self):
        def arm(states):
            slots = {}
            for i, s in enumerate(states):
                meta = dict(n="1", out="sample", instance=str(i))
                r = analyze.Run(str(i), "sample", meta, str(i))
                r.orders = [analyze.Observation(status=s)]
                slots[str(i)] = [r]
            return slots

        for cases in product(list(product(self.states, repeat=2)), repeat=3):
            a, b = zip(*cases)
            stats, _ = analyze.compare(arm(a), arm(b), 1, Mock(all_layouts=False))
            ds = [(sum(x)-sum(y))/3 for x, y in product(self.completions(a), self.completions(b))]
            self.assertEqual((stats["missing_lo"], stats["missing_hi"]), (min(ds), max(ds)), cases)
            known = [(x == "pass")-(y == "pass") for x, y in cases if "unknown" not in (x, y)]
            self.assertEqual(stats["paired"], len(known))
            self.assertEqual(stats["delta"], sum(known)/len(known) if known else None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
