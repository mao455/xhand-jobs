#!./py
"""按计划和布局复核回执。运行方法见 README.md。"""
from __future__ import annotations

import argparse
import csv
import json
import lzma
import math
import statistics
import struct
import tokenize
import zipfile
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np


PLAN = "task start author version site n instance unit family reuse code used out".split()
DIM = ["task", "family", "n"]
ARM = ["author", "start", "version", "site"]
VERSIONS = ["P0", "P1", "P4", "final", "native", "extra"]
ALLOWED = {"task": list("1234"), "start": ["R", "G"], "version": VERSIONS,
           "site": ["A", "B"], "n": ["1", "5"]}
RECEIPT = "start wall init count steps".split()
ROW = ("task serial cycle cycles success error steps sim_s policy_s ipc_s latemax late "
       "blocked render_s perception_s wall_s peak_mm mode stages retry first_complete_s").split()
DURATIONS = "steps sim_s policy_s ipc_s render_s perception_s wall_s".split()
METRICS = DURATIONS + "latemax late blocked peak_mm retry first_complete_s".split()
TRACE = "state final phase cmd action time".split()
PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"
CHECK_ERRORS = (OSError, ValueError, TypeError, OverflowError, EOFError, RuntimeError,
                zipfile.BadZipFile, zlib.error, lzma.LZMAError, struct.error,
                SyntaxError, tokenize.TokenError)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def cell(value):
    if isinstance(value, (list, dict, tuple, bool)):
        return encode(value)
    return value


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value) and value >= 0:
                return value
        except OverflowError:
            pass
    return None


def index(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) < 10:
        return int(value)
    return None


def verdict(value):
    if isinstance(value, bool) or (type(value) is int and value in (0, 1)):
        return PASS if value else FAIL
    return UNKNOWN


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 含重复键")
    return obj


def read_json(path):
    with path.open(encoding="utf-8-sig") as f:
        return json.load(f, object_pairs_hook=unique_object)


def relative_out(raw):
    p = Path(raw)
    if p.is_absolute() or not p.parts or ".." in p.parts or "\x00" in raw:
        raise ValueError("out 须为实验根内的相对目录，不能含 ..")
    return p.as_posix()


def safe_file(root, rel):
    # out 已通过 relative_out。其余路径段只使用固定文件名和计划单号。
    p = root
    for part in Path(rel).parts:
        p = p / part
        if p.is_symlink():
            raise ValueError(f"拒绝符号链接 {part}")
    if not p.is_file():
        raise FileNotFoundError(rel)
    return p


class Table:
    def __init__(self, directory, name, keys):
        self.path = directory / (name + ".csv")
        self.keys = keys

    def __enter__(self):
        self.file = self.path.open("x", encoding="utf-8-sig", newline="")
        self.csv = csv.DictWriter(self.file, fieldnames=self.keys)
        self.csv.writeheader()
        return self

    def write(self, values):
        self.csv.writerow({k: cell(v) for k, v in values.items()})

    def __exit__(self, *exc):
        self.file.close()


@dataclass
class Observation:
    status: str = UNKNOWN
    reason: str = ""
    values: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    present: bool = False


@dataclass
class Run:
    key: str
    src: str
    meta: dict
    layout: str
    skip: str = ""
    receipt: dict = field(default_factory=dict)
    orders: list[Observation] = field(default_factory=list)
    chain: Observation = field(default_factory=Observation)
    first: str = UNKNOWN
    observed_failure: int | None = None

    @property
    def n(self):
        return int(self.meta["n"])

    @property
    def out(self):
        return self.meta["out"]

    def endpoint(self, pos):
        return self.orders[pos - 1] if pos else self.chain

    def example(self, pos):
        pos = pos or self.observed_failure or next(
            (i for i, o in enumerate(self.orders, 1) if o.status == UNKNOWN), self.n)
        return f"{self.out}/{pos}"


@dataclass
class Audit:
    issues: list = field(default_factory=list)

    def add(self, run, code, detail="", pos=None, path=""):
        self.issues.append(dict(run=run.key if run else "", source=run.src if run else "",
                                out=run.out if run else "", pos=pos, code=code,
                                path=path, detail=str(detail)))


def plans(root, names, layout_fields, audit):
    seen, runs = {}, []
    by_out = defaultdict(list)
    for name in names:
        try:
            path = safe_file(root, name)
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f, strict=True)
                keys = reader.fieldnames or []
                missing = sorted(set(PLAN) - set(keys))
                if missing or len(set(keys)) != len(keys):
                    audit.add(None, "BAD_HEADER", f"缺列 {missing} 或列名重复", path=name)
                    continue
                for data in reader:
                    src = f"{name}#{reader.line_num}"
                    meta = {k: (data.get(k) or "").strip() for k in PLAN}
                    parts = [meta[k] for k in layout_fields]
                    layout = encode(parts) if all(parts) else ""
                    r = Run(f"r{len(runs)+1}", src, meta, layout)
                    runs.append(r)
                    bad = [k for k, allowed in ALLOWED.items() if meta[k] not in allowed]
                    if None in data or any(data.get(k) is None for k in PLAN):
                        bad.append("列数")
                    if not meta["author"]:
                        bad.append("author")
                    if not meta["family"]:
                        bad.append("family")
                    if bad:
                        r.skip = "BAD_PLAN"
                        audit.add(r, r.skip, ",".join(bad))
                        continue
                    if not layout:
                        audit.add(r, "NO_LAYOUT", ",".join(layout_fields))
                    try:
                        meta["out"] = relative_out(meta["out"])
                    except ValueError as exc:
                        r.skip = "BAD_OUT"
                        audit.add(r, r.skip, exc)
                        continue
                    identity = tuple(meta[k] for k in PLAN)
                    if identity in seen:
                        r.skip = "REPEATED_PLAN"
                        audit.add(r, r.skip, f"同 {seen[identity]}")
                        continue
                    seen[identity] = r.key
                    by_out[r.out].append(r)
        except (csv.Error, UnicodeError) as exc:
            # 解析器可能已经交付部分行，不能把它们当作完整计划。
            raise ValueError(f"{name} 解析失败，停止出表。{exc}") from exc
        except (OSError, ValueError) as exc:
            audit.add(None, "UNREADABLE_PLAN", exc, path=name)
    for rows in by_out.values():
        if len(rows) > 1 and not verified_alias(rows):
            for r in rows:
                audit.add(r, "SHARED_OUT", "不同计划共用 out，归属未知")
                r.skip = "SHARED_OUT"
    return runs


def trace_headers(path, crc):
    """仅解析所需 NPY 头；即使是 object 数组也绝不读入 pickle。"""
    headers = {}
    with zipfile.ZipFile(path) as z:
        names = Counter(z.namelist())
        for key in TRACE:
            name = key + ".npy"
            if names[name] != 1:
                raise ValueError(f"{name} 数量为 {names[name]}")
            with z.open(name) as f:
                fmt = np.lib.format
                ver = fmt.read_magic(f)
                if ver == (1, 0):
                    shape, _, dtype = fmt.read_array_header_1_0(f)
                elif ver == (2, 0):
                    shape, _, dtype = fmt.read_array_header_2_0(f)
                else:
                    raise ValueError(f"不支持 NPY {ver}")
                if any(dim < 0 for dim in shape):
                    raise ValueError(f"{key} 维度非法")
                if not dtype.hasobject and (
                    f.tell() + math.prod(shape) * dtype.itemsize != z.getinfo(name).file_size
                ):
                    raise ValueError(f"{key} 数据长度与头不符")
                headers[key] = [shape, str(dtype)]
                if crc:
                    while f.read(1024 * 1024):
                        pass
    return headers


def judge_lines(path):
    count = 0
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    json.loads(line, object_pairs_hook=unique_object)
                except ValueError as exc:
                    raise ValueError(f"第 {i} 行。{exc}") from exc
                count += 1
    if not count:
        raise ValueError("没有裁判记录")
    return count


def evidence(r, pos, root, audit, args, obs):
    result = {}
    for kind, name in (("result", "result.json"), ("judge", "judge.jsonl"), ("trace", "trace.npz")):
        rel = f"{r.out}/{pos}/{name}"
        try:
            f = safe_file(root, rel)
            if kind == "trace":
                obs.evidence["arrays"] = trace_headers(f, args.crc)
            elif kind == "judge":
                obs.evidence["judge_lines"] = judge_lines(f)
            else:
                data = read_json(f)
                if not isinstance(data, dict) or not data:
                    raise ValueError("result 不是非空对象")
                result = data
                obs.evidence["result_success"] = data.get("success")
            obs.evidence[kind] = "ok"
        except CHECK_ERRORS as exc:
            state = "missing" if isinstance(exc, FileNotFoundError) else "invalid"
            obs.evidence[kind] = state
            # 缺行已经单独登记，无须再为同一缺单添加三条文件缺失。
            if obs.present or state != "missing":
                audit.add(r, f"{state}_{kind}".upper(), exc, pos, rel)
    if not obs.present and any(obs.evidence[k] == "ok" for k in ("trace", "judge", "result")):
        audit.add(r, "ORPHAN_EVIDENCE", "有单号资料，缺唯一回执行", pos, f"{r.out}/{pos}")
    return result


def task_id(v):
    return int(v[1]) if type(v)==str and v in ("J1","J2","J3","J4") else index(v)

def verified_alias(rows):
    # Validate all frozen files and the mapped run again before allowing shared outputs.
    if not hasattr(verified_alias,'checked'):
        from validate import verify
        verified_alias.checked=verify()
    return rows[0].out in verified_alias.checked and len({tuple(r.meta[k] for k in "task n site instance unit family code".split()) for r in rows})==1 and sum(r.meta["reuse"]=="False" for r in rows)==1

def inspect_row(r, pos, obs, result, audit, args):
    raw = obs.raw
    absent = sorted(set(ROW) - set(raw))
    if absent:
        audit.add(r, "MISSING_FIELDS", ",".join(absent), pos)
    bad_numbers = []
    for k in METRICS:
        v = raw.get(k)
        if k in ("retry", "blocked", "late") and isinstance(v, bool):
            v = int(v)
        numeric = number(v)
        if numeric is not None:
            obs.values[k] = numeric
        elif v is not None or k in DURATIONS:
            bad_numbers.append(k)
    if bad_numbers:
        audit.add(r, "BAD_METRIC", ",".join(bad_numbers), pos)
    status = verdict(raw.get("success"))
    reasons = []
    if status == UNKNOWN:
        reasons.append("NO_VERDICT")
    if task_id(raw.get("task")) != int(r.meta["task"]):
        reasons.append("TASK_MISMATCH")
        obs.values.clear()
    if raw.get("error") not in ("", None, False, 0, [], {}):
        audit.add(r, "ROW_ERROR", encode(raw["error"]), pos)
        if status == PASS:
            reasons.append("SUCCESS_WITH_ERROR")
    if status == PASS and obs.values.get("steps") == 0:
        reasons.append("ZERO_STEP_PASS")
    if "success" in result and verdict(result["success"]) != status:
        reasons.append("RESULT_DISAGREES")
    for k, expected in (("task", int(r.meta["task"])), (args.order_field, pos)):
        if k in result and (task_id(result[k]) if k=="task" else index(result[k])) != expected:
            reasons.append("RESULT_ID_MISMATCH")
            break
    if args.strict_evidence and any(obs.evidence[k] != "ok" for k in ("trace", "judge", "result")):
        reasons.append("EVIDENCE_REQUIRED")
    for reason in reasons:
        audit.add(r, reason, pos=pos, path=f"{r.out}/{pos}")
    obs.reason = ",".join(reasons)
    obs.status = UNKNOWN if reasons else status


def combine(r):
    states = [o.status for o in r.orders]
    if FAIL in states:
        r.chain.status = FAIL
        r.observed_failure = states.index(FAIL) + 1
        if UNKNOWN not in states[:r.observed_failure - 1]:
            r.first = str(r.observed_failure)
    elif UNKNOWN not in states:
        r.chain.status = PASS
        r.first = "none"
    if UNKNOWN not in states:
        r.chain.values["pass_fraction"] = states.count(PASS) / r.n
    for k in METRICS:
        if k == "first_complete_s":
            continue
        if all(k in o.values for o in r.orders):
            reduce_metric = max if k in ("latemax", "peak_mm") else sum
            r.chain.values[k] = reduce_metric(o.values[k] for o in r.orders)
    for k in ("wall", "init"):
        v = number(r.receipt.get(k))
        if v is not None:
            r.chain.values["receipt_" + k] = v


def load_run(r, root, audit, args):
    path = f"{r.out}/receipt.json"
    rows = []
    problem = r.skip
    if not problem:
        try:
            data = read_json(safe_file(root, path))
            if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
                raise ValueError("回执须含 rows 数组")
            r.receipt = {k: data.get(k) for k in RECEIPT}
            rows = data["rows"]
            missing = sorted(set(RECEIPT) - set(data))
            if missing:
                audit.add(r, "RECEIPT_FIELDS", ",".join(missing), path=path)
            if index(data.get("count")) != len(rows):
                audit.add(r, "COUNT_DIFFERS", f"count={data.get('count')}，rows={len(rows)}", path=path)
            if number(data.get("wall")) is None:
                audit.add(r, "BAD_RECEIPT_WALL", path=path)
        except CHECK_ERRORS as exc:
            problem = "MISSING_RECEIPT" if isinstance(exc, FileNotFoundError) else "BAD_RECEIPT"
            audit.add(r, problem, exc, path=path)
    grouped = defaultdict(list)
    for j, raw in enumerate(rows):
        i = index(raw.get(args.order_field)) if isinstance(raw, dict) else None
        if i is None or not 1 <= i <= r.n:
            audit.add(r, "INVALID_POSITION", f"rows[{j}] 的 {args.order_field} 非法", path=path)
        else:
            grouped[i].append(raw)
    last = max(grouped, default=0)
    for pos in range(1, r.n + 1):
        found = grouped.get(pos, [])
        obs = Observation()
        r.orders.append(obs)
        if len(found) == 1:
            obs.present, obs.raw = True, found[0]
        else:
            if problem:
                obs.reason = problem
            elif found:
                obs.reason = "DUPLICATE_POSITION"
            elif last and pos > last:
                obs.reason = "MISSING_TAIL"
            else:
                obs.reason = "MISSING_ROW"
            if not problem:
                audit.add(r, obs.reason, f"匹配行数 {len(found)}", pos, path)
        if not r.skip:
            result = evidence(r, pos, root, audit, args, obs)
            if obs.present:
                inspect_row(r, pos, obs, result, audit, args)
    combine(r)
    if "steps" in r.chain.values and r.chain.values["steps"] != r.receipt.get("steps"):
        audit.add(r, "STEPS_DIFFER", "回执总步数与各单求和不同", path=path)


def unit_groups(runs, audit):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in runs:
        if r.skip in ("BAD_PLAN", "REPEATED_PLAN"):
            continue
        dim = tuple(r.meta[k] for k in DIM)
        arm = tuple(r.meta[k] for k in ARM)
        groups[dim][arm][r.layout].append(r)
    for arms in groups.values():
        for slots in arms.values():
            for layout, group in slots.items():
                if layout and len(group) > 1:
                    for r in group:
                        audit.add(r, "AMBIGUOUS_LAYOUT", f"同组同布局有 {len(group)} 条计划")
    return groups


def details(directory, runs, audit):
    run_keys = ["run", "source", *PLAN, "layout", "skip", "row_n", PASS, FAIL, UNKNOWN,
                "chain", "first_fail", "observed_fail", "issues"] + ["receipt_" + k for k in RECEIPT]
    order_keys = ["run", "dir", "pos", "present", "status", "reason", *ROW, "result",
                  "result_success", "judge", "judge_lines", "trace", "arrays"]
    issues = Counter(x["run"] for x in audit.issues)
    with Table(directory, "runs", run_keys) as rt, Table(directory, "orders", order_keys) as ot:
        for r in runs:
            count = Counter(o.status for o in r.orders)
            rt.write(dict(run=r.key, source=r.src, **r.meta, layout=r.layout, skip=r.skip,
                          row_n=sum(o.present for o in r.orders),
                          **{k: count[k] for k in (PASS, FAIL, UNKNOWN)},
                          chain=r.chain.status, first_fail=r.first, observed_fail=r.observed_failure,
                          issues=issues[r.key], **{"receipt_" + k: v for k, v in r.receipt.items()}))
            for i, o in enumerate(r.orders, 1):
                ot.write(dict(run=r.key, dir=f"{r.out}/{i}", pos=i, present=o.present,
                              status=o.status, reason=o.reason, **{k: o.raw.get(k) for k in ROW},
                              **o.evidence))
    with Table(directory, "issues", ["run", "source", "out", "pos", "code", "path", "detail"]) as log:
        for item in audit.issues:
            log.write(item)


def ratio(a, b):
    return a / b if b else None


def variation(values):
    n = len(values)
    sd = statistics.stdev(values) if n >= 2 else None
    return dict(mean=statistics.fmean(values) if n else None, sd=sd,
                se=sd / math.sqrt(n) if n >= 2 else None)


def endpoint(pos):
    return f"order_{pos}" if pos else "chain"


def metrics(pos):
    if pos:
        return METRICS
    return [k for k in METRICS if k != "first_complete_s"] + [
        "receipt_wall", "receipt_init", "pass_fraction"]


def summarize(slots, pos, n_orders):
    unique = [v[0] for k, v in slots.items() if k and len(v) == 1]
    planned = len(slots) - ("" in slots)
    ambiguous = planned - len(unique)
    obs = [r.endpoint(pos) for r in unique]
    good = sum(o.status == PASS for o in obs)
    bad = sum(o.status == FAIL for o in obs)
    slots_obs = obs if pos else [o for r in unique for o in r.orders]
    expected = planned if pos else planned*n_orders
    row_pass = sum(o.status == PASS for o in slots_obs)
    row_fail = sum(o.status == FAIL for o in slots_obs)
    first = Counter(r.first for r in unique)
    first[UNKNOWN] += ambiguous
    summary = dict(plans=sum(map(len, slots.values())), layouts=planned,
                   unkeyed=len(slots.get("", [])), ambiguous=ambiguous, passed=good, failed=bad,
                   unknown=planned-good-bad, known_rate=ratio(good, good+bad),
                   min_rate=ratio(good, planned), max_rate=ratio(planned-bad, planned),
                   row_slots=expected, row_n=sum(o.present for o in slots_obs),
                   row_pass=row_pass, row_fail=row_fail, row_unknown=expected-row_pass-row_fail,
                   row_known_rate=ratio(row_pass, row_pass+row_fail),
                   row_error=sum(bool(o.raw.get("error")) for o in slots_obs))
    if not pos:
        summary.update(first_unknown=first[UNKNOWN], no_failure=first["none"],
                       **{f"first_{i}": first[str(i)] for i in range(1, n_orders+1)})
    stats = {}
    for k in metrics(pos):
        values = sorted(o.values[k] for o in obs if k in o.values)
        n = len(values)
        stats[k] = dict(metric=k, n_values=n, **variation(values),
                        median=statistics.median(values) if n else None,
                        p95=values[math.ceil(.95*n)-1] if n else None,
                        maximum=values[-1] if n else None, total=sum(values) if n else None)
    return summary, stats


OUTCOMES = ("a_win", "b_win", "both_pass", "both_fail", "a_unknown", "b_unknown",
            "both_unknown", "a_unplanned", "b_unplanned")


def side(slot, pos):
    if slot is None:
        return "unplanned", None
    if len(slot) != 1:
        return UNKNOWN, None
    r = slot[0]
    return r.endpoint(pos).status, r


def outcome(a, b):
    for i, value in enumerate((a, b)):
        if value == "unplanned":
            return ("a_unplanned", "b_unplanned")[i]
    if a == b:
        return "both_" + a
    if UNKNOWN in (a, b):
        return "a_unknown" if a == UNKNOWN else "b_unknown"
    return "a_win" if a == PASS else "b_win"


def example_fields(prefix, slot, status, run, pos):
    return {prefix+"_status": status,
            prefix+"_runs": ",".join(r.key for r in slot or []),
            prefix+"_dir": run.example(pos) if run else ""}


def compare(left, right, pos, example_writer):
    counts = Counter()
    changes = []
    possible_lo = possible_hi = different_instance = 0
    nums = {k: ([], []) for k in [*metrics(pos), "wall_s_both_pass"]}
    for key in sorted((left.keys() | right.keys()) - {""}):
        sa, sb = left.get(key), right.get(key)
        a, ra = side(sa, pos)
        b, rb = side(sb, pos)
        label = outcome(a, b)
        counts[label] += 1
        if counts[label] == 1 or example_writer.all_layouts:
            example_writer(dict(layout=key, outcome=label,
                                **example_fields("a", sa, a, ra, pos),
                                **example_fields("b", sb, b, rb, pos)))
        if "unplanned" in (a, b):
            continue
        possible_lo += (a == PASS) - (b != FAIL)
        possible_hi += (a != FAIL) - (b == PASS)
        if UNKNOWN not in (a, b):
            changes.append(int(a == PASS) - int(b == PASS))
        if ra and rb:
            different_instance += ra.meta["instance"] != rb.meta["instance"]
            x, y = ra.endpoint(pos).values, rb.endpoint(pos).values
            for k, (u, v) in nums.items():
                key_metric = k
                if k == "wall_s_both_pass":
                    if a != PASS or b != PASS:
                        continue
                    key_metric = "wall_s"
                if key_metric in x and key_metric in y:
                    u.append(x[key_metric])
                    v.append(y[key_metric])

    n = len(changes)
    shared = n + sum(counts[k] for k in ("a_unknown", "b_unknown", "both_unknown"))
    delta = variation(changes)
    # 对独立布局上范围为 [-1, 1] 的配对差应用双侧 Hoeffding 界。
    radius = math.sqrt(2 * math.log(40) / n) if n else None
    paired = dict(shared=shared, paired=n, different_instance=different_instance,
                  **{k: counts[k] for k in OUTCOMES},
                  a_rate=ratio(counts["both_pass"] + counts["a_win"], n),
                  b_rate=ratio(counts["both_pass"] + counts["b_win"], n),
                  delta=delta["mean"], sd=delta["sd"], se=delta["se"],
                  lower95=max(-1, delta["mean"]-radius) if n else None,
                  upper95=min(1, delta["mean"]+radius) if n else None,
                  missing_lo=ratio(possible_lo, shared), missing_hi=ratio(possible_hi, shared))
    numeric = []
    for k, (u, v) in nums.items():
        diff = [a-b for a, b in zip(u, v)]
        numeric.append(dict(metric=k, n_values=len(u),
                            a_mean=statistics.fmean(u) if u else None,
                            b_mean=statistics.fmean(v) if v else None,
                            **variation(diff), median=statistics.median(diff) if u else None))
    return paired, numeric


class Examples:
    def __init__(self, table, ids, all_layouts):
        self.table = table
        self.ids = ids
        self.all_layouts = all_layouts
        self.examples = {}

    def __call__(self, row):
        self.table.write({**self.ids, **row})
        self.examples.setdefault(row["outcome"], row)


SUMMARY_COLS = ["plans", "layouts", "unkeyed", "ambiguous", "passed", "failed", "unknown",
                "known_rate", "min_rate", "max_rate", "row_slots", "row_n", "row_pass", "row_fail",
                "row_unknown", "row_known_rate", "row_error",
                "no_failure", "first_unknown"] + [f"first_{i}" for i in range(1, 6)]
PAIR_COLS = ["shared", "paired", "different_instance", *OUTCOMES, "a_rate", "b_rate",
             "delta", "sd", "se", "lower95", "upper95", "missing_lo", "missing_hi"]
PAIR_ID = ["pair", *DIM, "endpoint", "a", "b"]
PAIR_KEYS = PAIR_ID + [s + "_" + k for s in ("a", "b") for k in ARM]
GROUP_KEYS = [*DIM, "arm", *ARM, "endpoint"]


def fmt(x, percent=False):
    if x is None:
        return "未知"
    return f"{x:.1%}" if percent else f"{x:.4g}"


def pct(x):
    return fmt(x, True)


def show(value):
    return (str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("|", "&#124;").replace("\n", " ").replace("\r", " "))


def table_header(stream, fields):
    stream.write("\n| " + " | ".join(fields) + " |\n|" + "---|" * len(fields) + "\n")


def line(stream, *values):
    stream.write("| " + " | ".join(show(v) for v in values) + " |\n")


def family_name(family, args):
    if family in args.standard:
        return "标准工件"
    if family in args.new:
        return "新工件"
    return {"standard": "标准工件", "std": "标准工件", "标准": "标准工件",
            "标准工件": "标准工件", "new": "新工件", "新": "新工件",
            "新工件": "新工件"}.get(family.casefold(), "类别未知")


def write_intro(f, args, names, runs, audit, incomplete):
    valid = [r for r in runs if r.orders]
    chains = Counter(r.chain.status for r in valid)
    counts = Counter(e["code"] for e in audit.issues)
    f.write("# 工单结果独立复核\n\n")
    if incomplete:
        f.write("**计划不完整。** 部分计划不可用或没有有效计划，覆盖范围和总体结论未知。\n\n")
    f.write(f"计划来源为 {show('、'.join(names))}。共读取 {len(runs)} 行，"
            f"其中 {len(valid)} 条计划进入明细。按计划计，整链通过 {chains[PASS]}，"
            f"失败 {chains[FAIL]}，未知 {chains[UNKNOWN]}。下表按布局去重，"
            "缺键计划只保留明细，同组同布局多条计划计为一个未知布局。\n\n")
    f.write(f"按工单、原始 family 和计划长度分层，布局键为 {show(args.layout)}，"
            f"用回执的 {args.order_field} 对齐单号。各层只比较计划中出现的作者、起点、版本、站点组合。"
            "不同站点间的配对要求布局键在两站含义相同。实例号差异见 pairs.csv 的 different_instance，"
            "无法确认布局等价时，跨实例比较应保留为未知。\n\n")
    f.write("统计以回执明示结果为准。")
    f.write("三份单号资料均须通过结构校验。\n\n" if args.strict_evidence else
            "单号资料缺失单独报异常，明示回执仍计入。可用 --strict-evidence 收紧条件。\n\n")
    f.write("整链须全部明确通过。任一已知失败即判链失败，前缀有未知时不能确定首败位置。"
            "缺尾原因未知。通过率的分母仅含已知结果。范围把未知布局分别作全失败和全通过处理。"
            "耗时只统计有数值的记录，整链 wall_s 要求每单都有该值，receipt_wall 包含中断运行。"
            "轨迹与裁判文件仅作结构检查，物理真值、失败原因与实际布局等价性未经独立证实。\n\n")
    f.write("配对以表中左组 a 减右组 b 为方向。有效对必须同布局且双方结论已知。"
            "四格依次为左独胜、右独胜、都过、都失败。共同计划中其余布局为未知对。"
            "独胜差除以有效对数得到通过率差。SE 为布局差的样本标准差除以有效对数的平方根，"
            "不足两对时未知。95% 界假设布局独立，按 Hoeffding 公式保守估计单项均值范围，"
            "未校正多重比较。缺失范围给出共同计划上未知结论取所有可能值时的差值界限。"
            "SE 为零仅表示样本中未见差值波动。同一布局的多单共享初始条件，"
            "不能视作独立样本。小样本、非随机缺失或跨站混杂均限制解释。\n\n")
    f.write("## 异常与覆盖\n")
    if counts:
        table_header(f, ["异常代码", "记录数", "首例计划或文件"])
        for code, n in counts.most_common():
            e = next(item for item in audit.issues if item["code"] == code)
            line(f, code, n, e["out"] or e["path"] or e["source"])
    else:
        f.write("\n未发现已检查类型的异常。\n")
    f.write("\n具体原因与文件位置见 issues.csv。runs.csv 和 orders.csv 保留计划与单号证据索引。"
            "summary.csv 和 metrics.csv 给出各组分单及整链统计。pairs.csv 和 paired_metrics.csv"
            " 对应二元结论及数值配对，examples.csv 列出各类配对的样例路径。\n")


def write_stratum(f, dims, arms, comparisons, examples, args):
    n = int(dims["n"])
    family = dims["family"]
    f.write(f"\n## {family_name(family, args)}（{show(family)}） · 工单 {dims['task']} · {n} 单\n")
    table_header(f, ["组", "作者", "起点", "版本", "站点", "布局", "缺键计划", "歧义布局",
                     "整链过/败/未知", "已知通过率", "范围", "各单过/败/未知"])
    for tag, (arm, results) in arms.items():
        chain = results[0][0]
        def counts(pos):
            s = results[pos][0]
            return f"{s['passed']}/{s['failed']}/{s['unknown']}"
        line(f, tag, *arm, chain["layouts"], chain["unkeyed"], chain["ambiguous"], counts(0),
             pct(chain["known_rate"]), f"{pct(chain['min_rate'])} 至 {pct(chain['max_rate'])}",
             "、".join(counts(i) for i in range(1, n+1)))
    table_header(f, ["组", "首败计数（依单号）", "首败未知", "全过", "唯一行/计划单", "单过/败/未知", "带错误行",
                     "整链 wall_s 均值/样本", "整链 wall_s P95", "回执 wall 均值/样本", "策略秒均值/样本"])
    for tag, (_, results) in arms.items():
        s, m = results[0]
        def mean_sample(key):
            return f"{fmt(m[key]['mean'])}/{m[key]['n_values']}"
        line(f, tag, "、".join(str(s[f"first_{i}"]) for i in range(1, n+1)), s["first_unknown"],
             s["no_failure"], f"{s['row_n']}/{s['row_slots']}",
             f"{s['row_pass']}/{s['row_fail']}/{s['row_unknown']}", s["row_error"], mean_sample("wall_s"),
             fmt(m["wall_s"]["p95"]), mean_sample("receipt_wall"), mean_sample("policy_s"))
    if not comparisons:
        f.write("\n本层只有一个计划组，组间差异未知。\n")
        return
    f.write("\n### 整链配对\n")
    table_header(f, ["编号", "左/右", "有效/共同", "左/右未排", "实例号不同", "四格",
                     "左/右通过率", "差", "SE", "95% 界", "缺失范围", "双方过关耗时差秒/对数"])
    for ids, results in comparisons:
        s, t = results[0]
        line(f, ids["pair"], f"{ids['a']}/{ids['b']}", f"{s['paired']}/{s['shared']}",
             f"{s['a_unplanned']}/{s['b_unplanned']}", s["different_instance"],
             "/".join(str(s[k]) for k in OUTCOMES[:4]), f"{pct(s['a_rate'])}/{pct(s['b_rate'])}",
             pct(s["delta"]), pct(s["se"]), f"{pct(s['lower95'])} 至 {pct(s['upper95'])}",
             f"{pct(s['missing_lo'])} 至 {pct(s['missing_hi'])}", f"{fmt(t['mean'])}/{t['n_values']}")
    no_data = sum(not results[0][0]["paired"] for _, results in comparisons)
    one = sum(results[0][0]["paired"] == 1 for _, results in comparisons)
    excludes_zero = sum(s["lower95"] > 0 or s["upper95"] < 0 for _, results in comparisons
                        for s, _ in results[:1] if s["paired"])
    f.write(f"\n本层共 {len(comparisons)} 组比较，{no_data} 组无有效整链配对，"
            f"{one} 组仅一对，{excludes_zero} 组的单项 95% 界不含零。"
            "上述比较可能共享布局，不能累加对数。\n")
    if examples:
        f.write("\n### 整链样例\n\n路径相对实验根目录。失败方列出最早观察到失败的单号，"
                "通过方列出末单。其他配对及未知项详见 examples.csv。\n")
        table_header(f, ["类别", "编号", "布局", "左方目录", "右方目录"])
        for key, name in zip(OUTCOMES[:4], ("左独胜", "右独胜", "都过", "都失败")):
            if key in examples:
                pair, e = examples[key]
                line(f, name, pair, e["layout"], e["a_dir"], e["b_dir"])
    if n > 1:
        f.write("\n### 连续各单配对\n\n每格按顺序列出四格计数、有效对数、通过率差和 SE。\n")
        table_header(f, ["编号"] + [f"第 {i} 单" for i in range(1, n+1)])
        for ids, results in comparisons:
            cells = []
            for s, _ in results[1:]:
                c = "/".join(str(s[k]) for k in OUTCOMES[:4])
                cells.append(f"{c} · {s['paired']} · {pct(s['delta'])} · {pct(s['se'])}")
            line(f, ids["pair"], *cells)


def matrices(directory, groups, args, report):
    with (
        Table(directory, "summary", GROUP_KEYS + SUMMARY_COLS) as summary,
        Table(directory, "metrics", GROUP_KEYS + [
            "metric", "n_values", "mean", "sd", "se", "median", "p95", "maximum", "total"]) as stats,
        Table(directory, "pairs", PAIR_KEYS + PAIR_COLS) as pairs,
        Table(directory, "paired_metrics", PAIR_KEYS + [
            "metric", "n_values", "a_mean", "b_mean", "mean", "sd", "se", "median"]) as times,
        Table(directory, "examples", PAIR_ID + [
            "layout", "outcome", "a_status", "a_runs", "a_dir", "b_status", "b_runs", "b_dir"]) as examples,
    ):
        arm_number = pair_number = 0
        for dim in sorted(groups, key=lambda d: (d[1], d[0], d[2])):
            dims = dict(zip(DIM, dim))
            positions = range(int(dims["n"])+1)
            arms = groups[dim]
            group_results, pair_results, samples = {}, [], {}
            for arm in sorted(arms, key=lambda v: (v[0], v[1], VERSIONS.index(v[2]), v[3])):
                arm_number += 1
                tag = f"g{arm_number}"
                results = []
                for pos in positions:
                    ids = dict(**dims, arm=tag, **dict(zip(ARM, arm)), endpoint=endpoint(pos))
                    s, m = summarize(arms[arm], pos, int(dims["n"]))
                    results.append((s, m))
                    summary.write({**ids, **s})
                    for item in m.values():
                        stats.write({**ids, **item})
                group_results[tag] = (arm, results)
            for a, b in combinations(group_results, 2):
                pair_number += 1
                aa, bb = group_results[a][0], group_results[b][0]
                base = dict(pair=f"p{pair_number}", **dims, a=a, b=b)
                labels = {side + "_" + k: v for side, arm in (("a", aa), ("b", bb))
                          for k, v in zip(ARM, arm)}
                results = []
                for pos in positions:
                    ids = dict(**base, endpoint=endpoint(pos))
                    example_writer = Examples(examples, ids, args.all_layouts)
                    s, numeric = compare(arms[aa], arms[bb], pos, example_writer)
                    if not pos:
                        for k in OUTCOMES[:4]:
                            if k in example_writer.examples:
                                samples.setdefault(k, (ids["pair"], example_writer.examples[k]))
                    pairs.write({**ids, **labels, **s})
                    for item in numeric:
                        times.write({**ids, **labels, **item})
                    results.append((s, next(t for t in numeric if t["metric"] == "wall_s_both_pass")))
                pair_results.append((base, results))
            write_stratum(report, dims, group_results, pair_results, samples, args)


def analyze(args):
    if not args.experiment.is_dir():
        raise ValueError("实验根目录不存在或不可用")
    names = sorted(p.name for p in args.results.glob("planned*.csv"))
    if not names:
        raise ValueError("结果根目录下没有 planned*.csv")
    directory = args.output or args.results / "analysis_report"
    if directory.exists():
        raise ValueError("输出目录已存在，指定 --output 写入新目录")
    audit = Audit()
    runs = plans(args.results, names, args.layout.split(","), audit)
    groups = unit_groups(runs, audit)
    for run in runs:
        if run.skip not in ("REPEATED_PLAN", "BAD_PLAN"):
            load_run(run, args.experiment, audit, args)
    directory.mkdir(parents=True, exist_ok=False)
    details(directory, runs, audit)
    incomplete = not groups or any(x["code"] in ("BAD_HEADER", "UNREADABLE_PLAN", "BAD_PLAN", "BAD_OUT")
                                   for x in audit.issues)
    with (directory/"report.md").open("x", encoding="utf-8") as f:
        write_intro(f, args, names, runs, audit, incomplete)
        if not groups:
            f.write("\n没有可用的计划组，所有比较未知。\n")
        matrices(directory, groups, args, f)
    manifest = dict(results=str(args.results), experiment=str(args.experiment), plans=names,
                    layout=args.layout, order_field=args.order_field, standard=args.standard,
                    new=args.new, crc=args.crc, strict_evidence=args.strict_evidence,
                    all_layouts=args.all_layouts, plan_rows=len(runs), issues=len(audit.issues),
                    incomplete_plan=incomplete)
    with (directory/"manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"已写入 {directory}，计划 {len(runs)} 行，异常 {len(audit.issues)} 条。")
    if incomplete:
        print("计划不完整，不能据此作完整比较。详见 issues.csv。")
        return 1
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, help="含 planned*.csv 的结果根目录")
    p.add_argument("experiment", type=Path, help="解析相对 out 的实验根目录")
    p.add_argument("--output", type=Path, help="新的输出目录，默认在结果根内创建 analysis_report")
    p.add_argument("--layout", choices=("unit", "instance", "unit,instance", "instance,unit"),
                   metavar="KEY", default="unit", help="布局配对键，默认 unit，可选 instance 或 unit,instance")
    p.add_argument("--order-field", choices=("serial", "cycle"), default="serial",
                   help="从 1 起的单号字段，默认 serial")
    p.add_argument("--standard", action="append", default=[], metavar="FAMILY", help="标注标准工件的原始 family")
    p.add_argument("--new", action="append", default=[], metavar="FAMILY", help="标注新工件的原始 family")
    p.add_argument("--strict-evidence", action="store_true", help="缺任一单号资料或结构异常时该单未知")
    p.add_argument("--crc", action="store_true", help="流式读取六个数组，校验 ZIP 数据完整性")
    p.add_argument("--all-layouts", action="store_true", help="examples.csv 输出所有配对布局")
    args = p.parse_args()
    if set(args.standard) & set(args.new):
        p.error("同一个 family 不能同时标为标准工件和新工件")
    try:
        return analyze(args)
    except (OSError, ValueError, csv.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
