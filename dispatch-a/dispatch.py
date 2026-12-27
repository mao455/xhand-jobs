"""Assemble the single pre-action input. Cards must be in randomized slot order."""

from copy import deepcopy
from statistics import median

from rules import recovery, validate


def assemble(start, cards, histories=None, k=0, mode="normal"):
    if not __debug__:
        raise RuntimeError("Run without -O.")
    if k not in (0, 1, 3, 5) or mode not in ("normal", "empty", "shuffle"):
        raise ValueError("Invalid calibration budget or card variant")
    if histories is None:
        histories = [[] for _ in cards]
    if len(histories) != len(cards):
        raise ValueError("One independent history per card")
    candidates = []
    for i, history in enumerate(histories):
        c = deepcopy(cards[(i + 1) % len(cards)] if mode == "shuffle" else cards[i])
        if mode == "empty":
            c["requires"] = []
            c["recovery"] = dict.fromkeys(recovery, "unknown")
        cases = deepcopy(history[:k])
        if len(cases) != k:
            raise ValueError("Incomplete calibration prefix")
        c.update(
            slot=i,
            interface="bin_order.v1",
            goal="sort_then_clear",
            evidence=dict(
                n=k,
                first_ok=sum(b["first_ok"] for b in cases),
                full_ok=sum(b["full_ok"] for b in cases),
                median_elapsed_s=median(b["elapsed_s"] for b in cases) if k else None,
                cases=cases,
            ),
        )
        candidates.append(c)
    doc = dict(
        schema="cap.dispatch.v1",
        phase="before_first_action",
        mode="calibrated" if k else "card_only",
        calibration_k=k,
        candidates=candidates,
        **start,
    )
    validate(doc)
    return doc
