"""C4 controller for the simulated xArm7 and right XHand."""
import json

import numpy as np

from motion import BASE, path


def grip(order):
    """Interpolate pad configurations by the compressed width of the row."""
    width = sum(part[0][1][0] for part in order["drawings"]) * 1000
    data = json.loads((BASE / "grip.json").read_text())
    lo, hi = (66, 69) if width <= 69 else (69, 72)
    t = np.clip((width - lo) / (hi - lo), 0., 1.)
    return [(1 - t) * np.asarray(a) + t * np.asarray(b)
            for a, b in zip(data[str(lo)], data[str(hi)])]


class Policy:
    streams = ()

    def __init__(self):
        self.plan = None

    def step(self, o):
        if self.plan is None:
            order = o["order"]
            self.plan = path(order, np.array(o["cmd"]), grip(order))
        return next(self.plan, (np.array(o["cmd"]), "done"))
