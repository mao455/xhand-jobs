"""Single-order controller for the simulated B workstation.

Observe -> red pick -> wait for first -> blue pick -> verify all -> done.
If closure fails, reopen and retreat. A retry requires new vision in source.
"""
import numpy as np

from motion import Motion, transit
from sensing import locate


def in_tray(points, tray):
    """Visible extent check. Actual stability and delivery are judged by the station."""
    p = np.asarray(points)
    if len(p) < 120:
        return False
    inside = (abs(p[:, :2] - tray[:2]) < np.array(tray[2:4])/2 + .001).all(axis=1)
    low = (p[:, 2] > tray[4]-.004) & (p[:, 2] < tray[4]+.029)
    return np.mean(inside & low) > .98


class Policy:
    streams = ('clouds',)

    def __init__(self):
        self.motion = Motion()
        self.sequence = None
        self.color = 'red'
        self.samples = []
        self.last = -1.
        self.observe_since = 0.
        self.tries = {'red': 0, 'blue': 0}
        self.errors = []
        self.confirmations = 0
        self.home_view = True
        self.finished = False

    def loaded(self):
        # Deflections on the stationary hand are a proxy for bilateral contact.
        # Use only the last five preload samples, after closing transients.
        gap = np.median(self.errors[-5:], axis=0)
        # Adjacent tools can redirect the thumb reaction to another joint.
        return np.linalg.norm(gap[:3]) > .003 and min(gap[3:]) > .002

    def step(self, o):
        cmd = np.asarray(o['cmd'], dtype=float)
        if self.finished:
            return cmd, 'done'
        if self.sequence is not None:
            action = next(self.sequence, None)
            if action is not None:
                u, phase = action
                if phase == 'preload':
                    self.errors.append((cmd - o['q'])[[7, 8, 9, 13, 15]])
                return u, self.color + '-' + phase
            self.sequence = None
            self.samples.clear()
            # Discard exposures made before the arm stopped moving.
            self.last = self.observe_since = o['t']

        name = 'blue' if o['events'].get('first') else 'red'
        if name != self.color:
            self.samples.clear()
            self.color = name
        if o['stamp'] <= self.last:
            return cmd, 'observe-' + name
        self.last = o['stamp']
        order = o['order']
        bins = order['bins']
        clouds = o['clouds']
        if name == 'blue' and self.tries[name]:
            ok = all(in_tray(clouds[c], bins[b]) for c, b in
                     [('blue', 'blue'), ('red', 'red'), ('green', 'source')])
            self.confirmations = self.confirmations + 1 if ok else 0
            if self.confirmations >= 3:
                self.finished = True
                return cmd, 'done'

        drawing = order['drawings'][order['colors'].index(name)]
        pose = locate(clouds[name], drawing, bins['source'])
        if pose is not None:
            self.samples.append(np.r_[*pose])
        attempt = self.tries[name]
        if len(self.samples) >= 3 and attempt < 3:
            v = np.median(self.samples, axis=0)
            self.errors.clear()
            self.home_view = False
            self.sequence = self.motion.pick(cmd.copy(), (v[:3], v[3]), bins[name],
                                             self.loaded, attempt)
            self.tries[name] += 1
        elif o['t'] - self.observe_since > 1.5:
            if self.home_view or attempt >= 3:
                return cmd, 'stop'
            # Recover an unobstructed view after retreat or a missed detection.
            self.home_view = True
            self.sequence = transit(cmd.copy(), self.motion.arm.home(), 'reinspect')
        return cmd, 'localize-' + name
