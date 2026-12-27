"""Sequential red and blue delivery for workstation B."""
import numpy as np

from locate import locate
from motion import IK, execute, preset


def in_source(pose, tray):
    if pose is None:
        return False
    p, _ = pose
    return (abs(p[0]-tray[0]) < tray[2]/2 and abs(p[1]-tray[1]) < tray[3]/2
            and tray[4]+.009 <= p[2] <= tray[4]+.042)


class Policy:
    streams = ('rgb', 'ideal')

    def __init__(self):
        self.ik = IK()
        self.hand = preset()
        self.plan = None
        self.attempts = {'red': 0, 'blue': 0}
        self.initial_blue = None
        self.finished = False
        self.check_at = 0.

    def step(self, o):
        if self.finished:
            return o['cmd'], 'done'
        if o['stamp'] < self.check_at:
            return o['cmd'], 'observe'
        if self.plan is None:
            # Read the business acknowledgement after releasing and retracting.
            color = 'blue' if o['events']['first'] else 'red'
            bins = o['order']['bins']
            if self.initial_blue is None and color == 'red':
                self.initial_blue = locate(o, 'blue')
            pose = locate(o, color)
            if color == 'blue' and self.attempts[color] == 0 and pose is None:
                pose = self.initial_blue
            if not in_source(pose, bins['source']):
                if color == 'blue' and self.attempts[color] > 0:
                    self.finished = True
                    return o['cmd'], 'done'
                self.check_at = o['t'] + .10
                return o['cmd'], 'wait_' + color
            # A missed pickup can be retried if the tool is still in the tray.
            if self.attempts[color] >= 3 or o['t'] > 86.:
                return o['cmd'], 'stop'
            self.color = color
            self.attempts[color] += 1
            self.plan = execute(self.ik, o['cmd'].copy(), pose, bins[color][:2], self.hand)
            print(color, self.attempts[color], pose, flush=True)
        try:
            cmd, phase = next(self.plan)
            return cmd, self.color + '_' + phase
        except StopIteration:
            self.plan = None
            self.check_at = o['t']
            return o['cmd'], 'settle'
