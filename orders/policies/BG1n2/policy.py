"""Order B. Observe -> pick red -> first event -> pick blue -> inspect -> done.

A failed lift returns to observation above the tray. The same colour is
retried only while it is still in the source. Each instance serves one order.
"""
from collections import deque
import numpy as np

from fingers import joint_path, transfer
from locate import locate, visible_in
from robot import Robot


class Policy:
    streams = ('clouds',)

    def __init__(self):
        self.robot = Robot()
        self.plan = deque()
        self.color = 'red'
        self.attempts = {'red': 0, 'blue': 0}
        self.stage = ''
        self.last_stamp = -1.
        self.clear_since = None
        self.confirmations = 0
        self.finished = False

    def _dispatch(self, o):
        cmd, stage = self.plan.popleft()
        if stage == 'carry' and self.stage == 'check':
            # A freely closing hand tracks its command almost exactly. If
            # the target is also still low, open and reobserve at lift height.
            bias = np.asarray(o['cmd']) - o['q']
            free = abs(bias[8]) + abs(bias[13]) + abs(bias[15]) < .008
            cloud = o['clouds'][self.color]
            low = len(cloud) > 80 and np.median(cloud[:, 2]) < .065
            if free and low:
                opened = self.plan[-1][0].copy()
                opened[:7] = cmd[:7]
                self.plan.clear()
                self.plan.extend((u, 'reopen') for u in joint_path(cmd, opened, 18))
                self.plan.extend((opened, 'clear') for _ in range(18))
                cmd, stage = self.plan.popleft()
        self.stage = stage
        return cmd, self.color + '_' + stage

    def step(self, o):
        if self.plan:
            return self._dispatch(o)
        cmd = np.array(o['cmd'], dtype=float)
        if self.finished:
            return cmd, 'done'
        if self.clear_since is None:
            self.clear_since = o['t']
        elapsed = o['t'] - self.clear_since
        if o['events'].get('first', False):
            self.color = 'blue'
        color = self.color
        order = o['order']
        bins = order['bins']
        clouds = o['clouds']
        src = bins['source']

        # No decision on stale imagery. Both planning points follow a dwell.
        if o['stamp'] <= self.last_stamp:
            return cmd, 'observe_' + color
        self.last_stamp = o['stamp']
        if self.attempts['blue']:
            home = all(visible_in(clouds[k], bins[dest]) for k, dest in
                       (('red', 'red'), ('blue', 'blue'), ('green', 'source')))
            self.confirmations = self.confirmations + 1 if home else 0
            if self.confirmations >= 4:
                self.finished = True
                return cmd, 'done'
            if home:
                return cmd, 'inspect'

        cloud = clouds[color]
        if self.attempts[color]:
            # Allow the release to settle and the business event to arrive.
            if elapsed < .35:
                return cmd, 'confirm_' + color
            if len(cloud) > 80 and not visible_in(cloud, src, stacked=True):
                if elapsed > 3.:
                    return cmd, 'stop'
                return cmd, 'confirm_' + color
        if self.attempts[color] >= 2 or o['t'] > 88.:
            return cmd, 'stop'

        drawing = order['drawings'][order['colors'].index(color)]
        pose = locate(cloud, drawing, src[4])
        if pose is None:
            return cmd, 'observe_' + color
        p, theta = pose
        # Only approach the supported, nearly axis-aligned source poses.
        if (np.any(abs(p[:2] - src[:2]) > np.asarray(src[2:4])/2 - .03)
                or abs(np.sin(2*theta)) > .25):
            return cmd, 'observe_' + color
        self.plan.extend(transfer(self.robot, cmd, pose, bins[color], self.attempts[color] > 0))
        self.attempts[color] += 1
        self.clear_since = None
        return self._dispatch(o)
