"""B. Deliver the red scoop, then the blue one, from public observations."""
from collections import deque
import numpy as np

from robot import Robot, rz
from locate import locate
from motion import Unreachable, delivery, make_room


class Policy:
    streams = ('clouds',)

    def __init__(self):
        self.robot = Robot()
        self.queue = deque()
        self.moved_green = set()
        self.attempts = {'red': 0, 'blue': 0}
        self.previous = {}
        self.last_frame = -1.
        self.finished = False
        self.separate = False

    def _measure(self, color, clouds, drawings, source):
        """Require agreement on two different exposures while the hand is still."""
        estimate = locate(clouds[color], drawings[color], source,
                          rotated=(color == 'green' and bool(self.moved_green)))
        if estimate is None:
            return None
        p, a = estimate
        earlier = self.previous.get(color)
        self.previous[color] = estimate
        if earlier is None:
            return None
        q, b = earlier
        angle_difference = (b-a+np.pi) % (2*np.pi) - np.pi
        if np.linalg.norm(p-q) > .0015 or abs(angle_difference) > .015:
            return None
        return (p+q)*.5, a + angle_difference*.5

    def _plan(self, o, cmd):
        # Only the business notification authorizes starting the blue pickup.
        color = 'blue' if o['events'].get('first', False) else 'red'
        order = o['order']
        bins = order['bins']
        source = bins['source']
        clouds = o['clouds']
        drawings = dict(zip(order['colors'], order['drawings']))
        cloud = clouds[color]
        if len(cloud) < 100:
            return cmd, 'observe_' + color

        if self.attempts[color]:
            # After retreat the median identifies the region of the tool.
            # The actual verdict on containment and stability is external.
            median = np.median(cloud[:, :2], axis=0)
            if np.linalg.norm(median - bins[color][:2]) < .080:
                if color == 'blue':
                    self.finished = True
                    return cmd, 'done'
                return cmd, 'wait_red'
            if (self.attempts[color] >= 3 or
                    np.any(np.abs(median - source[:2]) > np.array(source[2:4])*.5)):
                return cmd, 'check_' + color

        pose = self._measure(color, clouds, drawings, source)
        if pose is None:
            return cmd, 'observe_' + color
        p, yaw = pose
        if color == 'red':
            self.separate = p[2] < source[4] + .024
        if self.separate and color not in self.moved_green:
            green = self._measure('green', clouds, drawings, source)
            if green is None:
                return cmd, 'observe_green'
            # Check the space behind the thumb in the unstacked layout.
            spacing = (p - green[0]) @ rz(yaw)[:, 1]
            if .040 < spacing < .094 and abs(p[2] - green[0][2]) < .010:
                sign = -1 if np.cos(yaw - green[1]) > 0 else 1
                stroke = .020 if color == 'red' else .058
                width = drawings['green'][0][1][1]
                path = make_room(self.robot, cmd, green, width, sign, stroke)
                self.moved_green.add(color)
                self.previous.clear()
                self.queue.extend(path)
                return self.queue.popleft()

        path = delivery(self.robot, cmd, pose, bins[color])
        self.attempts[color] += 1
        self.previous.clear()
        self.queue.extend((q, color + '_' + name) for q, name in path)
        return self.queue.popleft()

    def step(self, o):
        # Consume exactly one waypoint per callback, even after delayed calls.
        if self.queue:
            return self.queue.popleft()
        cmd = np.array(o['cmd'], dtype=float)
        if self.finished:
            return cmd, 'done'
        if o['stamp'] <= self.last_frame:
            return cmd, 'wait_frame'
        self.last_frame = o['stamp']
        try:
            return self._plan(o, cmd)
        except Unreachable:
            # The whole path must be checked before its first waypoint is sent.
            self.previous.clear()
            return cmd, 'reobserve'
