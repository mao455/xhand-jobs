"""Single-order visual pick and place. All lengths in metres."""
import numpy as np
from robot import Robot
from motion import Path
from locate import locate


class Policy:
    streams = ('clouds',)

    def __init__(self):
        self.robot = Robot()
        self.path = None
        self.motion = None
        self.attempts = {'red': 0, 'blue': 0}
        self.last = None
        self.initial_blue = None
        self.separate = False
        self.phase = ''
        self.complete = False

    @staticmethod
    def measure(o, color):
        order = o['order']
        drawing = order['drawings'][order['colors'].index(color)]
        return locate(o['clouds'][color], drawing, order['bins']['source'])

    def start(self, o, color, pose):
        xyz, theta = pose
        # Orient the narrower pair of fingers towards the nearest tray edge.
        cross = abs(np.sin(theta)) > .7
        if color == 'red':
            self.separate = np.cos(theta) > .7 and xyz[2] < .030
        nominal = -np.pi/2 if cross else (0 if np.cos(theta) > 0 else -np.pi)
        angle = nominal + (theta-nominal+np.pi/2) % np.pi - np.pi/2
        bins = o['order']['bins']
        goal = np.r_[bins[color][:2], 0.]

        def actions():
            if self.separate and self.attempts[color] == 1:
                yield from self.path.space_lanes(bins['source'], color == 'blue')
            yield from self.path.deliver(xyz, angle, goal, x=.029 if self.separate else .021)

        self.attempts[color] += 1
        self.last = color
        self.motion = actions()
        print('pick', color, self.attempts[color], xyz, theta, flush=True)

    def step(self, o):
        if self.path is None:
            self.path = Path(self.robot, np.array(o['cmd'], dtype=float))
        stay = self.path.q
        if self.complete:
            return stay, 'done'
        if o['stamp'] < 0:
            return stay, 'observe'
        if self.motion is not None:
            result = next(self.motion, None)
            if result is not None:
                q, stage = result
                phase = self.last+'_'+stage
                if phase != self.phase:
                    self.phase = phase
                    print(round(o['t'], 3), phase, flush=True)
                return q, phase
            self.motion = None

        if self.last is None:
            self.initial_blue = self.measure(o, 'blue')
        color = 'blue' if o['events']['first'] else 'red'
        bins = o['order']['bins']
        if self.last == 'blue':
            # A distant cluster after withdrawal must not trigger a new descent.
            blue = o['clouds']['blue']
            target = bins['blue']
            inside = abs(blue[:, :2]-target[:2]) < np.array(target[2:4])*.5
            if np.count_nonzero(np.all(inside, axis=1)) > 100:
                self.complete = True
                return stay, 'done'
        if self.attempts[color] >= 2 or o['t'] > 80:
            self.complete = True
            return stay, 'done'

        pose = self.measure(o, color)
        if color == 'blue' and self.last == 'red' and self.initial_blue is not None:
            if pose is None or np.linalg.norm(pose[0]-self.initial_blue[0]) < .002:
                pose = self.initial_blue
        if pose is None:
            return stay, 'observe'
        src = bins['source']
        if np.any(abs(pose[0][:2]-src[:2]) > np.array(src[2:4])*.5):
            return stay, 'confirm'
        self.start(o, color, pose)
        return stay, color+'_plan'
