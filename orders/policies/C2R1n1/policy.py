"""C2. Shared thumb, one opposing finger per sample. SI units and 60 Hz ticks."""
import numpy as np
from scipy.spatial.transform import Rotation

from compact import Arm


def ease(u):
    """Move between rest poses with zero endpoint speeds."""
    return u*u*(3. - 2.*u)


class Policy:
    streams = ()

    # Hand construction from the public parallel-plane model.
    preload = 12.        # nominal combined force (N) before contact compliance
    grip_height = .013   # working plane above the two centres
    load_fraction = .62  # fraction of thumb preload after separating the pair

    # Timing of the first handoff, measured in command updates.
    drop = .057          # z of the nominal pair centre
    tilt = .032          # lower the selected side
    open_frames = 17
    start_clear = 5
    clear_frames = 13
    clear_dx = .043
    clear_dz = .010

    def __init__(self):
        self.arm = Arm()
        self.sequence = None
        self.angle = 0.

    def aim(self, point, angle):
        """Rotate around the pair centre, solving from the previous target."""
        self.p, self.angle = point, angle
        rot = Rotation.from_rotvec([0., angle, 0.]).as_matrix()
        self.q[:7] = self.arm.solve(point - rot @ self.offset,
                                    rot @ self.arm.orientation, self.q)

    def transit(self, n, phase, *, point=None, hand=None, angle=0.):
        start, initial = self.p, self.angle
        h0 = self.q[7:].copy()
        for k in range(1, n+1):
            u = ease(k/n)
            if point is not None:
                self.aim(start + u*(point-start), initial + u*(angle-initial))
            if hand is not None:
                self.q[7:] = h0 + u*(hand-h0)
            yield self.q.copy(), phase

    def separate(self, index, side, pre, contact, hold):
        # Middle and ring fingers are independent. Leave the retained finger
        # loaded while decreasing thumb force to avoid rolling the other block.
        one = hold.copy()
        finger = slice(6+2*index, 8+2*index)
        one[finger] = pre[finger]
        one[:3] = contact[:3] + self.load_fraction*(hold[:3]-contact[:3])
        start = self.p
        retreat = np.array([-side*self.clear_dx, 0., self.clear_dz])
        for k in range(1, max(self.open_frames, self.start_clear+self.clear_frames)+1):
            self.q[7:] = hold + ease(min(k/self.open_frames, 1.))*(one-hold)
            if k > self.start_clear:
                fraction = min((k-self.start_clear)/self.clear_frames, 1.)
                self.aim(start + ease(fraction)*retreat, self.angle)
            yield self.q.copy(), 'select'

    def execute(self, order, home):
        _, depth, height = order['drawings'][0][0][1]
        stands = np.asarray(order['stands'])
        center = stands.mean(axis=0)[[0, 1, 4]]
        center[2] += height/2
        half_pitch = (stands[1, 0] - stands[0, 0])/2
        self.offset, pre, contact, delta = self.arm.grip(depth)
        self.offset[2] -= self.grip_height
        hold = contact + delta*self.preload

        # Open above both stands, then close to contact before applying force.
        self.p = center + [0., 0., .078]
        above = self.arm.solve(self.p-self.offset, self.arm.orientation, home)
        overhead = np.r_[above, pre]
        for k in range(1, 40):
            self.q = home + ease(k/39)*(overhead-home)
            yield self.q.copy(), 'align'
        yield from self.transit(35, 'descend', point=center)
        yield from self.transit(12, 'descend')
        yield from self.transit(22, 'close', hand=contact)
        yield from self.transit(16, 'grip', hand=hold)
        yield from self.transit(6, 'grip')

        # Complete the lift before the shared +y stroke. Never choose a colour
        # based on time, pose or a prediction of the pending notification.
        lift = center.copy()
        lift[2] = .102
        yield from self.transit(25, 'lift', point=lift)
        scan = lift.copy()
        scan[1] = order['scan'][1]
        yield from self.transit(55, 'read', point=scan)
        while not self.events['registered']:
            yield self.q.copy(), 'read'
        index = order['colors'].index(self.events['inspect'])
        side = 2*index - 1

        def target(name, which_side, z):
            x, y = order['bins'][name][:2]
            return np.array([x - which_side*half_pitch, y, z])

        test = target('test', side, self.drop)
        yield from self.transit(72, 'test', point=test, angle=side*self.tilt)
        yield from self.transit(10, 'test')
        yield from self.separate(index, side, pre, contact, hold)

        # Keep horizontal separation until the retained sample is high enough
        # to cross over a standing test sample. Allow the first to settle.
        yield from self.transit(29, 'clear', point=np.r_[self.p[:2], .138])
        yield from self.transit(40, 'settle')
        yield from self.transit(82, 'carry', point=target('release', -side, .115))
        release = target('release', -side, .059)
        yield from self.transit(31, 'place', point=release)
        yield from self.transit(9, 'place')
        yield from self.transit(19, 'release', hand=pre)
        yield from self.transit(14, 'release')
        yield from self.transit(36, 'retract', point=release+[0., 0., .12])
        while True:
            yield self.q.copy(), 'done'

    def step(self, o):
        self.events = o['events']
        if self.sequence is None:
            self.sequence = self.execute(o['order'], np.array(o['cmd']))
        return next(self.sequence)
