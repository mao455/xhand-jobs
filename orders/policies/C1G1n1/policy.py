"""C1. Pinch the pair across the outer faces, carry together and release low."""
import numpy as np
from scipy.spatial.transform import Rotation
from c1_data import CHAIN, GRIPS


# Geometry up to the palm. Each revolute joint spins around its local z axis.
_CHAIN = np.asarray(CHAIN)
_POS = _CHAIN[:, :3]
_ROT = Rotation.from_quat(_CHAIN[:, [4, 5, 6, 3]]).as_matrix()
_TOOL_POS = _POS[7] + _ROT[7] @ _POS[8]
_TOOL_ROT = _ROT[7] @ _ROT[8]
_DAMPING = 1e-6 * np.eye(6)
_DOWN = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])
_YAW = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])


def palm_pose(q):
    """World pose of palm and the seven world joint origins and axes."""
    cs, sn = np.cos(q), np.sin(q)
    origins = np.empty((7, 3))
    axes = np.empty_like(origins)
    p, R = np.zeros(3), np.eye(3)
    for i, (c, s) in enumerate(zip(cs, sn)):
        p = p + R @ _POS[i]
        R = R @ _ROT[i] @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        origins[i] = p
        axes[i] = R[:, 2]
    return p + R @ _TOOL_POS, R @ _TOOL_ROT, origins, axes


def arm_ik(target, orientation, seed):
    """Damped least squares. Follow the same IK branch from one sample to the next."""
    q = seed.copy()
    for _ in range(32):
        p, R, origins, axes = palm_pose(q)
        angle = Rotation.from_matrix(orientation @ R.T).as_rotvec()
        error = np.concatenate((target - p, angle))
        if error @ error < 1e-16:
            break
        J = np.vstack((np.cross(axes, p - origins).T, axes.T))
        step = J.T @ np.linalg.solve(J @ J.T + _DAMPING, error)
        q += step / max(1., np.max(np.abs(step)) / .25)
    return q


def blend(t):
    """Quintic time scaling with zero velocity and acceleration at each end."""
    return t**3 * (10 + t * (6*t - 15))


def motion(order, home):
    width, _, height = order['drawings'][0][0][1]
    stands = np.mean(order['stands'], axis=0)
    goal = order['bins']['goal']

    # Interpolate around 30 mm. Each entry describes the zero-gap pair, after
    # the blocks slide together. The last 12 values move both sides inward.
    u = (width * 1000 - 30) / 2
    small, mid, large = np.asarray(GRIPS)
    grip = mid + .5*u * ((large - small) + u*(large + small - 2*mid))
    orientation = _YAW @ Rotation.from_rotvec([grip[0], 0., 0.]).as_matrix() @ _DOWN
    offset = _YAW @ grip[1:4] * .001

    def fingers(inward_mm):
        return grip[4:16] + inward_mm * grip[16:]

    # Put the contacts 5 mm above the part centres. Keep the attitude fixed
    # after alignment, including during release 9 mm above the nominal floor.
    contact_height = height / 2 + .005
    pick = np.array([*stands[:2], stands[4] + contact_height]) - offset
    place = np.array([*goal[:2], goal[4] + contact_height + .009]) - offset
    above = pick + [0, 0, .090]
    clear = pick + [0, 0, .055]
    across = np.array([*place[:2], clear[2]])

    arm = arm_ik(above, orientation, home[:7])
    ready = np.concatenate((arm, fingers(-7)))
    for i in range(1, 73):
        yield home + (ready - home) * blend(i/72), 'align'

    # Phase, number of requested commands, final palm position, squeeze per
    # side in mm. The servo absorbs the 1 mm nominal overtravel as preload.
    segments = [
        ('descend', 48, pick, -7),
        ('settle',  12, pick, -7),
        ('pinch',   36, pick, 1),
        ('grip',    12, pick, 1),
        ('lift',    39, clear, 1),
        ('carry',   98, across, 1),
        ('lower',   50, place, 1),
        ('pause',    9, place, 1),
        ('release', 24, place, -10),
        ('settle',  12, place, -10),
        ('retreat', 48, place + [0, 0, .120], -10),
    ]
    start, opening = above, -7
    for phase, count, end, squeeze in segments:
        moving = np.any(start != end)
        for i in range(1, count+1):
            v = blend(i/count)
            if moving:
                arm = arm_ik(start + (end - start)*v, orientation, arm)
            hand = fingers(opening + (squeeze - opening)*v)
            yield np.concatenate((arm, hand)), phase
        start, opening = end, squeeze
    while True:
        yield np.concatenate((arm, fingers(opening))), 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.path = None

    def step(self, o):
        # Advance only on a callback. A late cycle simply extends the current
        # hold, with no discontinuous jump ahead or dependence on wall time.
        if self.path is None:
            self.path = motion(o['order'], np.array(o['cmd'], dtype=float))
        return next(self.path)
