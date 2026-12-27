"""AGenCode real-world xArm7 + XHand, adapted to the local simulated interface."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
from scipy.spatial.transform import Rotation
from robot import Robot

SOURCE_ROOT = Path(__file__).resolve().parent / 'sources/A1_author/tasks/dexterous_grasping_real_world'
POLICY = SOURCE_ROOT / 'policy/policy.py'
INPUTS = SOURCE_ROOT / 'task/scene_root/workspace/inputs'
if hashlib.sha256(POLICY.read_bytes()).hexdigest() != '73295bb65aa55566dfeaf0bc701bb48da31a800cadbfea868295e631f81cc998':
    raise ValueError('AGenCode source differs from release 65adc095')
MOUNT = 'xhand_xarm_90_degree_mount'


def _model(model):
    """Use the released link samples, replacing the arm calibration and mount."""
    config = json.loads((INPUTS/'grasping.json').read_text())
    geom = json.loads((INPUTS/'geometry.json').read_text())
    names = [model.joint(i).name for i in range(19)]
    if names != config['q_joint_order']:
        raise ValueError('arm and finger order mismatch')
    table = model.geom('table')
    center = table.pos + [0., 0., table.size[2]]
    native_mount = MOUNT in {model.body(i).name for i in range(model.nbody)}
    for j in geom['joints']:
        T = np.eye(4)
        if native_mount or j['child'] != MOUNT:
            body = model.body(j['child'])
            T[:3, :3] = Rotation.from_quat(np.roll(body.quat, -1)).as_matrix()
            T[:3, 3] = body.pos
            if j['parent'] == geom['root']:
                T[:3, 3] -= center
            if j['index'] is not None:
                j['axis'] = model.jnt_axis[j['index']].copy()
        j['origin'] = T
    if not native_mount:
        # Local adapter is a fixed cylinder in link7. Keep the upstream name for IK.
        adapter = model.geom('adapter')
        r, h = adapter.size[:2]
        idx = np.arange(256)
        theta = idx * (np.pi * (3 - np.sqrt(5)))
        z = (((idx*79) % 256) / 255. * 2 - 1)*h
        geom['surface'][MOUNT] = adapter.pos + np.c_[r*np.cos(theta), r*np.sin(theta), z]
    config['joint_lower_limits'], config['joint_upper_limits'] = model.jnt_range.T.copy()
    return config, geom, center


class Policy:
    def __init__(self):
        robot = Robot()
        m = robot.m  # public robot-only model
        config, geom, self.center = _model(m)
        spec = importlib.util.spec_from_file_location('agencode_real', POLICY)
        src = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(src)
        # Recalibrate the same feed-forward terms for the local position servos.
        # The plant already compensates link gravity. Account only for residuals.
        src.KP_ARM = m.actuator_gainprm[:7, 0].copy()
        src.KV_FF = -m.actuator_biasprm[:7, 2] / src.KP_ARM
        for name, (mass, com) in src.ARM_BODIES.items():
            body = m.body(name) if name in {m.body(i).name for i in range(m.nbody)} else m.body('link7')
            src.ARM_BODIES[name] = (mass*(1.-float(m.body_gravcomp[body.id])), com)
        self.inner = src.Policy({}, geom, config)
        self.tick = 0
        self.started = False
        self.phase = 'wait_cloud'
        self.raw_phase = None
        self.last = None
        self.missing = 0

    def step(self, o):
        cmd = np.asarray(o['cmd'], dtype=float)
        P = np.asarray(o['target'], dtype=float)
        if not self.started:
            if len(P) < 3:
                return cmd.copy(), 'wait_cloud'
            self.started = True
            self.last = cmd.copy()
        if self.tick >= 600:  # 200 source decisions, each occupying three ticks
            return self.last.copy(), 'hold_last'
        if self.tick % 3 == 0:
            if len(P) >= 3:
                # These are all the observations accessed by the released policy.
                obs = dict(step=self.tick//3, q=np.asarray(o['q'], dtype=float),
                           previous_target=self.last.copy(), dt=.05,
                           object_points=P-self.center,
                           environment_points=np.asarray(o['env'], dtype=float)-self.center)
                out = self.inner.act(obs)
                # Original policy bridge limits the absolute target delta at 20 Hz.
                self.last += np.clip(out['target']-self.last, -self.inner.delta, self.inner.delta)
                self.last = np.clip(self.last, self.inner.lower, self.inner.upper)
                self.raw_phase = out['phase']
                self.phase = self.inner.mode
            else:
                self.missing += 1
                self.phase = 'wait_cloud'
        self.tick += 1
        return self.last.copy(), self.phase
