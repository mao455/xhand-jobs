"""C2 单手双样块控制器。坐标使用米，关节目标使用弧度。"""
import numpy as np

import robot


def ease(t):
    """五次位置插值，两端速度和加速度为零。"""
    t = np.clip(t, 0., 1.)
    return t*t*t*(10. + t*(-15. + 6.*t))


def move(start, end, fraction):
    return start + (end-start)*ease(fraction)


class Policy:
    streams = ('geometry',)

    def __init__(self):
        self.r = robot.Robot()
        self.R = robot.rx(-.12) @ robot.DOWN
        self.start = None
        self.resume = None

    def grasp(self, o):
        order = o['order']
        self.order = order
        stands = np.asarray(order['stands'])
        w, depth, height = order['drawings'][0][0][1]
        # 先用柱顶和图纸找工件。相邻内侧的两个后棱点是拇指的对中基准。
        corners = []
        for j, stand in enumerate(stands):
            expected = np.r_[stand[:2], stand[4] + height/2]
            body = min(o['geometry'], key=lambda b: np.linalg.norm(np.asarray(b['p'])-expected))
            local = np.array([w/2*(-1)**j, -depth/2, 0.])
            corners.append(np.asarray(body['p']) + np.asarray(body['R']) @ local)
        back = np.mean(corners, axis=0)

        # 标称姿态下的掌到接触面偏移。接触高度略高于质心，减少单件的摆动。
        tip_x, tip_y, dz = .00665, .07392, .111
        self.pick = np.array([back[0]-tip_x, back[1]-tip_y, stands[0,4]+height/2+dz])
        self.offset = np.array([tip_x, depth/2+tip_y, -dz])
        self.up = self.pick + [0, 0, .078]
        self.scan = self.up + [0, order['scan'][1]-stands[:,1].mean(), 0]
        self.seed = self.r.ik(self.up, self.R, self.home)

        # 拇指共享，中指和无名指分别压左、右件。食指和小指留在外侧。
        # 在指根 .95、末节 1.0 附近线性化指垫 y 坐标，预留小量开口。
        root = .94
        self.hand = np.array([1.67,.10,1.60, 0,.66,.65, root,.95, root,.95, .66,.65])
        # 两个内棱相差超过 2 mm 时，继续跟随各自的 y 会使共享拇指
        # 偏载。这时以平均位置为基准，靠合拢过程将两件压齐。
        align = abs(corners[0][1]-corners[1][1]) > .002
        for j, ref_y, point in [(6,.108914,corners[0]), (8,.1059355,corners[1])]:
            delta = 0. if align else point[1]-back[1]
            err = ref_y-tip_y-depth-delta-.07925*(root-.95)
            self.hand[j+1] += err/.0303
        self.open = self.hand.copy()
        self.open[[1,2]] += [-.072,.073]
        self.open[[6,8]] -= .065
        # 按指端法向雅可比和位置伺服刚度分配预紧，拇指承担两路合力。
        compliance = np.array([.00020,.00331,.00032, 0,0,0,
                               .00467,.00337, .00467,.00337, 0,0])
        self.loaded = self.hand + compliance*5.9*np.array([2]*3 + [1]*9)

    def select(self, color):
        """只在收到登记结果后调用。符号 +1 表示先交 x 较小的一件。"""
        first = self.order['colors'].index(color)
        self.side = 1 - 2*first
        self.tilt = .426 if first == 0 else .36
        test = self.order['bins']['test']
        last = self.order['bins']['release']
        height = self.order['drawings'][first][0][1][2]
        # 以送检件中心为倾转枢轴，补偿着盘时的横移，保留件高于着盘区。
        self.pivot = self.offset + [-.017*self.side, 0, 0]
        self.target1 = np.array([test[0]+(-.027+.017)*self.side, test[1]+.007,
                                 test[4]+height/2+.081]) - self.offset
        self.target2 = np.array([last[0]-.024*self.side, last[1],
                                 last[4]+height/2+.018]) - self.offset
        self.top1 = self.target1 + [0, 0, .080]
        self.top2 = self.target2 + [0, 0, .075]
        self.single = self.loaded.copy()
        j = 6 + 2*first
        self.single[j:j+2] = self.open[j:j+2] - [.075,0]

    def acquire(self, t):
        if t < 2.:
            return move(self.up, self.pick, t-1.), self.open, 'approach'
        if t < 2.65:
            return self.pick, move(self.open, self.hand, (t-2.05)/.5), 'close'
        if t < 3.25:
            return self.pick, move(self.hand, self.loaded, (t-2.65)/.45), 'load'
        if t < 4.3:
            return move(self.pick, self.up, (t-3.25)/1.), self.loaded, 'lift'
        return move(self.up, self.scan, (t-4.3)/1.55), self.loaded, 'scan'

    def deliver(self, t):
        if t < 1.65:
            return move(self.scan, self.top1, t/1.65), self.loaded, 'test_transit'
        if t < 2.65:
            return move(self.top1, self.target1, (t-1.65)/.9), self.loaded, 'test_lower'
        if t < 4.:
            return self.target1, move(self.loaded, self.single, (t-2.65)/.5), 'test_drop'
        if t < 4.95:
            return move(self.target1, self.top1, (t-4.)/.95), self.single, 'recover'
        if t < 6.65:
            return move(self.top1, self.top2, (t-4.95)/1.7), self.single, 'release_transit'
        if t < 7.65:
            return move(self.top2, self.target2, (t-6.65)/.9), self.single, 'release_lower'
        if t < 8.35:
            return self.target2, move(self.single, self.open, (t-7.65)/.48), 'release_drop'
        p = self.target2 + [0, 0, .115*ease((t-8.35)/1.2)]
        return p, self.open, 'retract' if t < 10. else 'done'

    def step(self, o):
        if self.start is None:
            self.home = np.array(o['cmd'])
            if o['stamp'] < 0 or o['geometry'] is None:
                return self.home, 'boot'
            self.grasp(o)
            self.start = o['t']
            self.tick = round(60*self.start)
        # 每次调用推进一拍，偶发超时后也不跳过中间的轨迹点。
        now = self.tick/60.
        self.tick += 1
        t = now-self.start
        if t < 1.:
            return move(self.home, np.r_[self.seed, self.open], t), 'ready'

        R = self.R
        if t < 6.:
            p, fingers, phase = self.acquire(t)
        elif self.resume is None and not o['events']['registered']:
            p, fingers, phase = self.scan, self.loaded, 'hold'
        else:
            if self.resume is None:
                self.select(o['events']['inspect'])
                self.resume = now
            a = now-self.resume
            p, fingers, phase = self.deliver(a)
            fraction = ease((a-.6)/1.5)*(1-ease((a-4.)/1.25))
            rot = robot.rx(.081*fraction) @ robot.ry(-self.side*self.tilt*fraction)
            p = p + self.pivot - rot @ self.pivot
            R = rot @ self.R
        self.seed = self.r.ik(p, R, self.seed)
        return np.r_[self.seed, fingers], phase
