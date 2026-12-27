"""Optional JSON-lines bridge for one J4 order. The normal entry is policy.Policy."""
import json
import sys

import numpy as np

from policy import Policy


def main():
    controller = Policy()
    for line in sys.stdin:
        obs = json.loads(line)
        obs['cmd'] = np.asarray(obs['cmd'], dtype=float)
        obs['q'] = np.asarray(obs['q'], dtype=float)
        if controller.path is None and obs['stamp'] >= 0:
            key = obs['order']['primary']
            obs['clouds'][key] = np.asarray(obs['clouds'][key], dtype=float).reshape(-1, 3)
        cmd, phase = controller.step(obs)
        print(json.dumps([cmd.tolist(), phase], allow_nan=False), flush=True)
        if phase == 'stop':
            break


if __name__ == '__main__':
    main()
