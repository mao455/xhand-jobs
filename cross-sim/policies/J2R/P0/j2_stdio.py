"""Optional one-order stdin adapter. The station uses policy.Policy directly."""
import json
import sys
import numpy as np
from policy import Policy


def main():
    controller = Policy()
    order = None
    clouds = {}
    for line in sys.stdin:
        obs = json.loads(line)
        if 'order' in obs:
            order = obs['order']
        if order is None:
            raise ValueError('Include order with the first observation')
        if 'clouds' in obs:
            clouds = {k: np.asarray(obs['clouds'][k], dtype=np.float32).reshape(-1, 3)
                      for k in order['parts'] if k in obs['clouds']}
        obs.update(order=order, clouds=clouds)
        q, phase = controller.step(obs)
        print(json.dumps([q.tolist(), phase], allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
