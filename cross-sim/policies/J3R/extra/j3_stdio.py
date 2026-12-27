"""Optional one-order JSON-lines adapter. No hardware or network access."""
import json
import sys

import numpy as np
from policy import Policy


def main():
    controller = Policy()
    order = None
    cached = None
    for line in sys.stdin:
        ob = json.loads(line)
        if order is None:
            order = ob['order']
        ob['order'] = order
        if 'clouds' in ob:
            cached = {k: np.asarray(v, dtype=np.float32).reshape(-1, 3)
                      for k, v in ob['clouds'].items()}
        ob['clouds'] = cached
        cmd, phase = controller.step(ob)
        print(json.dumps({'action': cmd.tolist(), 'phase': phase}, allow_nan=False),
              flush=True)
        if phase == 'stop':
            break


if __name__ == '__main__':
    main()
