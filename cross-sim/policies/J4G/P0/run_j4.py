"""Optional pipe adapter for a host that supplies J4 observations as JSON lines."""
import json
import sys

import numpy as np
from policy import Policy


def main():
    controller = Policy()
    for line in sys.stdin:
        data = json.loads(line)
        for name in ('cmd', 'q'):
            data[name] = np.asarray(data[name], dtype=float)
        data['clouds'] = {k: np.asarray(v, dtype=np.float32).reshape(-1, 3)
                          for k, v in data['clouds'].items()}
        data['target'] = data['clouds'][data['order']['primary']]
        q, phase = controller.step(data)
        print(json.dumps([q.tolist(), phase], allow_nan=False), flush=True)
        if phase == 'stop':
            break


if __name__ == '__main__':
    main()
