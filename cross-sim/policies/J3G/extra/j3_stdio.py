"""Optional local JSON-lines adapter. Run one process per independent order."""
import json
import sys
import numpy as np
from policy import Policy


def serve(source, sink):
    policy = Policy()
    for line in source:
        o = json.loads(line)
        o['q'] = np.asarray(o['q'], dtype=float)
        o['cmd'] = np.asarray(o['cmd'], dtype=float)
        o['clouds'] = {k: np.asarray(v, dtype=float).reshape(-1, 3)
                       for k, v in o['clouds'].items()}
        target, phase = policy.step(o)
        print(json.dumps([target.tolist(), phase], allow_nan=False),
              file=sink, flush=True)
        if phase == 'stop':
            break


if __name__ == '__main__':
    serve(sys.stdin, sys.stdout)
