"""Optional offline pipe adapter. One JSON observation and one reply per line."""
import json
import sys
import numpy as np
from policy import Policy


def main():
    controller = Policy()
    for line in sys.stdin.buffer:
        obs = json.loads(line)
        if "target" not in obs:
            obs["target"] = obs["clouds"][obs["order"]["primary"]]
        obs["target"] = np.asarray(obs["target"], float).reshape(-1, 3)
        target, phase = controller.step(obs)
        print(json.dumps([target.tolist(), phase], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
