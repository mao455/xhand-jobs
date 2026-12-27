"""Repeat the independent scoring cases without a physical robot or recorded observations."""
from collections import Counter
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'bridge'), str(ROOT / 'spec')]
from cases import cases, check, run_case


def simulate_case(scene, name):
    records = []
    result = run_case(scene, name, records)
    return json.dumps([result, records], sort_keys=True, allow_nan=False)


if __name__ == '__main__':
    counts = Counter()
    for scene, name in cases():
        check(simulate_case(scene, name) == simulate_case(scene, name), name)
        counts[scene['task']] += 1
    check(counts == {'J1': 24, 'J2': 34, 'J3': 38, 'J4': 26}, f'coverage changed: {counts}')
    print(f'{sum(counts.values())} judge cases passed twice')
