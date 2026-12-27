"""Run one new XHand simulation from the released sources and separately supplied robot files."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'spec'))
from lots import lot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', type=Path, required=True, help='External directory containing assets/ and factory.json')
    p.add_argument('--site', choices=['A', 'B'], required=True)
    p.add_argument('--group', choices=[f'J{n}{k}' for n in range(1, 5) for k in 'RG'], required=True)
    p.add_argument('--version', choices=['P0', 'P1', 'P4', 'final', 'extra', 'native'], default='P0')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--variant', action='store_true')
    p.add_argument('--chain', action='store_true', help='Run five consecutive J1 orders')
    p.add_argument('--fixed', action='store_true', help='Diagnostic mode with fixed scheduling')
    p.add_argument('--out', type=Path, required=True, help='New result directory')
    args = p.parse_args()
    external = args.spec.resolve()
    for file in ['assets/original/xarm7_original_xhand.urdf', 'assets/hand/xhand_right.urdf', 'factory.json']:
        if not (external / file).is_file():
            p.error(f'missing {external / file}')
    if args.out.exists():
        p.error('--out must not exist')
    if not 0 < args.seed < 2**31 or (args.chain and args.group[1] != '1'):
        p.error('Use a positive 31-bit seed. Only J1 supports --chain.')
    with (ROOT / 'policies/versions.csv').open(encoding='utf-8-sig') as f:
        record, = (r for r in csv.DictReader(f) if r['group'] == args.group and r['version'] == args.version)
    source = ROOT / record['source']
    if hashlib.sha256((source / 'policy.py').read_bytes()).hexdigest() != record['policy_sha256']:
        p.error('policy.py differs from the recorded version')
    engine = {'A': 'cedar', 'B': 'opal'}[args.site]
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='xhand-') as tmp:
        base = Path(tmp)
        site, program = base / engine, base / 'policy'
        shutil.copytree(ROOT / 'field' / engine, site)
        shutil.copytree(source, program)
        for path in [site, program]:
            (path / 'assets').symlink_to(external / 'assets', target_is_directory=True)
            shutil.copyfile(external / 'factory.json', path / 'factory.json')
            for name in ['joint.csv', 'calib.json', 'palette.py']:
                shutil.copyfile(ROOT / 'spec' / name, path / name)
        for name in ['lots.py', 'conformance.py']:
            shutil.copyfile(ROOT / 'spec' / name, site / name)
        for name in ['robot.py', 'geometry.py']:
            shutil.copyfile(ROOT / 'kit' / name, program / name)
        if engine == 'opal':
            subprocess.run([sys.executable, '-B', str(site / 'prepare.py')], cwd=site, check=True, env=env)
        scene = base / 'scene.json'
        scene.write_text(json.dumps(lot(int(args.group[1]), args.seed, args.variant), sort_keys=True))
        out = args.out.resolve()
        cmd = [sys.executable, '-B', str(ROOT / 'bridge/run.py'), str(site), str(scene),
               str(program / 'policy.py'), str(out), '--count', '5' if args.chain else '1']
        if args.fixed:
            cmd.append('--fixed')
        subprocess.run(cmd, cwd=base, check=True, env=env)
        receipt = json.loads((out / 'receipt.json').read_text())
        if len(receipt['rows']) != receipt['count'] or any(not r['success'] for r in receipt['rows']):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
