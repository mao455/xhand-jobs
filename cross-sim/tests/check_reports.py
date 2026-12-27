"""Cross-check the released code index and aggregate tables using the standard library."""
import csv
import hashlib
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def check(condition, item):
    if not condition:
        raise ValueError(f'Inconsistent release: {item}')


def main():
    groups = [f'J{task}{start}' for task in range(1, 5) for start in 'RG']
    labels = ['P0', 'P1', 'P4', 'final', 'native', 'extra']
    versions = rows('policies/versions.csv')
    lookup = {(v['group'], v['version']): v for v in versions}
    check(len(versions) == len(lookup) and set(lookup) == set(product(groups, labels)), 'version coverage')
    paths = {v['code']: v['source'] for v in versions}
    check(len(paths) == len(set(paths.values())) == 28, 'unique programs')
    for key, v in lookup.items():
        file = ROOT / v['source'] / 'policy.py'
        check(paths[v['code']] == v['source'], key)
        check(hashlib.sha256(file.read_bytes()).hexdigest() == v['policy_sha256'], file)
    for group in groups:
        check(len({lookup[group, ver]['code'] for ver in ['P0', 'P1', 'P4']}) == 1, group)
    dev = rows('delivery/复核/程序与开销.csv')
    check(len(dev) == len({r['name'] for r in dev}) == 32, 'sessions')
    check([sum(int(r[k]) for r in dev) for k in ('starts', 'orders')] == [340, 424], 'development')
    table = rows('delivery/复核/复核矩阵.csv')
    basic = rows('delivery/blind-矩阵.csv')

    def key(r):
        return tuple(r[k] for k in ('author', 'version', 'site', 'family', 'orders'))

    expected = {(group, ver, site, family, length)
                for group, ver in lookup for site in 'AB' for family in ('standard', 'variant')
                for length in (['1', '5'] if group.startswith('J1') else ['1'])}
    index = {key(r): r for r in table}
    check(len(table) == len(basic) == len(expected) and set(index) == {key(r) for r in basic} == expected,
          'matrix coverage')
    for row in basic:
        full = index[key(row)]
        check(all(full[k] == val for k, val in row.items()), key(row))

    planned = actual = orders = chains = 0
    for r in table:
        group, ver, site, family, length = key(r)
        v = lookup[group, ver]
        check(v['code'] == r['code'] and v['orders'] == r['used'], key(r))
        n, executed = int(r['n']), int(r['actual'])
        check(0 <= executed <= n and n == {'standard': 12, 'variant': 4}[family], key(r))
        check(int(r['passed']) == n and int(r['missing']) == 0, key(r))
        check(int(r['run']) == int(r['ok']) == n * int(length), key(r))
        planned += n
        actual += executed
        orders += executed * int(length)
        if length == '5':
            chains += executed
    check((planned, actual, orders, chains) == (1920, 1120, 2016, 224), 'screen totals')
    print(f'{len(versions)} snapshots, {len(paths)} source directories, {len(table)} matrix rows')
    print(f'{planned} planned, {planned-actual} reused, {actual} runs, {chains} five-order chains, {orders} orders passed')


if __name__ == '__main__':
    main()
