"""Audit the complete frozen design, select only on tune, report matched checks.

    python analyze.py OUT/grid OUT/report
Requires just Python 3.10+. See PLAN.md. No sampling or fitting in this file.
"""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def profile(row):
    return tuple(row[k] for k in ('mount', 'res', 'mode', 'model', 'pitch', 'split'))


def grid(kind):
    for p in (-6, 0, 6, 12):
        for n in (4, 8, 16):
            yield 'chest', n, 'ideal' if kind == 'ideal' else 'fixed', 'memory', p, 0
        if kind != 'main':
            continue
        for n in (4, 16):
            yield 'chest', n, 'equal', 'memory', p, 0
        for model in ('single', 'confirm', 'refine'):
            yield 'chest', 8, 'fixed', model, p, 0
        for mount, s in product(('pair', 'dual'), (0, 6, -6, 12, -12)):
            yield mount, 8, 'fixed', 'memory', p, s
            if s:
                yield mount, 8, 'fixed', 'division', p, s


def load(root):
    manifest, run = (json.loads((root / f).read_bytes()) for f in ('manifest.json', 'run.json'))
    require(manifest['key'] == run['key'], 'wrong manifest')
    expected = set()
    for i in range(64):
        seeds = (29, 73) if i % 8 < 4 else (113, 307)
        for kind in ('ideal', 'dense'):
            expected.add((i, kind, 4, seeds[0], .18))
        for a, s, rho in product((4, 65), seeds, (.04, .18, .60)):
            expected.add((i, 'main', a, s, rho))
    groups = defaultdict(lambda: defaultdict(dict))
    inventory = {}
    digest = hashlib.sha256()
    count = 0
    for index, unit in enumerate(manifest['units']):
        i, kind, a, s, rho = key = tuple(unit[k] for k in ('id', 'kind', 'ambient', 'seed', 'rho'))
        expected.remove(key)
        raw = (root / f'{index:04}.jsonl').read_bytes()
        digest.update(raw)
        fold = 'tune' if i % 8 < 4 else 'check'
        missing = set(grid(kind))
        for line in raw.splitlines():
            row = json.loads(line)
            require(all(row[k] == v for k, v in unit.items()), key)
            missing.remove(profile(row))
            require(row['fold'] == fold and row['positive'] == (i % 2 == 0) == bool(row['hit']), key)
            require(row['lattice'] == (64 if kind == 'dense' else 32), key)
            truth = row['hit'], row['stop'], row['family'], row['variant'], row['frames']
            require(inventory.setdefault(i, truth) == truth, key)
            require(0 <= row['good'] <= row['seen'] <= row['edges'] <= row['frames'], key)
            require((row['peak'] >= .45) == (row['first'] is not None), key)
            if row['positive']:
                if row['lead'] is not None:
                    require(math.isclose(row['lead'], row['stop'] - row['related'], abs_tol=1e-8), key)
                    state = 'timely' if row['lead'] >= .8 - 1e-8 else 'late'
                else:
                    state = 'silent' if row['first'] is None else 'unmatched'
                require((row['earlyPeak'] >= .45) == (state == 'timely'), key)
            else:
                state = 'quiet' if row['first'] is None else 'alert'
            require(row['outcome'] == state, key)
            groups[kind, fold][profile(row)][i, a, s, rho] = row
            count += 1
        require(not missing, missing)
    require(not expected and count == run['rows'] == 81408, 'incomplete design')
    require(digest.hexdigest() == run['digest'], 'digest changed')
    return groups, run


def scores(data):
    rows = list(data.values())
    f = Counter(r['outcome'] for r in rows)
    pos = sum(r['positive'] for r in rows)
    require(len(rows) == 2 * pos, 'unbalanced stratum')
    edge, seen, good, err = [sum(r[k] for r in rows) for k in ('edges', 'seen', 'good', 'err')]
    return dict(pos=pos, timely=f['timely'], fp=f['alert'], late=f['late'],
                unmatched=f['unmatched'], silent=f['silent'], J=f['timely'] - f['alert'],
                half=sum((r['lead'] or 0) >= .5 - 1e-8 for r in rows),
                edges=edge, seen=seen, good=good, mae=round(err / seen, 4) if seen else None,
                good_pct=round(100 * good / edge, 3) if edge else None)


def discrimination(data):
    """Post hoc questions on matched contact/pass pairs, not selection criteria.

    If a positive's best pre-deadline target pressure is <= the clear path's
    peak, no single positive scalar threshold can win BOTH trials. Even
    letting each pair choose a different threshold cannot beat this ceiling.
    """
    pairs = [(r, data[i + 1, a, s, rho]) for (i, a, s, rho), r in data.items() if r['positive']]
    both = sum(x['outcome'] == 'timely' and y['outcome'] == 'quiet' for x, y in pairs)
    possible = sum(x['earlyPeak'] > y['peak'] for x, y in pairs)
    require(both <= possible, 'invalid pressure bound')
    # For a clear trial there is no deadline. Reference the time of contact
    # on its paired positive trajectory for diagnosis ONLY, not online gating.
    fp = [(x['stop'], y['first']) for x, y in pairs if y['first'] is not None]
    return dict(both=both, oracle_limit=possible, no_early=sum(x['earlyPeak'] == 0 for x, y in pairs),
                fp_by_deadline=sum(t <= stop - .8 + 1e-8 for stop, t in fp),
                fp_past=sum(t > stop + 1e-8 for stop, t in fp))


def paired(data, other):
    require(data.keys() == other.keys(), 'unpaired')
    delta = Counter()
    for k, row in data.items():
        before, after = row['outcome'], other[k]['outcome']
        delta[before + '->' + after] += 1
        if before != after:
            if 'timely' in (before, after):
                delta['lose' if before == 'timely' else 'gain'] += 1
            if 'alert' in (before, after):
                delta['avoid' if before == 'alert' else 'extra'] += 1
    return {k: delta[k] for k in ('gain', 'lose', 'avoid', 'extra')} | dict(delta)


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, dest):
    groups, run = load(root)
    tune, check = (groups['main', f] for f in ('tune', 'check'))
    ranking = {key: scores(data)['J'] for key, data in tune.items()}

    def select(keys):
        return max(keys, key=lambda k: (ranking[k], -abs(k[4] - 6), -abs(k[5]), -k[4], k[5]))

    picks = {}
    for n, mode in [(4, 'fixed'), (8, 'fixed'), (16, 'fixed'), (4, 'equal'), (16, 'equal')]:
        name = str(n) + ('e' if mode == 'equal' else '')
        picks[name] = select(k for k in tune if k[:4] == ('chest', n, mode, 'memory'))
    for m in ['single', 'confirm', 'refine']:
        picks[m] = (*picks['8'][:3], m, picks['8'][4], 0)
    for mount in ['pair', 'dual']:
        for method, diff, model in [('parallel', False, 'memory'), ('split', True, 'memory'),
                                    ('division', True, 'division')]:
            picks[mount + '_' + method] = select(
                k for k in tune if k[0] == mount and k[3] == model and bool(k[5]) == diff)
        key = picks[mount + '_split']
        picks[mount + '_same'] = (*key[:3], 'division', *key[4:])
        picks[mount + '_center'] = (*key[:5], 0)
        picks[mount + '_mirror'] = (*key[:5], -key[5])

    # The +6 reference is fixed, without selection, for all one-eye experiments.
    for name, key in list(picks.items()):
        if key[0] == 'chest' or name.endswith('_parallel'):
            picks[name + '@6'] = (*key[:4], 6, 0)
    rows, strata, pairs = [], [], {}
    for name, key in picks.items():
        sample = check[key]
        top = dict(name=name, pitch=key[4], split=key[5], tune_J=ranking[key])
        rows.append(top | scores(sample) | discrimination(sample))
        for field in ['family', 'ambient', 'seed', 'rho', 'variant']:
            for value in sorted(set(r[field] for r in sample.values())):
                part = {k: v for k, v in sample.items() if v[field] == value}
                strata.append(top | dict(field=field, value=value) | scores(part) | discrimination(part))
        # Report all pairwise changes so a net result can't hide trades.
        pairs[name] = {n: paired(sample, check[k]) for n, k in picks.items() if n != name}

    # Same inputs and angles: changing the integration lattice alone.
    panels, sensitivity = [], {}
    for key, dense in sorted(groups['dense', 'check'].items()):
        n, p = key[1], key[4]
        ref = {k: check[key][k] for k in dense}
        ideal = groups['ideal', 'check'][('chest', n, 'ideal', 'memory', p, 0)]
        for model, panel in [('ideal', ideal), ('32', ref), ('64', dense)]:
            panels.append(dict(res=n, pitch=p, method=model) | scores(panel))
        sensitivity[f'{n}@{p}'] = paired(ref, dense)

    angles = []
    for key in sorted(tune):
        for fold, cases in [('tune', tune), ('check', check)]:
            angles.append(dict(zip(('mount', 'res', 'mode', 'model', 'pitch', 'split'), key))
                          | dict(fold=fold) | scores(cases[key]))
    dest.mkdir(exist_ok=True, parents=True)
    for name, table in [('chosen', rows), ('strata', strata), ('controls', panels), ('angles', angles)]:
        write_csv(dest / (name + '.csv'), table)
    doc = dict(run=run, profiles=picks, checked=rows, transitions=pairs, lattice=sensitivity)
    with (dest / 'summary.json').open('x', encoding='utf-8') as f:
        json.dump(doc, f, indent=1)
    print(run['digest'], run['rows'])
    print('name p split tuneJ | timely fp late unmatched silent J half | edges seen good mae good% | '
          'both bound no_early fp_by_deadline fp_past')
    for r in rows:
        print(*(v for k, v in r.items() if k != 'pos'))


if __name__ == '__main__':
    analyze(*map(Path, sys.argv[1:]))
