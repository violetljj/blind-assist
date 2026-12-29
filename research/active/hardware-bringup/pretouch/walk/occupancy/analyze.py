"""Summarize the predeclared paired occupancy study. Python 3.10+; no dependencies."""
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

CANDIDATES = ['patch', 'volume', 'contour', 'vote']
ABLATIONS = {'patch': 'centers', 'volume': 'flat', 'contour': 'raw'}
PARAMS = list(product([0, 200, 850], [0, 2, 4], [.9, 1.15, 1.4]))
COLUMNS = ['id', 'error', 'ambient', 'rho', 'seed']


def check(value, context):
    if not value:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_bytes())


def table(path, rows):
    with path.open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load(root, stage, selection=None):
    path = root / stage
    run, manifest = read(path / 'run.json'), read(path / 'manifest.json')
    check(run['key'] == manifest['key'], stage)
    checkset = stage == 'check'
    expected = set()
    for i in range(96 if checkset else 64):
        seeds = [911, 1277, 1913, 2617] if checkset else ([29, 73] if i % 8 < 4 else [113, 307])
        for combo in product([0, -2, 2] if checkset else [0], [4, 65], [.04, .18, .60], seeds):
            expected.add((i, *combo))
    names = ['memory', 'refine', *CANDIDATES, *ABLATIONS.values()]
    if checkset:
        check(selection['sources'] == manifest['sources'], 'changed source')
        names.append(selection['control'])
    else:
        names += [f'p{i}' for i in range(len(PARAMS))]
    check(set(names) == set(manifest['methods']), 'changed methods')
    data = defaultdict(dict)
    digest = hashlib.sha256()
    geometry = {}
    for index, u in enumerate(manifest['units']):
        key = tuple(u[c] for c in COLUMNS)
        expected.remove(key)
        raw = (path / f'{index:04}.jsonl').read_bytes()
        digest.update(raw)
        rows = [json.loads(line) for line in raw.splitlines()]
        check([r['name'] for r in rows] == manifest['methods'], index)
        for r in rows:
            check(u['stage'] == stage and all(r[c] == v for c, v in u.items()), index)
            truth = (r['stop'], r['hit'], r['frames'], r['family'], r['group'])
            check(geometry.setdefault(u['id'], truth) == truth, index)
            check((key[0] % 2 == 0) == bool(r['hit']) == r['positive'], index)
            check((r['first'] is None) == (r['peak'] < .45), index)
            if r['positive']:
                lead = None if r['related'] is None else max(0, r['stop'] - r['related'])
                check(lead == r['lead'], index)
                outcome = 'silent' if r['first'] is None else 'unmatched' if lead is None else (
                    'timely' if lead >= .8 - 1e-8 else 'late')
            else:
                outcome = 'quiet' if r['first'] is None else 'alert'
            check(r['outcome'] == outcome and (r['earlyPeak'] >= .45) == (outcome == 'timely'), index)
            data[r['name']][key] = r
    check(not expected and run['rows'] == len(names) * len(manifest['units']), 'incomplete')
    check(digest.hexdigest() == run['digest'], 'digest mismatch')
    return data, manifest, run


def paired(rows):
    for (i, *rest), r in rows.items():
        if r['positive']:
            yield r, rows[(i + 1, *rest)]


def metrics(name, data):
    pairs = list(paired(data))
    n = len(pairs)
    check(n * 2 == len(data), 'unbalanced')
    counts = Counter(r['outcome'] for r in data.values())
    timely, fp = counts['timely'], counts['alert']
    lead = [x['lead'] for x, y in pairs if x['lead'] is not None]
    same = [(x, y) for x, y in pairs if x['prefix'] == y['prefix']]
    check(all(not correct(x, y) for x, y in same), 'identical prefix but different early response')
    wrong = counts['silent'] + counts['unmatched']
    return dict(name=name, n=n, timely=timely, late=counts['late'], silent=counts['silent'],
                unmatched=counts['unmatched'], fp=fp, both=sum(correct(x, y) for x, y in pairs),
                utility=timely-fp-2*wrong, sustained=sum(x['held'] >= .2-1e-8 for x, y in pairs),
                first_ok=sum(x['first'] == x['related'] and timely_hit(x) for x, y in pairs),
                half=sum(t >= .5-1e-8 for t in lead),
                lead=round(statistics.median(lead), 4) if lead else None,
                fp_s=round(sum(y['seconds'] for x, y in pairs), 3),
                bursts=sum(x['bursts'] for x, y in pairs),
                part_ok=sum(timely_hit(x) and x['part'] == x['hit'] for x, y in pairs),
                identical=len(same))


def timely_hit(x):
    return x['outcome'] == 'timely'


def correct(x, y):
    return timely_hit(x) and y['outcome'] == 'quiet'


def select(root):
    data, manifest, run = load(root, 'dev')
    scores = {k: metrics(k, v) for k, v in data.items()}

    def rank(name):
        s = scores[name]
        return s['timely'] >= scores['memory']['timely'], s['utility'], s['both'], s['sustained']

    primary = max(CANDIDATES, key=rank)
    control = max([f'p{i}' for i in range(len(PARAMS))], key=rank)
    decision = dict(primary=primary, control=control, params=PARAMS[int(control[1:])],
                    sources=manifest['sources'], digest=run['digest'])
    with (root / 'selection.json').open('x', encoding='utf-8') as f:
        json.dump(decision, f, indent=1)
    table(root / 'dev.csv', list(scores.values()))
    print(run['digest'], primary, control, decision['params'])
    for k in ['memory', control, *CANDIDATES, *ABLATIONS.values()]:
        print(k, *(scores[k][f] for f in ['timely', 'fp', 'silent', 'unmatched', 'both', 'sustained']))


def transitions(a, b, start, end):
    d = Counter()
    check(a.keys() == b.keys(), 'unpaired')
    for k, x in a.items():
        y = b[k]
        if x['outcome'] != y['outcome']:
            d[x['outcome'] + '->' + y['outcome']] += 1
        d['gain'] += int(not timely_hit(x) and timely_hit(y))
        d['loss'] += int(timely_hit(x) and not timely_hit(y))
    for x, y in paired(a):
        z = tuple(x[c] for c in COLUMNS)
        w = tuple(y[c] for c in COLUMNS)
        old, new = correct(x, y), correct(b[z], b[w])
        d['new_both'] += int(new and not old)
        d['lost_both'] += int(old and not new)
    return dict(start=start, end=end, **d)


def report(root):
    decision = read(root / 'selection.json')
    data, manifest, run = load(root, 'check', decision)
    primary, control = decision['primary'], decision['control']
    totals, strata, changes = [], [], {}
    print(run['digest'], primary, control)
    print('error', *metrics(primary, data[primary]))
    for error in [0, -2, 2]:
        group = {name: {k: r for k, r in rows.items() if k[1] == error} for name, rows in data.items()}
        for name, rows in group.items():
            total = dict(error=error) | metrics(name, rows)
            totals.append(total)
            if not error or name in ['memory', control, primary]:
                print(*total.values())
            for field in ['group', 'family', 'rho', 'ambient', 'seed']:
                for value in sorted({r[field] for r in rows.values()}):
                    part = {k: r for k, r in rows.items() if r[field] == value}
                    strata.append(dict(error=error, field=field, value=value) | metrics(name, part))
        comparisons = [('memory', primary), (control, primary)] + [
            (variant, method) for method, variant in ABLATIONS.items()]
        changes[error] = [transitions(group[a], group[b], a, b) for a, b in comparisons]
    table(root / 'results.csv', totals)
    table(root / 'strata.csv', strata)
    with (root / 'transitions.json').open('x', encoding='utf-8') as f:
        json.dump(changes, f, indent=1)


if __name__ == '__main__':
    {'select': select, 'report': report}[sys.argv[1]](Path(sys.argv[2]))
