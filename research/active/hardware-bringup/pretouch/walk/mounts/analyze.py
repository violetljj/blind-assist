"""Paired summaries for the fixed near-field dToF mount comparison. No dependencies."""
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

MOUNTS = ('chest', 'pair', 'dual')
PITCH = tuple(range(-6, 22, 3))
REFLECTANCE = (.02, .05, .17, .50, .88)
BG = (0, 4, 12, 40, 100)
SEEDS = (17, 23, 47, 71, 101, 139, 191, 233, 307, 401)
KINDS = ('横跨细杆', '右侧头杆', '左上细枝', '低梁下缘', '窄吊牌',
         '右肩凸箱', '左肩擦边', '右侧垂板', '檐下回正', '临近偏头')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_grid(path):
    meta = json.loads((path/'manifest.json').read_text(encoding='utf8'))
    run = json.loads((path/'run.json').read_text(encoding='utf8'))
    digest = hashlib.sha256()
    triples = []
    units = list(product(BG, SEEDS, range(20)))
    require(len(meta['units']) == len(units) and run['key'] == meta['key'], 'Manifest mismatch')
    for j, (ambient, seed, i) in enumerate(units):
        require(meta['units'][j] == dict(ambient=ambient, seed=seed, i=i), 'Unit mismatch')
        raw = (path/f'{j:04d}.jsonl').read_bytes()
        digest.update(raw)
        block = [json.loads(line) for line in raw.splitlines()]
        require(len(block) == 150, 'Incomplete block')
        for n, (pitch, rho) in enumerate(product(PITCH, REFLECTANCE)):
            rows = block[3*n:3*n+3]
            for m, r in zip(MOUNTS, rows):
                require((r['mount'], r['i'], r['pitch'], r['rho'], r['ambient'], r['seed']) ==
                        (m, i, pitch, rho, ambient, seed), 'Unpaired or duplicated conditions')
                require((r['stop'], r['hit'], r['frames']) ==
                        (rows[0]['stop'], rows[0]['hit'], rows[0]['frames']), 'Timing mismatch')
                require(bool(r['hit']) == (i%2 == 0), 'Contact mismatch')
                require(0 <= r['valid'] <= r['frames'] and 0 <= r['seconds'] <= r['stop']+1e-8,
                        'Bad sensor statistics')
                expected = ('alert' if r['first'] is not None else 'quiet')
                if r['hit']:
                    if r['related'] is None:
                        expected = 'silent' if r['first'] is None else 'unmatched'
                    else:
                        require(math.isclose(r['lead'], r['stop'] - r['related'], abs_tol=1e-8), 'Bad lead')
                        expected = 'timely' if r['lead']+1e-8 >= .8 else 'late'
                require(expected == r['outcome'], 'Score mismatch')
                r['block'], r['line'] = j, 3*n+MOUNTS.index(m)+1
                r['family'] = i//2
            triples.append(rows)
    require(len(triples)*3 == run['rows'] == 150000 and digest.hexdigest() == run['digest'], 'Digest mismatch')
    return run, triples

def timely(r):
    return r['outcome']=='timely'


def false(r):
    return r['outcome']=='alert'


def one(rows):
    counts = Counter(r['outcome'] for r in rows)
    positives = [r for r in rows if r['hit']]
    clears = [r for r in rows if not r['hit']]
    require(len(positives) == len(clears) > 0, 'Unbalanced pairs')
    n = len(positives)
    leads = [r['lead'] for r in positives if r['lead'] is not None]
    return dict(n=n, timely=counts['timely'], late=counts['late'],
                silent=counts['silent'], unmatched=counts['unmatched'],
                fp=counts['alert'], fp200=sum(r['longest']+1e-8>=.2 for r in clears),
                fp_seconds=sum(r['seconds'] for r in clears)/n,
                lost=sum(r['lost'] for r in positives),
                timely_no_loss=sum(timely(r) and not r['lost'] for r in positives),
                half=sum(x+1e-8>=.5 for x in leads),
                three_quarters=sum(x+1e-8>=.75 for x in leads),
                any_first=sum(r['first'] is not None and r['stop']-r['first']+1e-8>=.8 for r in positives),
                lead_median=statistics.median(leads) if leads else None,
                score=counts['timely']-counts['alert'])


def compare(group):
    return [one([t[k] for t in group]) for k in range(3)]


def grouped(triples,key):
    groups=defaultdict(list)
    for tr in triples:
        groups[tr[0][key]].append(tr)
    return {k:compare(group) for k,group in sorted(groups.items())}


def wins(tuples):
    # same opportunity for every layout: compare both positive and negative rows
    d={}
    for a,b in [(0,1),(0,2),(1,2)]:
        w=Counter()
        for tr in tuples:
            x,y=tr[a],tr[b]
            if x['hit']:
                w['gain']+=int(timely(y) and not timely(x))
                w['loss']+=int(timely(x) and not timely(y))
            else:
                w['extra']+=int(false(y) and not false(x))
                w['removed']+=int(false(x) and not false(y))
        d[MOUNTS[a]+'->'+MOUNTS[b]]=dict(w)
    return d

def holdout(triples):
    # Train on 9 obstacle pairs. Resolve ties toward the default mounting.
    scores=Counter()
    lookup={}
    for tr in triples:
        a=tr[0]
        lookup[a['i'],a['rho'],a['ambient'],a['seed'],a['pitch']]=tr
        for r in tr:
            scores[r['family'],r['mount'],r['pitch']]+=int(timely(r))-int(false(r))
    choices=[]
    for k in range(10):
        chosen=[]
        for m in MOUNTS:
            def rank(p):
                score=sum(scores[j,m,p] for j in range(10) if j!=k)
                return (-score,abs(p-6),p)
            chosen.append(min(PITCH,key=rank))
        choices.append(chosen)
    held=[]
    for i,rho,bg,seed in product(range(20),REFLECTANCE,BG,SEEDS):
        held.append([lookup[i,rho,bg,seed,p][j] for j,p in enumerate(choices[i//2])])
    return dict(pitches=choices,summary=compare(held),paired=wins(held),by_family=grouped(held,'family'))

def main(root, out):
    run, triples=read_grid(root)
    default=[t for t in triples if t[0]['pitch']==6]
    summary={'run':run, 'families':KINDS, 'mounts':MOUNTS,
             'all':compare(triples), 'paired':wins(triples),
             'pitch':grouped(triples,'pitch'), 'family':grouped(triples,'family'),
             'ambient':grouped(triples,'ambient'), 'rho':grouped(triples,'rho'),
             'default_family':grouped(default,'family'), 'default_paired':wins(default),
             'held':holdout(triples)}
    out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['slice','value','mount',*summary['all'][0]])
        for key in ['all','pitch','family','ambient','rho','default_family','held']:
            values=({'all':summary['all']} if key=='all' else
                    {'held':summary['held']['summary']} if key=='held' else summary[key])
            for k,rows in values.items():
                for name,row in zip(MOUNTS,rows):
                    w.writerow([key,KINDS[k] if 'family' in key else k,name,*row.values()])
    with (out/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        names=['outcome','lead','first','requests','seconds','lost','longest']
        w.writerow(['block','start_line','family','case','hit','pitch','rho','ambient','seed']+
                   [m+'_'+key for m in MOUNTS for key in names])
        for t in triples:
            r=t[0]
            w.writerow([r['block'],r['line'],KINDS[r['family']],r['i'],r['hit'],r['pitch'],
                        r['rho'],r['ambient'],r['seed']]+[x[k] for x in t for k in names])
    for key in ['all','paired','default_paired']:
        print(key,summary[key])
    print('held',summary['held']['summary'],summary['held']['pitches'])
    for key in ['pitch','family','default_family','rho','ambient']:
        for k,rows in summary[key].items():
            print(key,KINDS[k] if 'family' in key else k, *(str(r['timely'])+'/'+str(r['fp']) for r in rows))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
