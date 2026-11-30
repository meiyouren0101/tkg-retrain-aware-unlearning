"""CPU-only, deterministic constrained sampling and calendar-day annotations."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date
import math
from pathlib import Path
import pickle
import random
from common import ROOT, config, digest, emit, table

N_BINS = ('0', '1-5', '6-20', '>20')
P_BINS = ('1', '2-5', '6-20', '>20')
D_BINS = ('<=7', '8-30', '31-180', '>180', 'inf')
FIELDS = ('s', 'r', 'o', 't', 'n', 'Δ', 'n_R', 'Δ_R')


def nbin(n):
    return N_BINS[bisect_left((0, 5, 20), n)]


def pbin(n):
    return P_BINS[bisect_left((1, 5, 20), n)]


def dbin(delta):
    return 'inf' if delta == 'inf' else D_BINS[bisect_left((7, 30, 180), delta)]


def load_data(c):
    folder = ROOT / c['data']['directory']
    data = {s: [tuple(map(int, q)) for q in pickle.loads((folder / (s + '.pickle')).read_bytes())]
            for s in ('train', 'valid', 'test')}
    days = {int(i): date.fromisoformat(d).toordinal() for d, i in
            (line.split() for line in (folder / 'ts_id').read_text().splitlines())}
    if c.get('is_smoke'):
        rng = random.Random(c['seeds']['sampling'])
        data['train'] = sorted(rng.sample(data['train'], round(len(data['train']) * c['smoke']['train_fraction'])))
    return data, days


def annotations(queries, reference, days):
    grouped = defaultdict(list)
    for s, r, o, t in reference:
        grouped[s, r, o].append(days[t])
    grouped = {k: sorted(v) for k, v in grouped.items()}
    result = []
    for q in queries:
        day = days[q[3]]
        others = [t for t in grouped.get(q[:3], []) if t != day]
        result.append((len(others), min((abs(t-day) for t in others), default='inf')))
    return result


class Constraint:
    def __init__(self, train):
        self.train = train
        self.entity = Counter(x for q in train for x in set((q[0], q[2])))
        self.relation = Counter(q[1] for q in train)
        self.removed = set()

    def remove(self, indices, commit=True):
        indices = set(indices)
        e = Counter(x for i in indices for x in set((self.train[i][0], self.train[i][2])))
        r = Counter(self.train[i][1] for i in indices)
        if indices & self.removed or any(self.entity[x] <= n for x, n in e.items()) or any(self.relation[x] <= n for x, n in r.items()):
            return False
        if commit:
            self.entity.subtract(e)
            self.relation.subtract(r)
            self.removed.update(indices)
        return True


def quotas(total, population, mode):
    keys = list(population)
    if mode == 'equal':
        return {k: total // len(keys) + (i < total % len(keys)) for i, k in enumerate(keys)}
    if mode != 'proportional':
        raise ValueError(mode)
    size = sum(population.values())
    exact = {k: total * population[k] / size if size else 0 for k in keys}
    out = {k: math.floor(exact[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(exact[k]-out[k]), keys.index(k)))[:total-sum(out.values())]:
        out[k] += 1
    return out


def groups(train):
    out = defaultdict(list)
    for i, q in enumerate(train):
        out[q[:3]].append(i)
    return dict(sorted(out.items()))


def event_mode(c, name):
    modes = c['deletion']['event_stratification']
    mode = modes[name]
    if mode not in ('equal', 'proportional'):
        raise ValueError('Unknown event stratification: '+str(mode))
    return mode


def event_sample(train, days, target, seed, mode='equal', exclude=()):
    rng, excluded = random.Random(seed), set(exclude)
    all_groups = groups(train)
    stats = annotations(train, train, days)
    pools = {b: [] for b in N_BINS}
    constraint = Constraint(train)
    eligible = Counter()
    eligible_quads = Counter()
    individual_skips = Counter()
    for _, ids in all_groups.items():
        candidates = [i for i in ids if i not in excluded]
        b = nbin(stats[ids[0]][0])
        valid = [i for i in candidates if constraint.remove([i], commit=False)]
        if valid:
            pools[b].append(rng.choice(valid))
            eligible[b] += 1
            eligible_quads[b] += len(valid)
        elif candidates:
            individual_skips[b] += 1
    wants = quotas(target, {b: eligible_quads[b] for b in N_BINS}, mode)
    selected, skips, selected_counts = [], Counter(), Counter()
    for b, pool in pools.items():
        rng.shuffle(pool)
        for i in pool:
            if selected_counts[b] >= wants[b]:
                break
            if constraint.remove([i]):
                selected.append(i)
                selected_counts[b] += 1
            else:
                skips[b] += 1
    return sorted(selected), dict(target=target, actual=len(selected), stratification=mode, requested_by_bin=wants,
                                  eligible_triples_by_bin=dict(eligible),
                                  eligible_quadruples_by_bin=dict(eligible_quads),
                                  proportional_basis='individually_eligible_quadruples',
                                  individual_constraint_skips=dict(individual_skips),
                                  cumulative_constraint_skips=dict(skips),
                                  actual_by_bin=dict(Counter(nbin(stats[i][0]) for i in selected)))


def pattern_sample(train, target, seed, tolerance=0.05, policy='equal_fact_budget'):
    if policy != 'equal_fact_budget':
        raise ValueError('Unimplemented/undecided pattern allocation: ' + policy)
    rng, constraint = random.Random(seed), Constraint(train)
    pools = {b: [] for b in P_BINS}
    for triple, ids in groups(train).items():
        pools[pbin(len(ids))].append(ids)
    for pool in pools.values():
        rng.shuffle(pool)
    # Equal fact budget is an explicit proposed convention. A closest feasible
    # whole triple is used; final fill minimizes distance without splitting it.
    budgets = quotas(target, {b: sum(map(len, p)) for b, p in pools.items()}, 'equal')
    selected, used, skipped, counts = [], set(), Counter(), Counter()
    for b, pool in pools.items():
        for ids in pool:
            if abs(counts[b]+len(ids)-budgets[b]) > abs(counts[b]-budgets[b]):
                continue
            if constraint.remove(ids):
                selected.extend(ids)
                used.add(tuple(ids))
                counts[b] += len(ids)
            else:
                skipped[b] += 1
    # Prefer bins with the greatest deficit, maintaining whole-pattern deletion.
    remaining = [(b, ids) for b, pool in pools.items() for ids in pool if tuple(ids) not in used]
    while len(selected) < target and remaining:
        remaining.sort(key=lambda item: (abs(len(selected)+len(item[1])-target), counts[item[0]]-budgets[item[0]]))
        b, ids = remaining.pop(0)
        if abs(len(selected)+len(ids)-target) > abs(len(selected)-target):
            break
        if constraint.remove(ids):
            selected.extend(ids)
            counts[b] += len(ids)
        else:
            skipped[b] += 1
    aligned = abs(len(selected)-target) <= target*tolerance
    return sorted(selected), dict(target=target, actual=len(selected), aligned=aligned, tolerance=tolerance,
                                  policy=policy, requested_fact_budget=budgets,
                                  actual_by_pattern_bin=dict(counts), constraint_skips=dict(skipped),
                                  available_triples_by_bin={b: len(p) for b,p in pools.items()})


def write_set(out, name, train, days, indices, info):
    deleted = [train[i] for i in indices]
    removed = set(indices)
    retained = [q for i,q in enumerate(train) if i not in removed]
    original, kept = annotations(deleted, train, days), annotations(deleted, retained, days)
    rows = [(*q, *n, *r) for q,n,r in zip(deleted, original, kept)]
    path = out / (name + '.tsv')
    table(path, FIELDS, rows, '\t')
    sha = digest(path)
    path.with_suffix('.tsv.sha256').write_text(sha+'  '+path.name+'\n', encoding='ascii')
    info.update(name=name, sha256=sha, indices=indices, size=len(indices))
    emit(out / (name + '.json'), info)
    for label, stats in (('original',original), ('retained',kept)):
        counts = Counter((nbin(n),dbin(d)) for n,d in stats)
        table(out/(name+'_'+label+'_bins.csv'), ('n_bin',*D_BINS),
              [(b,*(counts[b,d] for d in D_BINS)) for b in N_BINS])
    if name.startswith('pattern_'):
        full=groups(train)
        chosen=Counter(pbin(len(full[q])) for q in {x[:3] for x in deleted})
        table(out/(name+'_pattern_bins.csv'),('occurrence_bin','available_triples','selected_triples','selected_quadruples'),
              [(b,info['available_triples_by_bin'].get(b,0),chosen[b],info['actual_by_pattern_bin'].get(b,0)) for b in P_BINS])
    return info


def generate(c, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data, days = load_data(c)
    train = data['train']
    result, union = [], set()
    for number, fraction in enumerate(c['deletion']['fractions']):
        name = f'event_{fraction:g}'
        ids, info = event_sample(train, days, round(len(train)*fraction), c['seeds']['deletion']+number,
                                 event_mode(c,name))
        result.append(write_set(out, name, train, days, ids, info))
        union.update(ids)
        pattern, info = pattern_sample(train, len(ids), c['seeds']['deletion']+c['seeds']['pattern_offset']+number,
                                       c['deletion']['alignment_tolerance'], c['deletion']['pattern_stratification'])
        result.append(write_set(out, f'pattern_{fraction:g}', train, days, pattern, info))
        union.update(pattern)
    dev, info = event_sample(train, days, round(len(train)*c['deletion']['dev_fraction']),
                             c['seeds']['deletion']+c['seeds']['development_offset'], event_mode(c,'dev'), union)
    assert not set(dev) & union
    result.append(write_set(out, 'dev', train, days, dev, info))
    if not dev:
        raise ValueError('Development set is empty; no baseline tuning is possible')
    emit(out/'manifest.json', {'sets':result, 'train_size':len(train), 'config':c})
    # Actual per-bin supply, including the one-quadruple-per-triple ceiling.
    stats = annotations(train,train,days)
    gr = groups(train)
    individual = Constraint(train)
    supply = []
    for b in N_BINS:
        ids = [i for i,x in enumerate(stats) if nbin(x[0]) == b]
        triple_ids = [v for v in gr.values() if nbin(stats[v[0]][0]) == b]
        eligible = sum(any(individual.remove([i],commit=False) for i in v) for v in triple_ids)
        supply.append((b,len(ids),len(triple_ids),eligible))
    table(out/'available_bins.csv', ('n_bin','quadruples','unique_triples','individually_eligible_triples'), supply)
    audit_fields=('name','stratification','requested_quadruples','actual_quadruples','shortfall','alignment_difference','pattern_aligned',
                  'bin_basis','bin1','bin2','bin3','bin4','bin1_actual','bin2_actual','bin3_actual','bin4_actual','sha256')
    audit=[]
    for s in result:
        pattern=s['name'].startswith('pattern_')
        bins=P_BINS if pattern else N_BINS
        counts=s['actual_by_pattern_bin'] if pattern else s['actual_by_bin']
        audit.append((s['name'],s.get('stratification',s.get('policy')),s['target'],s['size'],max(0,s['target']-s['size']),
                      s['size']-s['target'],s.get('aligned'),'triple_occurrences' if pattern else 'n',*bins,
                      *(counts.get(b,0) for b in bins),s['sha256']))
    table(out/'deletion_audit.csv',audit_fields,audit)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config')
    p.add_argument('--out',default='prepared')
    a=p.parse_args()
    generate(config(a.config), ROOT/a.out)
