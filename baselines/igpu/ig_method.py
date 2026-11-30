"""IGPU-direct update. Inputs are original weights and training facts only."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / 'igpu_source'))
try:
    from proxy_core import RetainedFeatures
finally:
    sys.path.pop(0)


def stream(seed, tag):
    return int.from_bytes(hashlib.sha256(f'IG-direct/{seed}/{tag}'.encode()).digest()[:8], 'little')


def midrank(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if not len(counts):
        raise ValueError('Empty percentile population')
    return ((np.cumsum(counts) - counts / 2) / len(values))[inverse]


def inferability(deleted, retained):
    """Project R to unique triples. Each deleted event retains its query weight."""
    projection = {tuple(map(int, row[:3])) for row in retained}
    extractor = RetainedFeatures(sorted((h, 2 * r, t) for h, r, t in projection))
    forward = [(int(h), 2 * int(r), int(t)) for h, r, t, _ in deleted]
    reverse = [(t, r + 1, h) for h, r, t in forward]
    raw = np.asarray([extractor.row(q) for q in forward + reverse], dtype=np.float64)
    percentiles = np.column_stack([midrank(raw[:, j]) for j in range(5)])
    percentiles[:, 2] = 1 - percentiles[:, 2]
    scores = percentiles.mean(axis=1)
    n = len(forward)
    direction_q = np.concatenate([midrank(scores[:n]), midrank(scores[n:])])
    present = np.asarray([tuple(map(int, row[:3])) in projection for row in deleted])
    return dict(scores=scores, weights=2 * (1 - direction_q), present=np.tile(present, 2), raw=raw)


def hash_rows(rows):
    return hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()


@dataclass
class RequestPlan:
    positives: list
    eligible: np.ndarray
    retained: list
    replay: list
    neighbors: set
    infer: dict
    audit: dict


def prepare(deleted, retained, seed, replay_cap=20_000):
    d = [tuple(map(int, row)) for row in deleted]
    r = sorted(tuple(map(int, row)) for row in retained)
    if not d or not r or set(d) & set(r) or len(set(d)) != len(d):
        raise ValueError('Request must be nonempty, unique and disjoint from R')
    # Original KBS input designates one side per fact, then augments both ways.
    side_rng = random.Random(stream(seed, 'designated-side'))
    heads = [bool(side_rng.getrandbits(1)) for _ in d]
    endpoints = {q[0 if head else 2] for q, head in zip(d, heads)}
    replay = [q for q in r if q[0] in endpoints or q[2] in endpoints]
    neighbors = {q[2] for q in replay if q[0] in endpoints} | {q[0] for q in replay if q[2] in endpoints}
    if len(replay) > replay_cap:
        replay = sorted(random.Random(stream(seed, 'replay-pool')).sample(replay, replay_cap))
    already_replayed = set(replay)

    same_r, same_rt, fresh_r, fresh_rt, aligned = (defaultdict(list) for _ in range(5))
    for q in r:
        h, rel, t, time = q
        same_r[rel].append(q)
        same_rt[rel, time].append(q)
        if q not in already_replayed:
            fresh_r[rel].append(q)
            fresh_rt[rel, time].append(q)
            aligned[rel, time, False, h].append(q)
            aligned[rel, time, True, t].append(q)
    groups = defaultdict(list)
    counts = Counter()
    positives = [None] * len(d)
    omitted = []
    align_rng = random.Random(stream(seed, 'aligned-positive'))
    fallback_rng = {side: random.Random(stream(seed, f'fallback-{side}')) for side in (False, True)}
    for i, ((h, rel, t, time), head) in enumerate(zip(d, heads)):
        choices = aligned.get((rel, time, head, t if head else h))
        if choices:
            positives[i] = align_rng.choice(choices)
            groups[rel, head, time].append(i)
            counts['aligned_before_shuffle'] += 1
            continue
        pools = [('same_time_unreplayed', fresh_rt.get((rel, time))),
                 ('same_time_all', same_rt.get((rel, time))),
                 ('cross_time_unreplayed', fresh_r.get(rel)), ('cross_time_all', same_r.get(rel))]
        source, choices = next(((name, pool) for name, pool in pools if pool), ('omitted', None))
        counts[source] += 1
        if choices:
            positives[i] = fallback_rng[head].choice(choices)
        else:
            omitted.append(i)
    shuffle_rng = random.Random(stream(seed, 'positive-permutation'))
    for _, group in sorted(groups.items()):
        candidates = [positives[i] for i in group]
        shuffle_rng.shuffle(candidates)
        for i, q in zip(group, candidates):
            positives[i] = q
    eligible = np.asarray([i for i, q in enumerate(positives) if q is not None], dtype=np.int64)
    valid_targets = [positives[i] for i in eligible]
    retained_set = set(r)
    if any(q not in retained_set or q[1] != d[i][1] for i, q in zip(eligible, valid_targets)):
        raise ValueError('Positive target must be an observed same-relation retained fact')
    same_context = sum(positives[i][3] == d[i][3] and positives[i][2 if heads[i] else 0] == d[i][2 if heads[i] else 0]
                       for i in eligible)
    infer = inferability(d, r)
    audit = dict(deleted_facts=len(d), retained_facts=len(r), boundary_replay_facts=len(replay),
                 distill_entities=len(neighbors), target_sources=dict(counts),
                 omitted_forward_indices=omitted, omitted_fraction=len(omitted) / len(d),
                 same_context_after_shuffle=same_context, target_sha256=hash_rows(valid_targets),
                 all_targets_retained=True, projection_present_queries=int(infer['present'].sum()),
                 projection_present_fraction=float(infer['present'].mean()))
    return RequestPlan(valid_targets, eligible, r, replay, neighbors, infer, audit)


def scale_from_scores(positive, negative):
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    if not positive.size or positive.shape != negative.shape or not np.isfinite([positive, negative]).all():
        raise ValueError('Scale calibration requires finite paired scores')
    gap = float(np.median(np.abs(positive - negative)))
    if not math.isfinite(gap) or gap <= 0 or not math.isfinite(8 / gap):
        raise ValueError('Scale calibration nonpositive or nonfinite; preserve failure')
    return dict(pairs=int(positive.size), positive_center=float(np.median(positive)),
                native_margin=gap, canonical_margin=8., score_multiplier=8. / gap)


def calibrate(adapter, retained, samples, seed):
    r = sorted(set(retained))
    rng = np.random.default_rng(stream(seed, 'scale-calibration'))
    ids = np.sort(rng.choice(len(r), size=min(samples, len(r)), replace=False))
    positive = adapter.directed([r[i] for i in ids]).cpu().numpy()
    # Calibration contrasts each observed query against a randomly selected
    # unobserved answer in R, using no validation/test queries or rank labels.
    answers = defaultdict(set)
    for h, rel, t, time in r:
        answers[h, rel, time].add(t)
        answers[t, rel + adapter.n_relations, time].add(h)
    negative = positive.copy()
    keep = np.ones(len(negative), dtype=bool)
    for i, (h, rel, t, time) in enumerate(positive):
        known = answers[h, rel, time]
        if len(known) == adapter.n_entities:
            keep[i] = False
            continue
        for _ in range(32):
            entity = int(rng.integers(adapter.n_entities))
            if entity not in known:
                break
        else:
            entity = int(rng.choice([e for e in range(adapter.n_entities) if e not in known]))
        negative[i, 2] = entity
    p, n = positive[keep], negative[keep]
    params = adapter.parameters()
    with torch.no_grad():
        def score(rows):
            return np.concatenate([adapter.score(params, rows[i:i + 1024]).detach().double().cpu().numpy()
                                   for i in range(0, len(rows), 1024)]) if len(rows) else np.array([])
        value = scale_from_scores(score(p), score(n))
    return dict(value, seed=seed, requested_facts_per_direction=samples, retained_facts=len(r),
                omitted_saturated_queries=int((~keep).sum()), positives_sha256=hash_rows(p), negatives_sha256=hash_rows(n))


class GradientGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weights):
        ctx.save_for_backward(weights)
        return values.view_as(values)

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.saved_tensors[0], None


def deletion_terms(pos, deleted, random_negative, teacher_pos, teacher_deleted, weights):
    gated = GradientGate.apply(deleted, weights)
    mean_negative = (gated + random_negative.sum(dim=1)) / 10
    margin = F.relu(8 - pos + mean_negative).mean() / 11
    deleted_logp = GradientGate.apply(F.logsigmoid(deleted), weights)
    delta = F.logsigmoid(pos) - F.logsigmoid(teacher_pos) - deleted_logp + F.logsigmoid(teacher_deleted)
    return margin, -0.1 * F.logsigmoid(delta).mean()


def repair_budget(retained_count, batch_size, scale):
    batches = (2 * retained_count + batch_size - 1) // batch_size
    return math.floor(Fraction(238, 100) * Fraction(str(scale)) * batches + Fraction(1, 2))


def corrupt(rows, count, n_entities, rng):
    negative = np.repeat(rows[:, None, :], count, axis=1)
    replacements = rng.integers(n_entities, size=negative.shape[:2])
    heads = rng.random(negative.shape[:2]) < 0.5
    negative[..., 0] = np.where(heads, replacements, negative[..., 0])
    negative[..., 2] = np.where(heads, negative[..., 2], replacements)
    return negative.reshape(-1, 4)


def unlearn(adapter, deleted, plan, cfg, scale, seed):
    model = adapter.model
    params = adapter.parameters()
    if len(plan.audit['omitted_forward_indices']) * 1000 > len(deleted):
        return dict(status='TARGET_POOL_UNAVAILABLE', target_audit=plan.audit)
    teacher = {name: value.detach().clone() for name, value in params.items()}
    positive = adapter.directed(plan.positives).cpu().numpy()
    negative = adapter.directed([deleted[i] for i in plan.eligible]).cpu().numpy()
    retained = adapter.directed(plan.retained).cpu().numpy()
    replay = adapter.directed(plan.replay).cpu().numpy()
    ids = np.concatenate([plan.eligible, plan.eligible + len(deleted)])
    c = cfg['gate_scale']
    weights = torch.as_tensor(plan.infer['weights'][ids] * c, device=adapter.device, dtype=next(iter(params.values())).dtype)
    if not 0 < c <= 2:
        raise ValueError('Deletion weight outside KBS envelope')

    def score(table, rows):
        return (adapter.score(table, rows) - scale['positive_center']) * scale['score_multiplier']

    def update(optimizer, loss):
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('DIVERGED: IGPU loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    def margin_step(optimizer, rows, rng):
        p = score(params, rows)
        n = score(params, corrupt(rows, 10, adapter.n_entities, rng)).reshape(len(rows), 10)
        update(optimizer, F.relu(8 - p + n.mean(dim=1)).mean() / 11)

    def batches(order):
        for start in range(0, len(order), cfg['batch_size']):
            yield order[start:start + cfg['batch_size']]

    model.train()
    delete_opt = torch.optim.Adam(params.values(), lr=cfg['lr'], foreach=False)
    main_rng = np.random.default_rng(stream(seed, 'main-minibatches'))
    replay_rng = np.random.default_rng(stream(seed, 'replay-minibatches'))
    repair_rng = np.random.default_rng(stream(seed, 'repair-minibatches'))
    main_steps = replay_steps = 0
    for _ in range(cfg['epochs']):
        for batch in batches(main_rng.permutation(len(positive))):
            pp, dd = positive[batch], negative[batch]
            p = score(params, pp)
            d = score(params, dd)
            rnd = score(params, corrupt(pp, 9, adapter.n_entities, main_rng)).reshape(len(batch), 9)
            with torch.no_grad():
                tp, td = score(teacher, pp), score(teacher, dd)
            margin, preference = deletion_terms(p, d, rnd, tp, td, weights[batch.tolist()])
            distill = adapter.distill(params, teacher, plan.neighbors)
            update(delete_opt, margin + preference + 0.001 * distill)
            main_steps += 1
        for batch in batches(replay_rng.permutation(len(replay))):
            margin_step(delete_opt, replay[batch], replay_rng)
            replay_steps += 1
    del delete_opt, teacher
    repair_opt = torch.optim.Adam(params.values(), lr=cfg['repair_lr'], foreach=False)
    limit = repair_budget(len(retained) // 2, cfg['batch_size'], cfg['repair_scale'])
    steps = 0
    while steps < limit:
        for batch in batches(repair_rng.permutation(len(retained))):
            margin_step(repair_opt, retained[batch], repair_rng)
            steps += 1
            if steps == limit:
                break
    if any(not bool(torch.isfinite(p).all()) for p in params.values()):
        raise FloatingPointError('DIVERGED: IGPU weights')
    return dict(status='OK', main_steps=main_steps, replay_steps=replay_steps, repair_steps=steps,
                target_audit=plan.audit, native_margin=scale['native_margin'])
