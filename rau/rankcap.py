"""Projection in the two query directions used by E's filtered evaluator."""
import numpy as np


def project(rows, target, data):
    from legacy_method import masks, queries

    facts = [r["q"] for r in rows if r["direction"] == "rhs"]
    ids = queries(facts, data["num_rels"])
    expected = [(q, side) for side in ("rhs", "lhs") for q in facts]
    if [(r["q"], r["direction"]) for r in rows] != expected:
        raise ValueError("Unexpected bidirectional query order")
    lo, hi = (np.asarray(x) for x in target)
    if lo.shape != (len(rows),) or hi.shape != lo.shape:
        raise ValueError("Unexpected interval shape")
    if not all(np.issubdtype(x.dtype, np.integer) for x in (lo, hi)) or np.any(lo < 1) or np.any(hi < lo):
        raise ValueError("Invalid input interval")
    N = data["num_nodes"]
    blocked = masks(ids, data["filters"], data["num_rels"])
    # masks() returns unique IDs, including the answer. The answer remains rankable.
    if any(not b or b[0] < 0 or b[-1] >= N for b in blocked):
        raise ValueError("Entity mask out of range")
    cap = np.asarray([N + 1 - len(b) for b in blocked], dtype=np.int64)
    new_lo, new_hi = np.minimum(lo, cap), np.minimum(hi, cap)
    changes = []
    for i in np.flatnonzero(hi > cap):
        q, side = expected[i]
        changes.append(dict(zip(("s","r","o","t"), map(int, q))) |
                       dict(direction=side, query_index=int(i), maximum_rank=int(cap[i]),
                            raw_lo=int(lo[i]), raw_hi=int(hi[i]),
                            lo=int(new_lo[i]), hi=int(new_hi[i]), lower_unreachable=bool(lo[i] > cap[i])))
    return (new_lo, new_hi), changes

