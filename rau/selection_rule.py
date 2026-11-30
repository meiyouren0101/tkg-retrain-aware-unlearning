"""Shared V validation selection contract for a single setting and method (also IG)."""
from fractions import Fraction

RULE = "V-VAL-1"

def number(value, low=0, high=None):
    if value is None or isinstance(value, bool):
        raise ValueError("Missing or invalid metric")
    result = Fraction(str(value))
    if result < low or (high is not None and result > high):
        raise ValueError("Metric out of range")
    return result

def choose(expected_ref_ids, reference_mrr, ordered_grid, measurements):
    """IDs in ordered_grid must follow the method's prespecified tie order.
    measurements[id] contains request, original_seed, status, dev_valid_mrr, dev_gap.
    """
    ids, grid = tuple(expected_ref_ids), tuple(ordered_grid)
    if not ids or len(set(ids)) != len(ids) or not grid or len(set(grid)) != len(grid):
        raise ValueError("Expected nonempty unique reference and configuration IDs")
    if set(reference_mrr) - set(ids) or set(measurements) - set(grid):
        raise ValueError("Unexpected reference or configuration")
    pending = {"rule": RULE, "status": "INCOMPLETE", "selected": None}
    if any(reference_mrr.get(k) is None for k in ids):
        return pending
    reference = sum(number(reference_mrr[k], high=1) for k in ids) / len(ids)
    feasible = []
    for order, key in enumerate(grid):
        row = measurements.get(key)
        if row is None:
            return pending
        if row.get("request") != "dev" or row.get("original_seed") != 0:
            raise ValueError("Expected the dev request and original seed 0")
        if row.get("status") == "DIVERGED":
            continue
        if row.get("status") != "OK" or row.get("dev_valid_mrr") is None or row.get("dev_gap") is None:
            return pending
        delta = number(row["dev_valid_mrr"], high=1) - reference
        gap = number(row["dev_gap"])
        if abs(delta) <= Fraction(1, 100):
            feasible.append((gap, order, key))
    return {"rule": RULE, "status": "SELECTED" if feasible else "NO_FEASIBLE",
            "selected": min(feasible)[2] if feasible else None,
            "reference_mean": float(reference)}
