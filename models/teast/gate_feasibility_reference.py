"""CPU feasibility: can data-side features on the retained set predict per-query retrain log-rank?"""
import csv, json, math, sys, statistics as st
from collections import defaultdict
S = "/tmp/claude-0/-home-claude/045fade8-ab65-58b9-85ab-50a8914cb107/scratchpad"
TRAIN = f"{S}/r6/tkg_unlearning_phase0_v1_job/cpu_results/tkbc_ICEWS14_n_delta.tsv"
R1 = f"{S}/r1"
train = [tuple(int(x[k]) for k in ("s", "r", "o", "t")) for x in csv.DictReader(open(TRAIN), delimiter="\t")]

def dset_quads(name):
    return {tuple(int(x[k]) for k in ("s", "r", "o", "t")) for x in csv.DictReader(open(f"{R1}/deletions/{name}.tsv"), delimiter="\t")}

def index(retained):
    I = dict(pair=defaultdict(list), sro=defaultdict(list), sr=defaultdict(set), ro=defaultdict(set),
             srt=defaultdict(list), rot=defaultdict(list), deg=defaultdict(int), pairrel=defaultdict(set))
    for s, r, o, t in retained:
        I["pair"][frozenset((s, o))].append(t)
        I["pairrel"][(s, o)].add(r)
        I["sro"][(s, r, o)].append(t)
        I["sr"][(s, r)].add(o); I["ro"][(r, o)].add(s)
        I["srt"][(s, r)].append(t); I["rot"][(r, o)].append(t)
        I["deg"][s] += 1; I["deg"][o] += 1
    return I

def near(ts, t):
    return min((abs(x - t) for x in ts), default=None)

def lg(x):
    return math.log1p(x)

def features(q, direction, I, use_time=True):
    s, r, o, t = q
    n_R = len(I["sro"][(s, r, o)])
    d_R = near(I["sro"][(s, r, o)], t)
    pair_ts = I["pair"][frozenset((s, o))]
    d_pair = near(pair_ts, t)
    other_rel = len(I["pairrel"][(s, o)] - {r}) + len(I["pairrel"][(o, s)] - {r})
    inv = len(I["sro"][(o, r, s)])
    if direction == "rhs":
        comp = len(I["sr"][(s, r)] - {o}); query_ts = I["srt"][(s, r)]; deg_ans = I["deg"][o]; deg_q = I["deg"][s]
    else:
        comp = len(I["ro"][(r, o)] - {s}); query_ts = I["rot"][(r, o)]; deg_ans = I["deg"][s]; deg_q = I["deg"][o]
    q_near = sum(1 for x in query_ts if abs(x - t) <= 7)
    f = {
        "bias": 1.0,
        "log_pair": lg(len(pair_ts)), "log_otherrel": lg(other_rel), "log_inv": lg(inv),
        "log_comp": lg(comp), "log_degans": lg(deg_ans), "log_degq": lg(deg_q), "log_qnear": lg(q_near),
        "has_pair": 1.0 if pair_ts else 0.0,
    }
    if use_time:
        f.update({
            "log_nR": lg(n_R), "has_rep": 1.0 if n_R else 0.0,
            "rep_near": 1.0 / (1.0 + d_R) if d_R is not None else 0.0,
            "pair_near": 1.0 / (1.0 + d_pair) if d_pair is not None else 0.0,
            "log_dR": lg(d_R) if d_R is not None else 0.0,
        })
    return f

def load_rows(stage):
    rows = list(csv.DictReader(open(f"{R1}/{stage}/facts.csv")))
    out = []
    for x in rows:
        q = tuple(int(x[k]) for k in ("s", "r", "o", "t"))
        out.append(dict(q=q, dir=x["direction"], n_R=int(x["n_R"]), mu=float(x["retrain_log_mean"]),
                        lo=float(x["retrain_log_lower"]), hi=float(x["retrain_log_upper"]),
                        ranks=json.loads(x["retrain_ranks"])))
    return out

def solve(A, b):
    n = len(A); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c])); M[c], M[p] = M[p], M[c]
        for i in range(n):
            if i != c and M[c][c]:
                f = M[i][c] / M[c][c]
                for j in range(c, n + 1): M[i][j] -= f * M[c][j]
    return [M[i][n] / M[i][i] for i in range(n)]

def ridge(X, y, lam=1.0):
    k = len(X[0]); A = [[sum(x[i] * x[j] for x in X) + (lam if i == j and i > 0 else 0) for j in range(k)] for i in range(k)]
    b = [sum(x[i] * yy for x, yy in zip(X, y)) for i in range(k)]
    return solve(A, b)

def spearman(a, b):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
            for k in range(i, j + 1): r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rk(a), rk(b); ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))

def covered(logrank, row):
    return row["lo"] - 1e-9 <= logrank <= row["hi"] + 1e-9

def place(mu):  # integer rank the method would aim for
    return math.log(max(1, round(math.exp(mu))))

def grp(n):
    return "0" if n == 0 else "1-5" if n <= 5 else ">=6"

sets = {"dev": "dev_FT_g0_s0", "event_0.01": "formal_event_0.01_FT_s0", "event_0.05": "formal_event_0.05_FT_s0",
        "pattern_0.01": "formal_pattern_0.01_FT_s0", "pattern_0.05": "formal_pattern_0.05_FT_s0"}
train_set = set(train)
data = {}
for name, stage in sets.items():
    D = dset_quads(name); I = index([q for q in train if q not in D]); rows = load_rows(stage)
    for row in rows:
        row["f_time"] = features(row["q"], row["dir"], I, True)
        row["f_static"] = features(row["q"], row["dir"], I, False)
    data[name] = rows
    assert all(r["q"] in D for r in rows)

def fit(kind, lam=1.0):
    keys = list(data["dev"][0][kind].keys())
    X = [[r[kind][k] for k in keys] for r in data["dev"]]; y = [r["mu"] for r in data["dev"]]
    w = ridge(X, y, lam)
    return lambda r: sum(wi * r[kind][k] for wi, k in zip(w, keys)), dict(zip(keys, w))

pred_time, w_time = fit("f_time"); pred_static, w_static = fit("f_static")
calib_median = st.median(r["mu"] for r in data["dev"])
strategies = {
    "do_nothing(rank 1)": lambda r: 0.0,
    "constant(dev median)": lambda r: calib_median,
    "static gate": pred_static,
    "time gate": pred_time,
    "oracle(mean)": lambda r: r["mu"],
}
report = {"weights_time": w_time, "weights_static": w_static, "results": {}}
for name in ("dev", "event_0.01", "event_0.05", "pattern_0.01", "pattern_0.05"):
    rows = data[name]; res = {}
    for sname, fn in strategies.items():
        preds = [fn(r) for r in rows]
        cov = [covered(place(p), r) for p, r in zip(preds, rows)]
        by = defaultdict(list)
        for c, r in zip(cov, rows): by[grp(r["n_R"])].append(c)
        res[sname] = dict(cover=round(st.mean(cov), 3),
                          by_nR={g: round(st.mean(v), 3) for g, v in sorted(by.items())},
                          abs_err=round(st.mean(abs(p - r["mu"]) for p, r in zip(preds, rows)), 3),
                          spearman=None if sname.startswith(("do_", "constant")) else round(spearman(preds, [r["mu"] for r in rows]), 3))
    report["results"][name] = dict(n=len(rows), **res)
json.dump(report, open(f"{S}/gate/feasibility.json", "w"), indent=1)
for name, res in report["results"].items():
    print(f"== {name} (N={res['n']})")
    for sname in strategies:
        v = res[sname]
        print(f"  {sname:22} cover {v['cover']:.3f}  by n_R {v['by_nR']}  |err| {v['abs_err']:.2f}  rho {v['spearman']}")
print("time-gate weights:", {k: round(v, 3) for k, v in w_time.items()})

# --- band-gated placement: start at rank 1 (log 0); only move if 0 is outside the predicted band,
#     and then stop at the band's nearer edge (what a band loss starting from the memorised rank does).
print("\n== band-gated placement (sigma = dev residual SD per n_R group)")
resid = defaultdict(list)
for r in data["dev"]: resid[grp(r["n_R"])].append(r["mu"] - pred_time(r))
sig = {g: st.pstdev(v) for g, v in resid.items()}
print("sigma by group:", {g: round(v, 2) for g, v in sig.items()})
band_rows = {}
for z in (0.0, 0.5, 1.0, 1.5):
    line = []
    for name in ("dev", "event_0.01", "event_0.05", "pattern_0.01", "pattern_0.05"):
        rows = data[name]; cov = []; by = defaultdict(list); moved = 0
        for r in rows:
            mu = pred_time(r); s_ = sig[grp(r["n_R"])]; lo = mu - z * s_
            target = 0.0 if lo <= 0 else place(lo)
            moved += target > 0
            c = covered(target, r); cov.append(c); by[grp(r["n_R"])].append(c)
        band_rows[(z, name)] = dict(cover=round(st.mean(cov), 3), by={g: round(st.mean(v), 3) for g, v in sorted(by.items())}, moved=round(moved / len(rows), 3))
        line.append(f"{name}: {st.mean(cov):.3f} {dict((g, round(st.mean(v),2)) for g, v in sorted(by.items()))} moved {moved/len(rows):.2f}")
    print(f" z={z}:\n   " + "\n   ".join(line))
json.dump({f"{z}|{n}": v for (z, n), v in band_rows.items()}, open(f"{S}/gate/band_gated.json", "w"), indent=1)

print("\n== same band-gated rule for both gates (each with its own dev residual sigma), z chosen on dev")
def band_eval(pred, z, name):
    res = defaultdict(list)
    for r in data["dev"]: res[grp(r["n_R"])].append(r["mu"] - pred(r))
    sg = {g: st.pstdev(v) for g, v in res.items()}
    rows = data[name]; cov = []; by = defaultdict(list)
    for r in rows:
        lo = pred(r) - z * sg[grp(r["n_R"])]
        t = 0.0 if lo <= 0 else place(lo)
        c = covered(t, r); cov.append(c); by[grp(r["n_R"])].append(c)
    return st.mean(cov), {g: round(st.mean(v), 2) for g, v in sorted(by.items())}
final = {}
for gname, pred in (("static", pred_static), ("time", pred_time)):
    zbest = max((0.0, 0.25, 0.5, 0.75, 1.0, 1.5), key=lambda z: band_eval(pred, z, "dev")[0])
    print(f" {gname}: z*={zbest}")
    for name in ("dev", "event_0.01", "event_0.05", "pattern_0.01", "pattern_0.05"):
        c, by = band_eval(pred, zbest, name); final[(gname, name)] = (round(c, 3), by)
        print(f"   {name}: {c:.3f} {by}")
json.dump({f"{g}|{n}": v for (g, n), v in final.items()}, open(f"{S}/gate/final_band.json", "w"), indent=1)
