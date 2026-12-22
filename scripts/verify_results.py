"""Run with Python and SciPy, from a checkout of the archived results."""

import csv, hashlib, json, statistics as st
from pathlib import Path
from itertools import product
from math import isfinite, isclose
from scipy.stats import spearmanr, wilcoxon

R = Path(__file__).resolve().parents[1]
D = R / "data/21_formal128"


def read(p):
    return json.loads(p.read_text())


manifest = read(D / "manifest.json")
for p, h in manifest["hashes"].items():
    assert hashlib.sha256((R / p).read_bytes()).hexdigest() == h
search = read(D / "selection_manifest.json")
for path, h in search["source_sha256"].items():
    assert hashlib.sha256((R / path).read_bytes()).hexdigest() == h, path
assert (search["epochs"], search["n_seeds"], search["seed_base"]) == (250, 5, 7100)
assert (
    manifest["seed_base"],
    manifest["epochs"],
    manifest["n_seeds"],
    manifest["batch_size"],
    manifest["init_scale"],
) == (22100, 500, 10, 64, 0.25)
assert len({tuple(k) for k in manifest["keys"]}) == 10


def parts(s):
    return tuple(map(int, s.split("-")))


def comps(n):
    if not n:
        yield ()
    for i in range(1, n + 1):
        for t in comps(n - i):
            yield (i,) + t


all8 = set(comps(8))
base = (1,) * 8
sub = {s for s in all8 if len(s) <= 4} | {base}
tasks = ["burgers_pde", "mackey_glass"]
grid = {0.005, 0.008, 0.015, 0.03, 0.06, 0.1, 0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.8}
assert (
    set(search["learning_rates"]) == grid
    and set(map(parts, search["schedule_names"])) == all8
)
summary = read(D / "summary.json")
rates = read(D / "rates.json")
seen = set()
raw = {}
for row in csv.DictReader((D / "selection.csv").open()):
    key = (row["task"], row["schedule"], float(row["lr"]))
    assert key not in raw
    raw[key] = st.mean(float(row[f"v{i}"]) for i in range(5))
assert len(raw) == 3328
for row in csv.DictReader((D / "validation.csv").open()):
    t, s = row.pop("task"), row.pop("schedule")
    assert (t, parts(s)) not in seen
    seen.add((t, parts(s)))
    v = {float(k[3:]): float(x) for k, x in row.items()}
    assert set(v) == grid and all(isfinite(x) and x >= 0 for x in v.values())
    for lr, val in v.items():
        assert isclose(raw.pop((t, s, lr)), val, rel_tol=1e-6)
    assert rates[t][s] == min(v, key=v.get)
assert not raw
print("3328 validation means checked against 16640 seed records")
assert seen == set(product(tasks, all8))
new = {t: {} for t in tasks}
for r in read(D / "results.json"):
    t, s = r["task"], r["schedule"]
    x = r["per_seed"]
    seen.remove((t, parts(s)))
    assert r["lr"] == rates[t][s] and r["seed_base"] == 22100 and r["epochs"] == 500
    assert (r["train_n"], r["test_n"]) == ((512, 512) if t == tasks[0] else (600, 300))
    assert len(x) == 10 and all(isfinite(i) and i > 0 for i in x)
    assert isclose(st.mean(x), r["mean"]) and isclose(st.pstdev(x), r["std"])
    new[t][parts(s)] = x
assert not seen
a = read(R / "data/12_structural_revision_experiments.json")["part1_interior_lr_sweep"][
    "tasks"
]
b = read(R / "data/13_predictive_mechanism_tests.json")
old = {}


def stats(d):
    p = sorted(
        (wilcoxon(v, d[base], method="exact").pvalue, s)
        for s, v in d.items()
        if s != base
    )
    q = 0
    out = {}
    for i, (v, s) in enumerate(p):
        q = min(1, max(q, (8 - i) * v))
        out[s] = q
    return out


for t in tasks:

    def values(data):
        return {
            tuple(b["e1_diag"]["schedules"][k]["parts"]): v["test_500ep_10seeds"][
                "per_seed"
            ]
            for k, v in data[t]["schedules"].items()
        }

    nine = values(a)
    old[t] = {**nine, **values(b["e1_train"]["tasks"])}
    assert len(nine) == 9 and set(old[t]) == sub
    print(t, "endpoints", sum(v in [min(grid), max(grid)] for v in rates[t].values()))
    for d in [nine, {s: new[t][s] for s in nine}]:
        print(
            "Holm",
            [
                (s, round(st.mean(d[s]) / st.mean(d[base]), 4), round(float(p), 6))
                for s, p in stats(d).items()
            ],
        )
for label, data, keys in [
    ("original", old, sub),
    ("matched65", new, sub),
    ("matched128", new, all8),
]:
    vec = []
    for t in tasks:
        m = {s: st.mean(data[t][s]) for s in sorted(keys)}
        vec.append(list(m.values()))
        ratios = [m[s[::-1]] / m[s] for s in m if s[0] > s[-1]]
        panel = summary[t][
            dict(original="paper65", matched65="new65", matched128="new128")[label]
        ]
        assert panel["lower_than_uniform"] == sum(v < m[base] for v in m.values())
        assert panel["larger_first_wins"] == sum(r > 1 for r in ratios) and panel[
            "pairs"
        ] == len(ratios)
        assert isclose(panel["median_reverse_ratio"], st.median(ratios))
        assert panel["single_stage_rank"] == sorted(m, key=m.get).index((8,)) + 1
        print(
            label,
            t,
            "wins",
            sum(v < m[base] for v in m.values()),
            "reversals",
            sum(r > 1 for r in ratios),
            len(ratios),
            "median",
            round(st.median(ratios), 5),
            "rank8",
            sorted(m, key=m.get).index((8,)) + 1,
            "8 vs base",
            m[8,],
            m[base],
        )
    print("rho", spearmanr(*vec).statistic)
for t in tasks:

    def losses(m):
        return [
            s
            for s in sorted(sub)
            if s[0] > s[-1] and st.mean(m[s]) >= st.mean(m[s[::-1]])
        ]

    print(t, "larger-first losses on original panel", losses(old[t]), losses(new[t]))
