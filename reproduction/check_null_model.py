"""Exact small-system checks and independent synthetic checks of the production null.

Simulated graphs
are independently generated; labels in planted scenarios are synthetic only.
"""
import argparse
from pathlib import Path
from itertools import combinations, product
import json
import time

import numpy as np
import pandas as pd
from coordinationz import fastcosine
from coordinationz.nullmodel import bipartiteNullModelSimilarity

OUT = Path(__file__).resolve().parent / "results"


def cosine(a, b, r=4):
    a = np.bincount(a, minlength=r).astype(float)
    b = np.bincount(b, minlength=r).astype(float)
    return np.dot(a, b)/np.sqrt(np.dot(a, a)*np.dot(b, b))


def exact_checks():
    rights = np.array([0, 0, 0, 1, 1, 2, 2, 3])
    edges = np.column_stack([np.repeat(np.arange(4), 2), rights])
    thresholds = np.array([0., .25, .5, 1/np.sqrt(2), .9, 1.])
    records = []
    for replacement in (False, True):
        sims = []
        if replacement:
            for ids in product(range(8), repeat=4):
                sims.append(cosine(rights[list(ids[:2])], rights[list(ids[2:])]))
        else:
            for a in combinations(range(8), 2):
                remaining = [i for i in range(8) if i not in a]
                for b in combinations(remaining, 2):
                    sims.append(cosine(rights[list(a)], rights[list(b)]))
        args = dict(bipartiteIndexedEdges=edges, weights=None, degreePairs=np.array([[2, 2]]),
                    groupOrder=np.arange(len(thresholds)), groupOffsets=np.array([0, len(thresholds)]),
                    originalSimilarities=thresholds, uniqueDegrees=np.array([2, 5] if replacement else [2]),
                    realizations=100000, seed=771, showProgress=False)
        observed = fastcosine.nullModelPValuesStreaming(**args, threads=1)
        threaded = fastcosine.nullModelPValuesStreaming(**args, threads=4)
        assert np.array_equal(observed["pvalues"], threaded["pvalues"])
        exact = np.array([(np.array(sims) >= threshold-1e-12).mean() for threshold in thresholds])
        tolerance = 6*np.sqrt(exact*(1-exact)/100000)+2/100001
        assert np.all(abs(observed["pvalues"]-exact) <= tolerance)
        assert np.all(observed["null_count"] == 100000)
        for threshold, expected, actual in zip(thresholds, exact, observed["pvalues"]):
            records.append({"replacement": replacement, "threshold": threshold,
                            "enumerated_assignments": len(sims), "exact_tail": expected,
                            "estimated_tail": actual, "absolute_error": abs(expected-actual),
                            "thread_invariant": True})
    pd.DataFrame(records).to_csv(OUT/"exact_sampler_checks.csv", index=False)
    print("Exact enumeration and thread reproducibility checks passed", flush=True)


def simulate_calibration(repetitions=60, realizations=1999):
    rows = []
    rng = np.random.default_rng(7241)
    scenarios = {
        "equal_activity": np.repeat(20, 48),
        "four_activity_levels": np.tile([5, 10, 30, 80], 12),
        "distinct_activity": np.arange(5, 53),
    }
    for name, degrees in scenarios.items():
        n, r = len(degrees), 40
        left = np.repeat(np.arange(n), degrees)
        probabilities = np.arange(1, r+1, dtype=float)**(-1.1)
        probabilities /= probabilities.sum()
        # Fix the item stub counts across all independent observed random graphs.
        fixed_rights = rng.choice(r, size=len(left), p=probabilities)
        replacement = 2*sum(set(degrees)) > len(left)
        for rep in range(repetitions):
            edges = list(map(tuple, np.column_stack([left, rng.permutation(fixed_rights)])))
            for idf in (None, "smoothlog"):
                result = bipartiteNullModelSimilarity(edges, idf=idf, realizations=realizations,
                    IDFWeightsRealizations=100, workers=2, showProgress=False, seed=100000+rep,
                    pvalueScreenThreshold=1.)
                ps = np.asarray(result["pvalues"])
                all_pairs = n*(n-1)//2
                for alpha in (.001, .01, .05):
                    rows.append({"scenario": name, "idf": "none" if idf is None else idf,
                        "replicate": rep, "alpha": alpha, "realizations": realizations,
                        "with_replacement": replacement, "all_pairs": all_pairs,
                        "positive_pairs": len(ps), "rejected": int((ps <= alpha).sum()),
                        "tail_fraction_all_pairs": float((ps <= alpha).sum()/all_pairs),
                        "tail_fraction_positive_pairs": float((ps <= alpha).mean())})
            if (rep+1) % 10 == 0:
                pd.DataFrame(rows).to_csv(OUT/"synthetic_calibration.csv", index=False)
                print(f"Calibration {name}: {rep+1}/{repetitions}", flush=True)
    pd.DataFrame(rows).to_csv(OUT/"synthetic_calibration.csv", index=False)


def planted_checks(repetitions=30, realizations=4999):
    from evaluate_null_aggregations import metrics
    rng = np.random.default_rng(9372)
    rows = []
    for rep in range(repetitions):
        n, r, degree, group_size = 64, 100, 25, 8
        probs = np.arange(1, r+1, dtype=float)**(-.8)
        probs /= probs.sum()
        base = rng.choice(r, size=(n, degree), p=probs)
        template = rng.choice(r, size=degree, p=probs)
        for synchronized_fraction in (0., .25, .5, 1.):
            observed = base.copy()
            take = int(degree*synchronized_fraction)
            if take:
                observed[:group_size, :take] = template[:take]
            edges = [(i, int(item)) for i in range(n) for item in observed[i]]
            result = bipartiteNullModelSimilarity(edges, idf="smoothlog", realizations=realizations,
                workers=2, showProgress=False, seed=rep+900000)
            log_scores = -np.log10(result["pvalues"])
            labels = result["labels"]
            pairs = result["indexedEdges"]
            sums, maximum, counts = np.zeros(n), np.zeros(n), np.zeros(n)
            for (i, j), value in zip(pairs, log_scores):
                for node in (int(labels[i]), int(labels[j])):
                    sums[node] += value
                    maximum[node] = max(maximum[node], value)
                    counts[node] += 1
            for method, scores in [("MIN", maximum), ("PRODUCT", sums),
                                    ("GEOMEAN", np.divide(sums, counts, out=np.zeros(n), where=counts>0))]:
                rows.append({"replicate": rep, "shared_fraction": synchronized_fraction,
                    "node_method": method, "realizations": realizations,
                    **metrics(np.arange(n)<group_size, scores)})
        if (rep+1) % 5 == 0:
            pd.DataFrame(rows).to_csv(OUT/"synthetic_planted.csv", index=False)
            print(f"Planted scenarios: {rep+1}/{repetitions}", flush=True)
    pd.DataFrame(rows).to_csv(OUT/"synthetic_planted.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    exact_checks()
    if args.exact_only:
        raise SystemExit(0)
    simulate_calibration()
    planted_checks()
    (OUT/"null_checks_complete.json").write_text(json.dumps({"elapsed_seconds": time.time()-started,
        "exact_checks": "passed", "calibration_replicates_per_scenario": 60,
        "planted_replicates": 30}, indent=2))
    print("Null-model checks complete", flush=True)
