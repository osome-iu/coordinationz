"""Generate anonymous Figure 4 inputs from the benchmark pipeline outputs."""
from pathlib import Path
import argparse
import os
import json
import pickle

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("COORDINATIONZ_DATA_ROOT", Path(__file__).resolve().parents[1])).resolve()
T = ROOT / "Outputs/Tables"
N = ROOT / "Outputs/Networks"
EVALUATION = Path(os.environ.get("COORDINATIONZ_EVALUATION_DIR", Path(__file__).resolve().parent / "results"))
OUT = EVALUATION / "figdata"

PREFIX = "cuba_082020_tweets_softunion_null_all4_100k_fullsim_v20260618"
FLOOR = 1 / 100001


def run_prefix(dataset):
    return PREFIX


def labels(dataset):
    acc = pd.read_csv(EVALUATION / "accounts" / f"{dataset}.csv", dtype={"user_id": str})
    return acc.set_index("user_id").category


# ------------------------------------------------------------------ 1. similarity vs p-value
def similarity_pvalue_histograms(dataset="cuba_082020_tweets"):
    """2-D histograms of cosine similarity and -log10 p for every indicator, by pair type."""
    cat = labels(dataset)
    sim_edges = np.linspace(0, 1, 51)
    lp_edges = np.linspace(0, 5.0001, 26)
    out = {"sim_edges": sim_edges, "lp_edges": lp_edges}
    summary = []
    for ind in ("coretweet", "cohashtag", "courl"):
        path = T / f"{run_prefix(dataset)}_{ind}_edges.csv"
        hist = np.zeros((3, len(sim_edges) - 1, len(lp_edges) - 1))
        n = np.zeros(3); sig = np.zeros((3, 3)); floor = np.zeros(3)
        for chunk in pd.read_csv(path, dtype={"source_id": str, "target_id": str},
                                 usecols=["source_id", "target_id", "similarity", "pvalue"], chunksize=4_000_000):
            a = chunk.source_id.map(cat).eq("io").to_numpy().astype(int)
            b = chunk.target_id.map(cat).eq("io").to_numpy().astype(int)
            kind = a + b            # 0 control-control, 1 mixed, 2 IO-IO
            lp = -np.log10(chunk.pvalue.to_numpy())
            s = chunk.similarity.to_numpy()
            for k in range(3):
                m = kind == k
                h, _, _ = np.histogram2d(np.clip(s[m], 0, 1), np.clip(lp[m], 0, 5), bins=[sim_edges, lp_edges])
                hist[k] += h; n[k] += m.sum(); floor[k] += (chunk.pvalue.to_numpy()[m] <= FLOOR * 1.0001).sum()
                for j, tau in enumerate((0.05, 0.01, 0.001)):
                    sig[k, j] += (chunk.pvalue.to_numpy()[m] < tau).sum()
            print(ind, int(n.sum()), flush=True)
        out[ind] = hist
        for k, name in enumerate(("control-control", "mixed", "io-io")):
            summary.append(dict(dataset=dataset, indicator=ind, pair_type=name, pairs=int(n[k]),
                                p_lt_0_05=int(sig[k, 0]), p_lt_0_01=int(sig[k, 1]), p_lt_0_001=int(sig[k, 2]),
                                at_floor=int(floor[k])))
    np.savez_compressed(OUT / f"similarity_pvalue_hist_{dataset}.npz", **out)
    pd.DataFrame(summary).to_csv(OUT / f"similarity_pvalue_summary_{dataset}.csv", index=False)


# ------------------------------------------------------------------ 2. null distribution examples
def null_examples(dataset="cuba_082020_tweets", ind="cohashtag", draws=20000, seed=11):
    """Simulate the activity-matched null for example pairs with similar cosine.

    Re-implements the described procedure for display: item occurrences are
    drawn from the indicator's occurrence list (with replacement, the regime
    this indicator uses) and cosines use the mean IDF of shuffled graphs.
    """
    rng = np.random.default_rng(seed)
    with (N / f"{run_prefix(dataset)}_{ind}_filtered_bipartite_edges.pkl").open("rb") as checkpoint:
        occ = pd.DataFrame(pickle.load(checkpoint), columns=["u", "item"])
    users, u_idx = np.unique(occ.u, return_inverse=True)
    items, j_idx = np.unique(occ.item, return_inverse=True)
    n_u, n_j = len(users), len(items)
    activity = np.bincount(u_idx, minlength=n_u)

    def idf_from(u, j):
        d = np.bincount(np.unique(u.astype(np.int64) * n_j + j) % n_j, minlength=n_j)
        with np.errstate(divide="ignore"):
            return np.where(d > 0, np.log(1 + n_u / np.maximum(d, 1)), 0.0)

    idf_obs = idf_from(u_idx, j_idx)
    idf_null = np.mean([idf_from(u_idx, rng.permutation(j_idx)) for _ in range(100)], axis=0)

    edges = pd.read_csv(T / f"{run_prefix(dataset)}_{ind}_edges.csv", dtype={"source_id": str, "target_id": str})
    pos = pd.Series(np.arange(n_u), index=users)
    edges["ka"] = activity[pos.reindex(edges.source_id).to_numpy()]
    edges["kb"] = activity[pos.reindex(edges.target_id).to_numpy()]
    edges["kmin"] = edges[["ka", "kb"]].min(axis=1); edges["kmax"] = edges[["ka", "kb"]].max(axis=1)

    def pick(mask, target=0.45):
        sub = edges[mask]
        return sub.iloc[(sub.similarity - target).abs().argsort().iloc[0]]

    # Same cosine, different activity: a low-activity pair whose similarity is
    # unusual, and a high-activity pair for which the same value is expected.
    cand = edges[(edges.kmax <= 30) & (edges.similarity > 0.5) & (edges.similarity < 0.75)]
    low = cand.sort_values(["pvalue", "similarity"]).iloc[0]
    high = pick((edges.kmin >= 150) & (edges.kmax <= 400), target=low.similarity)
    examples = []
    for name, row in (("low activity", low), ("high activity", high)):
        ka, kb = int(row.ka), int(row.kb)
        sims = np.empty(draws)
        for r in range(draws):
            xa = np.bincount(j_idx[rng.integers(0, len(j_idx), ka)], minlength=n_j) * idf_null
            xb = np.bincount(j_idx[rng.integers(0, len(j_idx), kb)], minlength=n_j) * idf_null
            sims[r] = xa @ xb / np.sqrt((xa @ xa) * (xb @ xb))
        p_sim = (1 + (sims >= row.similarity - 1e-12).sum()) / (1 + draws)
        hist, bin_edges = np.histogram(sims, bins=np.linspace(0, 1, 101))
        examples.append(dict(name=name, activity_a=ka, activity_b=kb, similarity=float(row.similarity),
                             pvalue_pipeline=float(row.pvalue), pvalue_display_simulation=float(p_sim),
                             draws=draws, null_mean=float(sims.mean()), null_q95=float(np.quantile(sims, .95)),
                             hist=hist.tolist(), bin_edges=bin_edges.tolist()))
        print(name, ka, kb, row.similarity, row.pvalue, p_sim, flush=True)
    # typical null similarity as a function of activity (equal-activity pairs)
    curve = []
    for k in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
        s = np.empty(400)
        for r in range(400):
            xa = np.bincount(j_idx[rng.integers(0, len(j_idx), k)], minlength=n_j) * idf_null
            xb = np.bincount(j_idx[rng.integers(0, len(j_idx), k)], minlength=n_j) * idf_null
            s[r] = xa @ xb / np.sqrt((xa @ xa) * (xb @ xb))
        curve.append(dict(activity=k, median=float(np.median(s)), q05=float(np.quantile(s, .05)),
                          q95=float(np.quantile(s, .95)), q99=float(np.quantile(s, .99))))
    (OUT / "null_examples.json").write_text(json.dumps(
        dict(dataset=dataset, indicator=ind, accounts=int(n_u), items=int(n_j), occurrences=int(len(occ)),
             examples=examples, null_by_activity=curve), indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default=PREFIX, help="Network filename prefix for the Cuba run")
    args = parser.parse_args()
    PREFIX = args.prefix
    OUT.mkdir(parents=True, exist_ok=True)
    similarity_pvalue_histograms()
    null_examples()
