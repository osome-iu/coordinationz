"""Reproducible evaluation of the saved null-model aggregation scores.

Run with the repository's default Python. No simulations or source results are
modified. Primary comparisons use one fixed account universe per dataset.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import time

import numpy as np
import pandas as pd
from cohort import eligibility_table, MIN_CLASS

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("COORDINATIONZ_DATA_ROOT", ROOT)).resolve()
OUT = Path(os.environ.get("COORDINATIONZ_EVALUATION_DIR", ROOT / "reproduction/results")).resolve()
TABLES = DATA_ROOT / "Outputs/Tables"


def metrics(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(labels)
    p = int(labels.sum())
    result = {"n": n, "io": p, "control": n-p, "prevalence": p/n if n else np.nan}
    if not p or p == n:
        return {**result, **{key: np.nan for key in ("auc", "ap", "adjusted_ap", "p_at_100", "p_at_1pct", "p_at_5pct")}}
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    result["auc"] = float((ranks[labels == 1].sum()-p*(p+1)/2)/(p*(n-p)))
    order = np.argsort(-scores, kind="stable")
    y, s = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), n-1]
    tp = np.cumsum(y)[ends]
    delta_tp = np.diff(np.r_[0, tp])
    result["ap"] = float(np.sum(delta_tp/p * tp/(ends+1)))
    result["adjusted_ap"] = (result["ap"]-p/n)/(1-p/n)
    # Expected precision under uniformly random ordering inside the cutoff tie.
    for name, k in [("p_at_100", min(100, n)), ("p_at_1pct", max(1, int(np.ceil(.01*n)))),
                    ("p_at_5pct", max(1, int(np.ceil(.05*n))))]:
        threshold = s[k-1]
        above, equal = s > threshold, s == threshold
        expected_tp = y[above].sum() + (k-above.sum())*y[equal].mean()
        result[name] = float(expected_tp/k)
    return result


def load_raw_accounts(dataset):
    cache = OUT / "accounts" / f"{dataset}.csv"
    source = DATA_ROOT / "Data/Preprocessed" / f"{dataset}.csv"
    info_path = cache.with_suffix(".json")
    stamp = {"bytes": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}
    if cache.exists() and info_path.exists():
        info = json.loads(info_path.read_text())
        if info.get("source") == stamp:
            return pd.read_csv(cache, dtype={"user_id": str}), info
    counts = {}
    categories = {}
    conflicts = set()
    posts = 0
    for chunk in pd.read_csv(source, usecols=["user_id", "category"],
                             dtype={"user_id": str, "category": str}, chunksize=250000):
        posts += len(chunk)
        for (user, category), count in chunk.groupby(["user_id", "category"]).size().items():
            if user in categories and categories[user] != category:
                conflicts.add(user)
            categories[user] = category
            counts[user] = counts.get(user, 0) + int(count)
    # Keep ambiguous accounts in coverage counts and graph construction, but
    # exclude them from labeled evaluation instead of choosing label precedence.
    for user in conflicts:
        categories[user] = "ambiguous"
    if conflicts:
        print(f"Label audit: {dataset} has {len(conflicts)} accounts in both classes", flush=True)
    accounts = pd.DataFrame({"user_id": sorted(categories)})
    accounts["category"] = accounts.user_id.map(categories)
    accounts["posts"] = accounts.user_id.map(counts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    accounts.to_csv(cache, index=False)
    info = {"source": stamp, "posts": posts, "accounts": len(accounts),
            "classes": accounts.category.value_counts().to_dict(), "label_conflicts": len(conflicts)}
    info_path.write_text(json.dumps(info, indent=2))
    return accounts, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, saturation, dataset_stats, population_audit = [], [], [], []
    node_input_files = []
    for path in sorted(TABLES.glob("*_nocoword_aggregation_variant_auc_summary.csv")):
        dataset = path.name.removesuffix("_nocoword_aggregation_variant_auc_summary.csv")
        print(f"Reading accounts: {dataset}", flush=True)
        raw, raw_info = load_raw_accounts(dataset)
        all4_name = dataset + "_all4"
        if dataset == "cuba_082020_tweets" and not (TABLES / f"{all4_name}_aggregation_variant_auc_summary.csv").exists():
            all4_name = "cuba_all4"
        summaries = {"all4": pd.read_csv(TABLES/f"{all4_name}_aggregation_variant_auc_summary.csv"),
                     "nocoword": pd.read_csv(path)}
        all4_nodes = pd.read_csv(DATA_ROOT/summaries["all4"].node_table.iloc[0],
                                usecols=["user_id", "category"], dtype={"user_id": str})
        no_paths = sorted(TABLES.glob(f"{dataset}_*_nocoword_filter_survivor_nodes.csv"))
        assert len(no_paths) == 1, (dataset, no_paths)
        nocoword_nodes = pd.read_csv(no_paths[0], dtype={"user_id": str})
        assert set(all4_nodes.user_id).issubset(set(raw.user_id))
        assert set(nocoword_nodes.user_id).issubset(set(all4_nodes.user_id))
        label_map = raw.set_index("user_id").category
        mapped = all4_nodes.user_id.map(label_map)
        unambiguous = mapped.isin(["io", "control"])
        assert all4_nodes.loc[unambiguous, "category"].equals(mapped[unambiguous])
        all4_nodes["category"] = mapped
        nocoword_nodes["category"] = nocoword_nodes.user_id.map(label_map)
        for universe_name, universe in [("all_raw", raw), ("common_all4", all4_nodes),
                                        ("nocoword_survivors", nocoword_nodes)]:
            dataset_stats.append({"dataset": dataset, "population": universe_name,
                                  "posts_raw": raw_info["posts"], "accounts": len(universe),
                                  "io": int(universe.category.eq("io").sum()),
                                  "control": int(universe.category.eq("control").sum()),
                                  "ambiguous": int(universe.category.eq("ambiguous").sum())})
        if any(int(nodes.category.eq(label).sum()) < MIN_CLASS
               for nodes in (all4_nodes, nocoword_nodes) for label in ('io', 'control')):
            print(f"Excluded by common 50/50 rule: {dataset}", flush=True)
            continue
        for group, summary in summaries.items():
            summary = summary[summary.family.isin(["pvalue", "pvalue_network"])]
            assert len(summary) == 27
            for _, record in summary.iterrows():
                node_path = DATA_ROOT / record.node_table
                node_input_files.append({"path": str(node_path.relative_to(DATA_ROOT)),
                                         "bytes": node_path.stat().st_size,
                                         "mtime_ns": node_path.stat().st_mtime_ns})
                nodes = pd.read_csv(node_path, dtype={"user_id": str}, float_precision="round_trip")
                assert not nodes.user_id.duplicated().any()
                assert set(nodes.user_id).issubset(set(all4_nodes.user_id))
                variant = re.split(r"_(?:all4|nocoword)_", record.variant, maxsplit=1)[1]
                original = metrics(nodes.category.eq("io"), nodes.ranking_score)
                assert (np.isnan(original["auc"]) and pd.isna(record.auc_all_nodes)) or np.isclose(
                    original["auc"], record.auc_all_nodes, rtol=0, atol=1e-12), record.node_table
                scores = nodes.set_index("user_id").ranking_score
                # These rankings are algebraically identical at fixed K. Reuse
                # PRODUCT to prevent roundoff from spuriously ordering ties.
                if record.edge_aggregation == "eGEOMEAN" and record.threshold == "direct":
                    canonical = summary[(summary.edge_aggregation == "ePRODUCT") &
                                        (summary.node_aggregation == record.node_aggregation) &
                                        (summary.threshold == "direct")]
                    assert len(canonical) == 1
                    canonical_nodes = pd.read_csv(DATA_ROOT / canonical.node_table.iloc[0],
                        dtype={"user_id": str}, float_precision="round_trip")
                    scores = canonical_nodes.set_index("user_id").ranking_score
                meta = {"dataset": dataset, "indicators": group, "variant": variant,
                        "family": record.family, "edge": record.edge_aggregation,
                        "node": record.node_aggregation, "threshold": record.threshold}
                for population, universe in [("common_all4", all4_nodes), ("all_raw", raw),
                                             ("nocoword_survivors", nocoword_nodes)]:
                    universe = universe[universe.category.isin(["io", "control"])]
                    values = universe.user_id.map(scores).fillna(0).to_numpy()
                    rows.append({**meta, "population": population,
                                 **metrics(universe.category.eq("io"), values)})
                if record.threshold == "direct":
                    for cat in ("io", "control"):
                        subset = nodes[nodes.category == cat]
                        saturation.append({**meta, "category": cat, "n": len(subset),
                            "individual_floor_fraction": float(np.isclose(subset.score, 1/100001,
                                rtol=1e-8, atol=1e-12).mean()) if len(subset) else np.nan,
                            "raw_underflow_fraction": float((subset.score <= np.finfo(float).tiny*1.00001).mean()) if len(subset) else np.nan,
                            "ranking_distinct": subset.ranking_score.nunique()})
                if variant == "pvalue_eMIN_nMIN":
                    population_audit.append({"dataset": dataset, "indicators": group,
                        "stored_accounts": len(nodes), "intended_survivors": len(all4_nodes if group == "all4" else nocoword_nodes),
                        "connected_accounts": int(nodes.connected_similarity.sum())})
            print(f"Evaluated {dataset}/{group}: 27 variants", flush=True)
    if not rows:
        raise RuntimeError(f"No eligible datasets found in {TABLES}")
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"null_aggregation_metrics.csv", index=False)
    populations = pd.DataFrame(dataset_stats)
    audit = eligibility_table(populations)
    audit.to_csv(OUT / "eligibility.csv", index=False)
    included = set(audit.loc[audit.included, 'dataset'])
    assert set(results.dataset) == included
    populations[populations.dataset.isin(included)].to_csv(OUT/"dataset_populations.csv", index=False)
    pd.DataFrame(saturation).to_csv(OUT/"score_saturation.csv", index=False)
    pd.DataFrame(population_audit).to_csv(OUT/"population_audit.csv", index=False)
    aggregated = []
    rng = np.random.default_rng(20261001)
    for (population, indicators, variant), subset in results.groupby(["population", "indicators", "variant"]):
        row = {"population": population, "indicators": indicators, "variant": variant,
               "family": subset.family.iloc[0], "edge": subset.edge.iloc[0], "node": subset.node.iloc[0],
               "threshold": subset.threshold.iloc[0], "datasets": int(subset.auc.notna().sum())}
        for metric in ("auc", "ap", "adjusted_ap", "p_at_100", "p_at_1pct", "p_at_5pct"):
            values = subset[metric].dropna().to_numpy()
            draws = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1) if len(values) else np.array([np.nan])
            row.update({metric+"_mean": np.mean(values), metric+"_median": np.median(values),
                        metric+"_std": np.std(values, ddof=1), metric+"_low": np.quantile(draws,.025),
                        metric+"_high": np.quantile(draws,.975)})
        aggregated.append(row)
    pd.DataFrame(aggregated).to_csv(OUT/"null_aggregation_summary.csv", index=False)
    code_files = [Path(__file__), ROOT/"source/coordinationz/nullmodel.py",
                  ROOT/"source/fastcosine_core/fastcosine_core.c", ROOT/"pipeline/aggregate_indicator_variants.py"]
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "node_input_files": node_input_files,
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
                "dataset_inclusion": {"minimum_io": MIN_CLASS, "minimum_control": MIN_CLASS,
                    "required_populations": ["common_all4", "nocoword_survivors"],
                    "datasets": sorted(included), "prevalence_threshold": None},
                "primary_population": "nocoword_survivors", "p_at_k_ties": "fractional expectation",
                "direct_geomean_edges": "canonical PRODUCT ranking; algebraically equivalent",
                "confidence_intervals": "10000 dataset bootstrap samples, descriptive", "seed": 20261001}
    (OUT/"evaluation_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(results)} population/variant/dataset evaluations", flush=True)


if __name__ == "__main__":
    main()
