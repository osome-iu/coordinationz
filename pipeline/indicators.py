"""Build per-indicator null-model networks from a normalized dataset."""

import argparse
import pickle
from datetime import datetime, timezone
from pathlib import Path

import igraph as ig
import pandas as pd
import xnetwork as xn

from coordinationz import load_config, network, nullmodel, save_config
from coordinationz import indicator_utilities as indicators
from coordinationz.preprocess_utilities import loadPreprocessedData


OCCURRENCES = {
    "coretweet": indicators.obtainBipartiteEdgesRetweets,
    "cohashtag": indicators.obtainBipartiteEdgesHashtags,
    "courl": indicators.obtainBipartiteEdgesURLs,
    "coword": indicators.obtainBipartiteEdgesWords,
}
PAPER_INDICATORS = ("coretweet", "cohashtag", "courl")


def indicator_network(data, name, filters, sampler, thresholds, checkpoint=None):
    filtered = indicators.filterUsersByMinActivities(
        data, minUserActivities=filters["minUserActivities"], activityType=name
    )
    occurrences = indicators.filterNodes(
        OCCURRENCES[name](filtered),
        minRightDegree=filters["minItemDegree"],
        minRightStrength=filters["minItemStrength"],
        minLeftDegree=filters["minUserDegree"],
        minLeftStrength=filters["minUserStrength"],
    )
    if checkpoint is not None:
        with checkpoint.open("wb") as handle:
            pickle.dump(occurrences, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if occurrences:
        result = nullmodel.bipartiteNullModelSimilarity(
            occurrences, returnDegreeValues=True, **sampler
        )
        graph = network.createNetworkFromNullModelOutput(result, **thresholds)
    else:
        graph = ig.Graph(vertex_attrs={"Label": []}, edge_attrs={
            "weight": [], "similarity": [], "pvalue": [],
        })
    return graph, {account for account, _ in occurrences}


def account_categories(data):
    labels = data[["user_id", "category"]].drop_duplicates()
    ambiguous = labels.loc[labels.user_id.duplicated(), "user_id"]
    categories = labels.set_index("user_id").category.to_dict()
    categories.update(dict.fromkeys(ambiguous, "ambiguous"))
    return categories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Normalized CSV basename without its extension")
    parser.add_argument("-c", "--config", default="config_paper.toml")
    parser.add_argument("-s", "--suffix", default="paper")
    parser.add_argument("-i", "--indicators", nargs="+", choices=OCCURRENCES,
                        default=PAPER_INDICATORS)
    parser.add_argument("--save-occurrences", action="store_true",
                        help="Keep local bipartite occurrence checkpoints for figure data")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = {key: Path(value) for key, value in config["paths"].items()}
    for key in ("NETWORKS", "TABLES", "CONFIGS"):
        paths[key].mkdir(parents=True, exist_ok=True)

    data = loadPreprocessedData(args.dataset, config=config)
    categories = account_categories(data) if "category" in data else {}
    prefix = f"{args.dataset}_{args.suffix}"
    survivors = set()

    for name in args.indicators:
        print(f"Building {name} for {args.dataset}", flush=True)
        checkpoint = paths["NETWORKS"] / f"{prefix}_{name}_filtered_bipartite_edges.pkl"
        graph, accounts = indicator_network(
            data, name, config["indicator"], config["nullmodel"], config["network"],
            checkpoint=checkpoint if args.save_occurrences else None,
        )
        graph.vs["category"] = [categories.get(account, "None") for account in graph.vs["Label"]]
        xn.save(graph, paths["NETWORKS"] / f"{prefix}_{name}.xnet")
        tables = network.getNetworkTables(graph, accounts)
        for table, frame in tables.items():
            frame.to_csv(paths["TABLES"] / f"{prefix}_{name}_{table}.csv", index=False)
        survivors.update(accounts)

    pd.DataFrame(
        [(account, categories.get(account, "None")) for account in sorted(survivors)],
        columns=["user_id", "category"],
    ).to_csv(paths["TABLES"] / f"{prefix}_filter_survivor_nodes.csv", index=False)
    config["run"] = {
        "dataName": args.dataset, "suffix": args.suffix,
        "indicators": list(args.indicators), "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    save_config(paths["CONFIGS"] / f"{prefix}.toml", config)


if __name__ == "__main__":
    main()
