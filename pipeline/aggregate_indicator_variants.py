#!/usr/bin/env python

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd
import xnetwork as xn

from coordinationz.network import save_xnet


PVALUE_EDGE_METHODS = ("eMIN", "ePRODUCT", "eGEOMEAN")
PVALUE_NODE_METHODS = ("nMIN", "nPRODUCT", "nGEOMEAN")
PVALUE_THRESHOLDS = (0.05, 0.01, 0.001)
EPSILON = np.finfo(float).tiny


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate indicator .xnet files into node-ranking variants and AUC tables."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--networks",
        nargs="+",
        help="Explicit input .xnet paths, one per indicator.",
    )
    input_group.add_argument(
        "--input-template",
        help="Input path template containing {indicator}, for example Outputs/Networks/run_{indicator}.xnet.",
    )
    parser.add_argument(
        "--network-names",
        nargs="+",
        help="Indicator names for --networks. Required when names cannot be inferred safely.",
    )
    parser.add_argument(
        "--indicators",
        nargs="+",
        help="Indicator names for --input-template.",
    )
    parser.add_argument(
        "--name",
        default="aggregated",
        help="Base name used in output variant names.",
    )
    parser.add_argument(
        "--networks-dir",
        default="Outputs/Networks",
        help="Directory for visualization .xnet output.",
    )
    parser.add_argument(
        "--tables-dir",
        default="Outputs/Tables",
        help="Directory for AUC and node table outputs.",
    )
    parser.add_argument(
        "--nodes-csv",
        default=None,
        help="Optional CSV with the full node universe for auc_all_nodes, including singleton/disconnected users.",
    )
    parser.add_argument(
        "--node-id-column",
        default="user_id",
        help="Node id column in --nodes-csv.",
    )
    parser.add_argument(
        "--category-column",
        default="category",
        help="Category/class column in --nodes-csv.",
    )
    parser.add_argument(
        "--write-edge-tables",
        action="store_true",
        help="Also write per-edge variant tables. This can be very large.",
    )
    parser.add_argument(
        "--no-visual-xnet",
        action="store_true",
        help="Do not write the pvalue_ePRODUCT_p0.05 visualization network.",
    )
    parser.add_argument(
        "--max-edges-per-network",
        type=int,
        default=None,
        help="Optional smoke-test cap on edges loaded from each input network.",
    )
    return parser.parse_args()


def resolve_inputs(args: argparse.Namespace) -> tuple[list[Path], list[str]]:
    if args.input_template:
        if not args.indicators:
            raise ValueError("--indicators is required with --input-template.")
        names = list(args.indicators)
        paths = [Path(args.input_template.format(indicator=name)) for name in names]
    else:
        paths = [Path(path) for path in args.networks]
        if args.network_names:
            names = list(args.network_names)
        else:
            names = [path.stem for path in paths]

    if len(paths) != len(names):
        raise ValueError("The number of input paths must match the number of indicator names.")

    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing input networks:\n" + "\n".join(str(path) for path in missing))

    return paths, names


def load_full_node_universe(
    nodes_csv: str | None,
    node_id_column: str,
    category_column: str,
) -> tuple[set[str], dict[str, str]]:
    if nodes_csv is None:
        return set(), {}

    nodes_path = Path(nodes_csv)
    if not nodes_path.exists():
        raise FileNotFoundError(f"Missing --nodes-csv file: {nodes_path}")

    nodes = pd.read_csv(nodes_path, usecols=[node_id_column, category_column],
                        dtype={node_id_column: str})
    nodes = nodes.dropna(subset=[node_id_column]).drop_duplicates(subset=[node_id_column])
    node_ids = set(nodes[node_id_column].astype(str))
    categories = {
        str(row[node_id_column]): str(row[category_column])
        for _, row in nodes.iterrows()
    }
    return node_ids, categories


def edge_key(source: str, target: str) -> tuple[str, str]:
    return (source, target) if source <= target else (target, source)


def get_edge_values(graph: ig.Graph, attribute: str) -> list[float | None]:
    if attribute in graph.es.attributes():
        return graph.es[attribute]
    return [None] * graph.ecount()


def load_indicator_networks(
    paths: list[Path],
    names: list[str],
    max_edges_per_network: int | None = None,
) -> tuple[dict, dict[str, str], set[str], set[str]]:
    edge_records: dict[tuple[str, str], dict] = {}
    categories: dict[str, str] = {}
    all_nodes: set[str] = set()
    connected_similarity_nodes: set[str] = set()

    for indicator, path in zip(names, paths):
        print(f"Loading {indicator}: {path}", flush=True)
        graph = xn.load(path)
        labels = [str(label) for label in graph.vs["Label"]]
        all_nodes.update(labels)

        if "category" in graph.vs.attributes():
            for label, category in zip(labels, graph.vs["category"]):
                if label not in categories or categories[label] in (None, "", "None"):
                    categories[label] = str(category)

        similarities = get_edge_values(
            graph,
            "similarity" if "similarity" in graph.es.attributes() else "weight",
        )
        pvalues = get_edge_values(graph, "pvalue")
        edge_limit = graph.ecount()
        if max_edges_per_network is not None:
            edge_limit = min(edge_limit, max_edges_per_network)
            print(f"  smoke cap: using first {edge_limit:,} of {graph.ecount():,} edges", flush=True)

        for edge_index, (source_index, target_index) in enumerate(graph.get_edgelist()[:edge_limit]):
            source = labels[source_index]
            target = labels[target_index]
            key = edge_key(source, target)
            record = edge_records.setdefault(
                key,
                {
                    "pvalues": {},
                    "similarities": {},
                    "types": set(),
                },
            )
            record["types"].add(indicator)

            similarity = similarities[edge_index]
            if similarity is not None:
                similarity = float(similarity)
                current = record["similarities"].get(indicator)
                record["similarities"][indicator] = similarity if current is None else max(current, similarity)
                if similarity > 0:
                    connected_similarity_nodes.add(source)
                    connected_similarity_nodes.add(target)

            pvalue = pvalues[edge_index]
            if pvalue is not None:
                pvalue = min(max(float(pvalue), 0.0), 1.0)
                current = record["pvalues"].get(indicator)
                record["pvalues"][indicator] = pvalue if current is None else min(current, pvalue)

        print(f"  loaded {edge_limit:,} edges, union edges so far {len(edge_records):,}", flush=True)

    return edge_records, categories, all_nodes, connected_similarity_nodes


def aggregate_pvalue(record: dict, method: str, indicator_count: int) -> float:
    values_by_indicator = record["pvalues"]
    values = [values_by_indicator.get(index, 1.0) for index in range(indicator_count)]
    product = float(np.prod(values))
    if method == "eMIN":
        return float(min(values))
    if method == "ePRODUCT":
        return min(max(product, 0.0), 1.0)
    if method == "eGEOMEAN":
        return min(max(product ** (1.0 / indicator_count), 0.0), 1.0)
    raise ValueError(f"Unknown pvalue edge method: {method}")


def prepare_edge_scores(
    edge_records: dict,
    edge_method: str,
    indicator_names: list[str],
) -> list[dict]:
    indicator_index = {indicator: index for index, indicator in enumerate(indicator_names)}
    prepared = []
    for key, record in edge_records.items():
        indexed_record = {
            "similarities": record["similarities"],
            "types": record["types"],
            "pvalues": {
                indicator_index[indicator]: value
                for indicator, value in record["pvalues"].items()
                if indicator in indicator_index
            },
        }
        score = aggregate_pvalue(indexed_record, edge_method, len(indicator_names))
        prepared.append(
            {
                "source": key[0],
                "target": key[1],
                "score": score,
                "types": "-".join(sorted(record["types"])),
                "indicator_count": len(record["types"]),
                "similarity_max": max(record["similarities"].values(), default=0.0),
            }
        )
    return prepared


def safe_auc(labels: list[int], scores: list[float]) -> float:
    if len(labels) == 0 or len(set(labels)) < 2:
        return float("nan")
    labels_array = np.array(labels, dtype=int)
    scores_series = pd.Series(scores, dtype=float)
    ranks = scores_series.rank(method="average").to_numpy()
    positive_ranks = ranks[labels_array == 1].sum()
    positive_count = int((labels_array == 1).sum())
    negative_count = int((labels_array == 0).sum())
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    auc = (positive_ranks - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count)
    return float(auc)


def auc_for_nodes(
    table: pd.DataFrame,
    connected_similarity_nodes: set[str],
) -> tuple[float, float]:
    auc_table = table[table["category"].isin(["io", "control"])].copy()
    labels = (auc_table["category"] == "io").astype(int).tolist()
    scores = auc_table["ranking_score"].astype(float).tolist()
    auc_all = safe_auc(labels, scores)

    connected_table = auc_table[auc_table["user_id"].isin(connected_similarity_nodes)]
    connected_labels = (connected_table["category"] == "io").astype(int).tolist()
    connected_scores = connected_table["ranking_score"].astype(float).tolist()
    auc_connected = safe_auc(connected_labels, connected_scores)
    return auc_all, auc_connected


def base_node_frame(all_nodes: set[str], categories: dict[str, str]) -> pd.DataFrame:
    users = sorted(all_nodes)
    return pd.DataFrame(
        {
            "user_id": users,
            "category": [categories.get(user, "None") for user in users],
        }
    )


def rank_node_table(
    scores: dict[str, float],
    ranking_scores: dict[str, float],
    variant: str,
    all_nodes: set[str],
    categories: dict[str, str],
    connected_similarity_nodes: set[str],
    default_score: float = 0.0,
) -> pd.DataFrame:
    table = base_node_frame(all_nodes, categories)
    table["score"] = table["user_id"].map(scores).fillna(default_score).astype(float)
    table["ranking_score"] = table["user_id"].map(ranking_scores).fillna(0.0).astype(float)
    table["rank"] = table["ranking_score"].rank(method="first", ascending=False).astype(int)
    table["variant"] = variant
    table["connected_similarity"] = table["user_id"].isin(connected_similarity_nodes)
    return table.sort_values(["rank", "user_id"])


def direct_pvalue_scores(edge_scores: list[dict], node_method: str) -> tuple[dict[str, float], dict[str, float]]:
    if node_method == "nMIN":
        best: dict[str, float] = {}
        for edge in edge_scores:
            value = max(float(edge["score"]), EPSILON)
            for node in (edge["source"], edge["target"]):
                best[node] = min(best.get(node, 1.0), value)
        scores = best
        ranking_scores = {node: -math.log10(max(value, EPSILON)) for node, value in scores.items()}
        return scores, ranking_scores

    log_sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for edge in edge_scores:
        value = max(float(edge["score"]), EPSILON)
        log_value = math.log(value)
        for node in (edge["source"], edge["target"]):
            log_sums[node] = log_sums.get(node, 0.0) + log_value
            counts[node] = counts.get(node, 0) + 1

    if node_method == "nPRODUCT":
        scores = {node: math.exp(max(log_value, math.log(EPSILON))) for node, log_value in log_sums.items()}
        ranking_scores = {node: -log_value / math.log(10.0) for node, log_value in log_sums.items()}
        return scores, ranking_scores

    if node_method == "nGEOMEAN":
        scores = {
            node: math.exp(log_sums[node] / counts[node])
            for node in log_sums
            if counts[node] > 0
        }
        ranking_scores = {
            node: -(log_sums[node] / counts[node]) / math.log(10.0)
            for node in log_sums
            if counts[node] > 0
        }
        return scores, ranking_scores

    raise ValueError(f"Unknown pvalue node method: {node_method}")


def graph_scores(
    edge_scores: list[dict],
    all_nodes: set[str],
    node_method: str,
    threshold: float,
) -> tuple[dict[str, float], list[dict]]:
    selected_edges = [edge for edge in edge_scores if float(edge["score"]) < threshold]

    labels = sorted(all_nodes)
    label_to_index = {label: index for index, label in enumerate(labels)}
    graph = ig.Graph(
        n=len(labels),
        edges=[(label_to_index[edge["source"]], label_to_index[edge["target"]]) for edge in selected_edges],
        directed=False,
        vertex_attrs={"Label": labels},
    )
    if node_method == "nDEGREE":
        values = graph.degree()
    elif node_method == "nCENTRALITY":
        if graph.ecount() == 0:
            values = [0.0] * graph.vcount()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                values = graph.eigenvector_centrality(weights=None, scale=True)
            values = [max(float(value), 0.0) for value in values]
    else:
        raise ValueError(f"Unknown graph node method: {node_method}")

    return {label: float(value) for label, value in zip(labels, values)}, selected_edges


def edge_table(edge_scores: list[dict], variant: str, score_column: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_id": [edge["source"] for edge in edge_scores],
            "target_id": [edge["target"] for edge in edge_scores],
            score_column: [edge["score"] for edge in edge_scores],
            "weight": [
                1.0 - edge["score"] if score_column == "pvalue" else edge["score"]
                for edge in edge_scores
            ],
            "similarity": [edge["similarity_max"] for edge in edge_scores],
            "Type": [edge["types"] for edge in edge_scores],
            "indicator_count": [edge["indicator_count"] for edge in edge_scores],
            "variant": variant,
        }
    )


def write_visual_xnet(
    edge_scores: list[dict],
    all_nodes: set[str],
    categories: dict[str, str],
    output_path: Path,
) -> None:
    selected = [edge for edge in edge_scores if float(edge["score"]) < 0.05]
    labels = sorted(all_nodes)
    label_to_index = {label: index for index, label in enumerate(labels)}
    graph = ig.Graph(
        n=len(labels),
        edges=[(label_to_index[edge["source"]], label_to_index[edge["target"]]) for edge in selected],
        directed=False,
        vertex_attrs={
            "Label": labels,
            "category": [categories.get(label, "None") for label in labels],
        },
        edge_attrs={
            "pvalue": [float(edge["score"]) for edge in selected],
            "weight": [1.0 - float(edge["score"]) for edge in selected],
            "similarity": [float(edge["similarity_max"]) for edge in selected],
            "Type": [edge["types"] for edge in selected],
            "indicator_count": [int(edge["indicator_count"]) for edge in selected],
        },
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_xnet(graph, output_path)
    print(f"Saved visualization network: {output_path} ({graph.ecount():,} edges)", flush=True)


def write_node_output(
    table: pd.DataFrame,
    tables_dir: Path,
    variant: str,
) -> Path:
    path = tables_dir / f"{variant}_nodes.csv"
    table.to_csv(path, index=False)
    return path


def add_summary_row(
    rows: list[dict],
    variant: str,
    family: str,
    edge_method: str,
    node_method: str,
    threshold: str,
    table: pd.DataFrame,
    connected_similarity_nodes: set[str],
    node_path: Path,
    edge_path: Path | None = None,
) -> None:
    auc_all, auc_connected = auc_for_nodes(table, connected_similarity_nodes)
    rows.append(
        {
            "variant": variant,
            "family": family,
            "edge_aggregation": edge_method,
            "node_aggregation": node_method,
            "threshold": threshold,
            "auc_all_nodes": auc_all,
            "auc_connected_similarity_nodes": auc_connected,
            "node_table": str(node_path),
            "edge_table": "" if edge_path is None else str(edge_path),
        }
    )


def main() -> int:
    args = parse_args()
    network_paths, indicator_names = resolve_inputs(args)
    tables_dir = Path(args.tables_dir)
    networks_dir = Path(args.networks_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    networks_dir.mkdir(parents=True, exist_ok=True)

    edge_records, categories, all_nodes, connected_similarity_nodes = load_indicator_networks(
        network_paths,
        indicator_names,
        max_edges_per_network=args.max_edges_per_network,
    )
    full_nodes, full_categories = load_full_node_universe(
        args.nodes_csv,
        args.node_id_column,
        args.category_column,
    )
    if full_nodes:
        all_nodes.update(full_nodes)
        categories.update(full_categories)
        print(f"Loaded {len(full_nodes):,} nodes from {args.nodes_csv}.", flush=True)
    print(f"Loaded {len(all_nodes):,} nodes and {len(edge_records):,} merged edge keys.", flush=True)

    summary_rows: list[dict] = []
    if not args.no_visual_xnet:
        pvalue_product_edges = prepare_edge_scores(edge_records, "ePRODUCT", indicator_names)
        visual_path = networks_dir / f"{args.name}_pvalue_ePRODUCT_p0.05_visual.xnet"
        write_visual_xnet(pvalue_product_edges, all_nodes, categories, visual_path)

    for edge_method in PVALUE_EDGE_METHODS:
        edge_scores = prepare_edge_scores(edge_records, edge_method, indicator_names)
        for node_method in PVALUE_NODE_METHODS:
            variant = f"{args.name}_pvalue_{edge_method}_{node_method}"
            scores, ranking_scores = direct_pvalue_scores(edge_scores, node_method)
            node_table = rank_node_table(
                scores,
                ranking_scores,
                variant,
                all_nodes,
                categories,
                connected_similarity_nodes,
            )
            node_path = write_node_output(node_table, tables_dir, variant)
            edge_path = None
            if args.write_edge_tables:
                edge_path = tables_dir / f"{variant}_edges.csv"
                edge_table(edge_scores, variant, "pvalue").to_csv(edge_path, index=False)
            add_summary_row(
                summary_rows,
                variant,
                "pvalue",
                edge_method,
                node_method,
                "direct",
                node_table,
                connected_similarity_nodes,
                node_path,
                edge_path,
            )

        for threshold in PVALUE_THRESHOLDS:
            threshold_name = f"p{threshold:g}"
            for node_method in ("nDEGREE", "nCENTRALITY"):
                variant = f"{args.name}_pvalue_{edge_method}_{threshold_name}_{node_method}"
                scores, selected_edges = graph_scores(
                    edge_scores,
                    all_nodes,
                    node_method,
                    threshold,
                )
                node_table = rank_node_table(
                    scores,
                    scores,
                    variant,
                    all_nodes,
                    categories,
                    connected_similarity_nodes,
                )
                node_path = write_node_output(node_table, tables_dir, variant)
                edge_path = None
                if args.write_edge_tables:
                    edge_path = tables_dir / f"{variant}_edges.csv"
                    edge_table(selected_edges, variant, "pvalue").to_csv(edge_path, index=False)
                add_summary_row(
                    summary_rows,
                    variant,
                    "pvalue_network",
                    edge_method,
                    node_method,
                    threshold_name,
                    node_table,
                    connected_similarity_nodes,
                    node_path,
                    edge_path,
                )

    summary_path = tables_dir / f"{args.name}_aggregation_variant_auc_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved AUC summary: {summary_path} ({len(summary_rows):,} variants)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
