"""Single source of truth for the names used in the paper.

The pipeline stores variants with code tokens (eMIN, ePRODUCT, eGEOMEAN,
nMIN, nPRODUCT, nGEOMEAN, nDEGREE, nCENTRALITY).  The paper uses plain names.
Change the names here and rebuild figures and tables to rename everywhere.
"""

# A variant is named EDGE-ACCOUNT, e.g. PRODUCT-MIN.
# Edge values p_ab combine indicator p-values; direct account values P_a
# combine partner edge values. Smaller values rank first for direct methods.
# Pipeline tokens stay unchanged so the paper reuses the saved evaluations.
PAIR_NAMES = {"MIN": "MIN", "PRODUCT": "PRODUCT"}
ACCOUNT_NAMES = {"MIN": "MIN", "PRODUCT": "PRODUCT",
                 "DEGREE": "DEGREE", "CENTRALITY": "EIGENVECTOR"}
RULE_ORDER = ["MIN", "PRODUCT"]
NETWORK_ORDER = ["DEGREE", "CENTRALITY"]
ACCOUNT_ORDER = RULE_ORDER + NETWORK_ORDER
# LaTeX macros (preamble.tex) for the same names
PAIR_TEX = {"MIN": r"\MIN", "PRODUCT": r"\PRODUCT"}
ACCOUNT_TEX = {"MIN": r"\MIN", "PRODUCT": r"\PRODUCT",
               "DEGREE": r"\DEGREE", "CENTRALITY": r"\EIGEN"}
THRESHOLDS = ["0.05", "0.01", "0.001"]
MAIN_THRESHOLDS = ["0.05"]

FAMILY = {"pvalue": "Direct", "pvalue_network": "Network"}

PAPER_INDICATOR_SET = "nocoword"
PAPER_POPULATION = "nocoword_survivors"
INDICATOR_SETS = {PAPER_INDICATOR_SET: "Three indicators"}
INDICATOR_SETS_SHORT = INDICATOR_SETS.copy()

INDICATORS = {
    "coretweet": dict(name="Co-retweet", item="retweeted post", glyph="RT"),
    "cohashtag": dict(name="Co-hashtag", item="hashtag", glyph="#"),
    "courl": dict(name="Co-URL", item="URL", glyph="www"),
}

# Display names come from the published benchmark.
import pandas as pd
from figstyle import RESULTS, REPRODUCTION

_mapping = pd.read_csv(REPRODUCTION / "inputs/benchmark_mapping.csv")
_populations = pd.read_csv(RESULTS / "dataset_populations.csv")
_eligible = _populations.loc[_populations.population.eq(PAPER_POPULATION)
                             & _populations.io.ge(50) & _populations.control.ge(50), "dataset"]
DATASETS = dict(_mapping.loc[_mapping.dataset.isin(_eligible), ["dataset", "benchmark_name"]].itertuples(index=False, name=None))


def variant_code(edge, node, threshold="direct"):
    """Pipeline identifier, e.g. pvalue_ePRODUCT_nMIN or pvalue_eMIN_p0.01_nDEGREE."""
    if threshold == "direct":
        return f"pvalue_e{edge}_n{node}"
    return f"pvalue_e{edge}_p{threshold}_n{node}"


def variant_name(edge, node, threshold="direct"):
    """Paper name: pair-level aggregation first, e.g. PRODUCT-MIN."""
    name = f"{PAIR_NAMES[edge]}-{ACCOUNT_NAMES[node]}"
    return name if threshold == "direct" else f"{name} ({threshold})"


def variant_tex(edge, node, threshold="direct"):
    name = "\\variant{%s}{%s}" % (PAIR_TEX[edge], ACCOUNT_TEX[node])
    return name if threshold == "direct" else name + f" ($\\alpha={threshold}$)"


def all_variants(thresholds=THRESHOLDS):
    """Variants in display order: (family, edge, node, threshold)."""
    out = []
    for edge in RULE_ORDER:
        for node in RULE_ORDER:
            out.append(("pvalue", edge, node, "direct"))
    for edge in RULE_ORDER:
        for node in ("DEGREE", "CENTRALITY"):
            for t in thresholds:
                out.append(("pvalue_network", edge, node, t))
    return out


def main_variants():
    """Eight main-text variants, with network cutoff 0.05 only."""
    return all_variants(MAIN_THRESHOLDS)
