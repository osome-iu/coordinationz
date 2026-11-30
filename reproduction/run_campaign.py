"""Generate paper-compatible rankings from a downloaded Seçkin–Pote campaign."""

import argparse
from pathlib import Path
import subprocess
import sys

from coordinationz import load_config


ROOT = Path(__file__).resolve().parents[1]
INDICATORS = ["coretweet", "cohashtag", "courl"]


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Local campaign stem from the benchmark mapping")
    parser.add_argument("--input", nargs="+", type=Path, required=True,
                        help="Downloaded files for this campaign, in input order")
    parser.add_argument("-c", "--config", type=Path, default=ROOT / "config_paper.toml")
    parser.add_argument("--include-coword", action="store_true",
                        help="Also generate the supplementary four-indicator rankings")
    parser.add_argument("--save-occurrences", action="store_true",
                        help="Keep local occurrence lists needed for the Cuba Figure 4 analysis")
    args = parser.parse_args()
    paths = load_config(args.config)["paths"]
    networks = Path(paths["NETWORKS"])
    tables = Path(paths["TABLES"])

    run("pipeline/preprocess/preprocessIO.py", args.dataset, "-c", args.config,
        "--input", *args.input)
    checkpoint_flag = ["--save-occurrences"] if args.save_occurrences else []
    run("pipeline/indicators.py", args.dataset, "-c", args.config, "-s", "paper_nocoword",
        *checkpoint_flag)

    for name, indicators in [("nocoword", INDICATORS), ("all4", [*INDICATORS, "coword"])]:
        if name == "all4":
            if not args.include_coword:
                break
            run("pipeline/indicators.py", args.dataset, "-c", args.config, "-s", "paper_all4",
                "-i", "coword")
            # Reuse the exact same three indicator networks in both comparisons.
            prefixes = [f"{args.dataset}_paper_nocoword"] * 3 + [f"{args.dataset}_paper_all4"]
            survivor_flags = []
        else:
            prefixes = [f"{args.dataset}_paper_nocoword"] * 3
            survivor_flags = [
                "--nodes-csv", tables / f"{args.dataset}_paper_nocoword_filter_survivor_nodes.csv",
            ]

        run("pipeline/aggregate_indicator_variants.py",
            "--networks", *(networks / f"{prefix}_{indicator}.xnet"
                            for prefix, indicator in zip(prefixes, indicators)),
            "--network-names", *indicators, "--name", f"{args.dataset}_{name}",
            "--tables-dir", tables, "--networks-dir", networks, "--no-visual-xnet",
            *survivor_flags)


if __name__ == "__main__":
    main()
