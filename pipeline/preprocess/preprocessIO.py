"""Normalize trusted IO and control benchmark inputs to a joint CSV."""

import argparse
from pathlib import Path

from coordinationz import load_config
from coordinationz.preprocess_utilities import preprocessBenchmarkData, preprocessIOData


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("-c", "--config", default="config_paper.toml")
    parser.add_argument("--input", type=Path, nargs="+",
                        help="Anonymized CSV or Parquet files from one benchmark campaign")
    args = parser.parse_args()
    paths = load_config(args.config)["paths"]
    destination = Path(paths["PREPROCESSED_DATASETS"]) / f"{args.dataset}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.input:
        preprocessBenchmarkData(args.input, destination)
    else:
        preprocessIOData(args.dataset, Path(paths["IO_DATASETS"]), destination)


if __name__ == "__main__":
    main()
