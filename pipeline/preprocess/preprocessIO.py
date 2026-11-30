"""Normalize trusted IO and control benchmark inputs to a joint CSV."""

import argparse
from pathlib import Path

from coordinationz import load_config
from coordinationz.preprocess_utilities import preprocessIOData


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("-c", "--config", default="config_paper.toml")
    args = parser.parse_args()
    paths = load_config(args.config)["paths"]
    destination = Path(paths["PREPROCESSED_DATASETS"]) / f"{args.dataset}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    preprocessIOData(args.dataset, Path(paths["IO_DATASETS"]), destination)


if __name__ == "__main__":
    main()
