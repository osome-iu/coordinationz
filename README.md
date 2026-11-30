# CoordinationZ

CoordinationZ estimates whether two accounts' shared activity is unusual given how active the accounts are and how often each item is shared. The package contains the activity-conditioned null model. The repository also provides the scripts for reproducing the figures in *A null model to detect coordinated online behavior integrating evidence from multiple indicators*. [Preprint](https://doi.org/10.48550/arXiv.2610.17533)

## Install

```bash
python -m pip install coordinationz
```

Precompiled wheels are available for CPython 3.10–3.12 on Linux x86-64 (glibc), macOS (Apple Silicon and Intel), and Windows x86-64. Pip installs the wheel when it matches your platform. The wheel includes the OpenMP runtime, so parallel sampling via `workers` works out of the box. If there is no wheel for your platform, see [Build from source](#build-from-source).

## Run a small example

Each tuple represents one occurrence. Keep repeated account–item tuples to preserve counts.

```python
from coordinationz.nullmodel import bipartiteNullModelSimilarity

occurrences = [
    ("a", "post-1"), ("a", "post-2"), ("a", "post-2"),
    ("b", "post-1"), ("b", "post-2"), ("c", "post-3"),
]
result = bipartiteNullModelSimilarity(
    occurrences,
    backend="c_streaming",
    idf="smoothlog",
    realizations=10_000,
    workers=2,
    seed=9999,
    showProgress=False,
)
print("Sampler workers:", result["workers_used"])
for (i, j), similarity, p in zip(
    result["indexedEdges"], result["similarities"], result["pvalues"]
):
    print(result["labels"][i], result["labels"][j], similarity, p)
```

The output contains pairs with positive observed similarity. A missing indicator contributes a value of one in the ranking pipeline. Combined pair and account scores are ranking statistics. See the replication guide for the filters and scoring rules.

## Reproduce the figures

From a Git checkout, install the released package with its plotting dependencies and run the figure scripts.

```bash
python -m pip install "coordinationz[figures]"
python reproduction/figures/make_all.py
```

This writes vector PDFs and SVGs to `reproduction/rendered/` using the bundled aggregate figure inputs. The replication guide explains how to preprocess the Seçkin–Pote Zenodo campaign exports and regenerate those inputs. [Replication guide](docs/replication.md)

## Cite this work

If you use CoordinationZ or its replication code, please cite the preprint. [arXiv](https://arxiv.org/abs/2610.17533)

```bibtex
@misc{silva2026coordinationz,
  author        = {Filipi Nascimento Silva and Manita Pote and Lake Yin
                   and David Axelrod and Ashwin Balasubramanian and Luca Luceri
                   and Filippo Menczer and Alessandro Flammini},
  title         = {A null model to detect coordinated online behavior
                   integrating evidence from multiple indicators},
  year          = {2026},
  eprint        = {2610.17533},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SI},
  doi           = {10.48550/arXiv.2610.17533},
  url           = {https://arxiv.org/abs/2610.17533}
}
```

## Build from source

Building from a Git checkout requires a C compiler with OpenMP support. On Linux and Windows, run this command from the repository root after setting up the compiler.

```bash
python -m pip install .
```

With Apple Clang, install OpenMP with Homebrew and pass its location to the build.

```bash
brew install libomp
python -m pip install . -Csetup-args=-Dopenmp_prefix="$(brew --prefix libomp)"
```

See the release guide for the wheel build and publishing workflow. [Release guide](docs/releasing.md)
