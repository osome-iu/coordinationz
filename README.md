# CoordinationZ

CoordinationZ estimates whether two accounts' shared activity is unusual given how active the accounts are and how often each item is shared. The package contains the activity-conditioned null model. The repository also provides the scripts for reproducing the figures in *A null model to detect coordinated online behavior integrating evidence from multiple indicators*. [Preprint](https://doi.org/10.48550/arXiv.2610.17533)

## Install

```bash
python -m pip install coordinationz
```

Wheels are built for CPython 3.10–3.12 on Linux x86-64, macOS (Apple Silicon and Intel), and Windows x86-64. The wheels include the OpenMP runtime and honor the sampler's `workers` argument. Building from source requires a C compiler with OpenMP support. With Apple Clang, install `libomp` and run `python -m pip install . -Csetup-args=-Dopenmp_prefix="$(brew --prefix libomp)"`. Use version 0.3.1 or newer.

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

From a Git checkout, install the plotting dependencies and run the figure scripts:

```bash
python -m pip install '.[figures]'
python reproduction/figures/make_all.py
```

This writes vector PDFs and SVGs to `reproduction/rendered/` using the bundled aggregate figure inputs. Use the replication guide to go from the Seçkin–Pote Zenodo campaign exports to the normalized inputs, rankings, and figures. [Replication guide](docs/replication.md) The historical INCAS and community workflows are available in the [0.2.2 source](https://github.com/osome-iu/coordinationz/tree/v0.2.2). See [release instructions](docs/releasing.md) for PyPI publishing.
