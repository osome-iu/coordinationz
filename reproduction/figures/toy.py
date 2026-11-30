"""The four-account worked example used in the method figures (from the slides).

Accounts: 0 purple, 1 teal, 2 amber, 3 coral.  Items: four hashtags.
All numbers shown in the schematics are computed here, including the
null-model p-values, so the drawings stay consistent with the method.
"""
import itertools
import numpy as np

# occurrences (account, item): the multigraph edge list
EDGES = [(0, 0), (0, 1), (0, 1),
         (1, 0), (1, 1),
         (2, 0), (2, 0), (2, 2), (2, 3),
         (3, 2), (3, 2), (3, 2)]
N_ACC, N_ITEM = 4, 4
COUNTS = np.zeros((N_ACC, N_ITEM), int)
for a, j in EDGES:
    COUNTS[a, j] += 1
ACTIVITY = COUNTS.sum(1)                      # item occurrences per account
POPULARITY = COUNTS.sum(0)                    # occurrences per item
DF = (COUNTS > 0).sum(0)                      # distinct accounts per item
IDF = np.log(1 + N_ACC / DF)
TFIDF = COUNTS * IDF


def cosine_matrix(x):
    n = np.linalg.norm(x, axis=1)
    return (x @ x.T) / np.outer(n, n)


SIM = cosine_matrix(TFIDF)
PAIRS = list(itertools.combinations(range(N_ACC), 2))


def shuffled_edges(rng):
    """One shuffle: keep the account column, permute the item column."""
    items = rng.permutation([j for _, j in EDGES])
    return [(a, int(j)) for (a, _), j in zip(EDGES, items)]


def null_pvalues(draws=100000, seed=5):
    """Activity-matched null for every pair of the toy example.

    Items are drawn from the occurrence list (with replacement here, because
    two representative accounts per distinct activity need more occurrences
    than exist); cosines use the mean IDF of 100 shuffled graphs.
    """
    rng = np.random.default_rng(seed)
    occ = np.array([j for _, j in EDGES])
    acc = np.array([a for a, _ in EDGES])
    idfs = []
    for _ in range(100):
        c = np.zeros((N_ACC, N_ITEM), int)
        np.add.at(c, (acc, rng.permutation(occ)), 1)
        d = (c > 0).sum(0)
        idfs.append(np.where(d > 0, np.log(1 + N_ACC / np.maximum(d, 1)), 0))
    idf = np.mean(idfs, axis=0)
    out, nulls = {}, {}
    for a, b in PAIRS:
        ka, kb = ACTIVITY[a], ACTIVITY[b]
        xa = np.zeros((draws, N_ITEM)); xb = np.zeros((draws, N_ITEM))
        da = occ[rng.integers(0, len(occ), (draws, ka))]
        db = occ[rng.integers(0, len(occ), (draws, kb))]
        for j in range(N_ITEM):
            xa[:, j] = (da == j).sum(1); xb[:, j] = (db == j).sum(1)
        xa *= idf; xb *= idf
        s = (xa * xb).sum(1) / np.sqrt((xa**2).sum(1) * (xb**2).sum(1))
        if SIM[a, b] > 0:
            out[(a, b)] = (1 + (s >= SIM[a, b] - 1e-12).sum()) / (1 + draws)
        else:
            out[(a, b)] = 1.0
        nulls[(a, b)] = s
    return out, nulls


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    print("counts\n", COUNTS, "\nactivity", ACTIVITY, "\ndf", DF, "\nidf", IDF)
    print("tfidf\n", TFIDF, "\ncosine\n", SIM)
    p, _ = null_pvalues()
    for k, v in p.items():
        print(k, round(SIM[k], 3), round(v, 4))
