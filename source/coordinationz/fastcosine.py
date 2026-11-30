from . import fastcosine_core
import json
import numpy as np
import os
from pathlib import Path
import time
from tqdm.auto import tqdm

_cosine_core = fastcosine_core.cosine
_estimate_idf_weights_shuffled_core = fastcosine_core.estimate_idf_weights_shuffled
_null_model_groups_core = fastcosine_core.null_model_groups
_null_model_pvalues_core = fastcosine_core.null_model_pvalues
_null_model_pvalues_streaming_core = fastcosine_core.null_model_pvalues_streaming

def _write_progress_file(progressPath, payload):
    if progressPath is None:
        return
    progressPath = Path(progressPath)
    progressPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = progressPath.with_name(f".{progressPath.name}.tmp")
    with open(tmpPath, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)
        handle.write("\n")
    os.replace(tmpPath, progressPath)


def _make_pbar(desc=None, progressPath=None):
    pbar = None
    started = time.time()
    def inner(current,total):
        nonlocal pbar
        if(pbar is None):
            pbar= tqdm(total=total, desc=desc)
            pbar.refresh()
        pbar.update(current - pbar.n)
        now = time.time()
        elapsed = max(now - started, 0.0)
        rate = (float(current) / elapsed) if elapsed > 0 else None
        remaining = max(int(total) - int(current), 0)
        eta = (remaining / rate) if rate and rate > 0 else None
        _write_progress_file(progressPath, {
            "phase": desc,
            "current": int(current),
            "total": int(total),
            "percent": (float(current) / float(total) * 100.0) if total else 100.0,
            "elapsed_seconds": elapsed,
            "rate_per_second": rate,
            "eta_seconds": eta,
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        })
        if current >= total:
            pbar.close()
    return inner


def _progress_path_for(desc):
    return os.environ.get("COORDINATIONZ_PROGRESS_PATH")


def bipartiteCosine(indexedEdges,
                    weights=None,
                    leftCount=None,
                    rightCount=None,
                    # idf=None, # None, "none", "linear", "smooth", "log", "log1p",
                    threshold=0.0,
                    leftEdges=None,
                    returnDictionary = False,
                    updateCallback=None,
                    callbackUpdateInterval=0):
    """
    Calculate the cosine similarity matrix of a bipartite graph
    given the indexed edges of the bipartite graph.
    
    Parameters:
    ----------
    indexedEdges: np.ndarray
        The indexed edges of the bipartite graph
    # weights: np.ndarray
    #     The weights of the edges in the bipartite graph
    #     default: None (all weights are 1)
    leftCount: int
        The number of nodes on the left side of the bipartite graph
        default: maximum index of the indexedEdges[:, 0] + 1
    rightCount: int
        The number of nodes on the right side of the bipartite graph
        default: maximum index of the indexedEdges[:, 1] + 1
    threshold: float
        The threshold to use for the cosine similarity matrix
        default: 0.0
    leftEdges: np.ndarray or list of 2 element tuples (optional)
        Will only calculate the cosine similarity of the leftEdges pairs
        default: None (calculate all pairs)
    idf: str or None
        The type of idf to use for the cosine similarity.
        Can be:
         - None or "none" for no idf
         - "linear" for an idf term of totalFreq/freq
         - "smoothlinear" for an idf term of (totalFreq+1)/(freq+1)
         - "log" for an idf term of log(totalFreq/freq)
         - "smoothlog for an idf term of log((totalFreq)/(freq+1)+1)
        default: None

    returnDictionary: bool
        If True, return a dictionary of the cosine similarities
        default: False
    updateCallback: str or callable
        If "progress", show a progress bar
        If callable, call the function with two int parameters: current and total
        default: None
    callbackUpdateInterval: int
        The interval at which to update the callback
        default: 0 (update every 10* leftCount iterations
    Returns:
    --------
    tuple: (edges, similarities) if returnDictionary is False
        edges: np.ndarray
            The indexed edges of the cosine similarities above the threshold
        similarities: np.ndarray
            The cosine similarities
    dict: if returnDictionary is True
        A dictionary containing the cosine similarities among the left nodes
    """
    edgesCount = len(indexedEdges)
    indexedEdges = np.array(indexedEdges)

    if(leftCount is None):
        leftCount = np.max(indexedEdges[:, 0]) + 1
    if(rightCount is None):
        rightCount = np.max(indexedEdges[:, 1]) + 1

    if(updateCallback == "progress"):
        updateCallback = _make_pbar("Cosine Similarity", _progress_path_for("Cosine Similarity"))
    
    encodedEdges = np.zeros(edgesCount, dtype=np.int64)
    # edge = left * rightCount + right
    encodedEdges = indexedEdges[:, 0] * rightCount + indexedEdges[:, 1]

    indices = np.argsort(encodedEdges)
    encodedEdges = encodedEdges[indices]
    decodedEdges = np.zeros((edgesCount, 2), dtype=np.int64)
    decodedEdges[:, 0] = encodedEdges // rightCount
    decodedEdges[:, 1] = encodedEdges % rightCount

    if(weights is not None):
        weights = np.array(weights)[indices]


    return _cosine_core(decodedEdges,
                        weights=weights,
                        leftCount=leftCount,
                        rightCount=rightCount,
                        threshold=threshold,
                        leftEdges=leftEdges,
                        returnDictionary=returnDictionary,
                        updateCallback=updateCallback,
                        callbackUpdateInterval=callbackUpdateInterval
                        )


def nullModelPValues(
        bipartiteIndexedEdges,
        weights,
        degreePairs,
        groupOrder,
        groupOffsets,
        originalSimilarities,
        realizations,
        threads=1,
        seed=0,
        totalStubCount=None,
        showProgress=True,
        progressIntervalSeconds=30.0,
        pvalueScreenThreshold=1.0,
        progressCallback=None,
        progressPath=None):
    """
    Calculate null-model p-value statistics in the C extension.

    The returned arrays are aligned to originalSimilarities.
    """
    bipartiteIndexedEdges = np.asarray(bipartiteIndexedEdges, dtype=np.int64)
    degreePairs = np.asarray(degreePairs, dtype=np.int64)
    groupOrder = np.asarray(groupOrder, dtype=np.int64)
    groupOffsets = np.asarray(groupOffsets, dtype=np.int64)
    originalSimilarities = np.asarray(originalSimilarities, dtype=np.float64)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
    if totalStubCount is None:
        totalStubCount = int(np.sum(degreePairs.max(axis=0))) if len(degreePairs) else len(bipartiteIndexedEdges)
    if progressCallback is None and showProgress:
        progressCallback = _make_pbar(
            "C null model realizations",
            progressPath if progressPath is not None else _progress_path_for("C null model realizations"),
        )

    return _null_model_pvalues_core(
        bipartiteIndexedEdges,
        weights,
        degreePairs,
        groupOrder,
        groupOffsets,
        originalSimilarities,
        int(realizations),
        int(threads),
        int(seed),
        int(totalStubCount),
        bool(showProgress),
        float(progressIntervalSeconds),
        float(pvalueScreenThreshold),
        progressCallback,
    )


def nullModelPValuesStreaming(
        bipartiteIndexedEdges,
        weights,
        degreePairs,
        groupOrder,
        groupOffsets,
        originalSimilarities,
        uniqueDegrees,
        realizations,
        repetitionCount=2,
        threads=1,
        seed=0,
        showProgress=True,
        progressIntervalSeconds=30.0,
        pvalueScreenThreshold=1.0,
        progressCallback=None,
        progressPath=None):
    """
    Calculate normalized null-model p-values by streaming full realizations in C.

    The `workers_used` field reports the OpenMP team size observed in the sampler.
    """
    bipartiteIndexedEdges = np.asarray(bipartiteIndexedEdges, dtype=np.int64)
    degreePairs = np.asarray(degreePairs, dtype=np.int64)
    groupOrder = np.asarray(groupOrder, dtype=np.int64)
    groupOffsets = np.asarray(groupOffsets, dtype=np.int64)
    originalSimilarities = np.asarray(originalSimilarities, dtype=np.float64)
    uniqueDegrees = np.asarray(uniqueDegrees, dtype=np.int64)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
    if progressCallback is None and showProgress:
        progressCallback = _make_pbar(
            "C streaming null model realizations",
            progressPath if progressPath is not None else _progress_path_for("C streaming null model realizations"),
        )

    return _null_model_pvalues_streaming_core(
        bipartiteIndexedEdges,
        weights,
        degreePairs,
        groupOrder,
        groupOffsets,
        originalSimilarities,
        uniqueDegrees,
        int(realizations),
        int(repetitionCount),
        int(threads),
        int(seed),
        bool(showProgress),
        float(progressIntervalSeconds),
        float(pvalueScreenThreshold),
        progressCallback,
    )


def nullModelGroups(
        similarityEdges,
        leftDegrees,
        showProgress=True,
        progressIntervalSeconds=30.0,
        progressCallback=None,
        progressPath=None):
    """
    Build degree-pair group arrays for null-model p-value calculation.
    """
    similarityEdges = np.asarray(similarityEdges, dtype=np.int64)
    leftDegrees = np.asarray(leftDegrees, dtype=np.int64)
    if progressCallback is None and showProgress:
        progressCallback = _make_pbar(
            "C null model grouping",
            progressPath if progressPath is not None else _progress_path_for("C null model grouping"),
        )

    return _null_model_groups_core(
        similarityEdges,
        leftDegrees,
        bool(showProgress),
        float(progressIntervalSeconds),
        progressCallback,
    )


def estimateIDFWeightsShuffled(
        bipartiteIndexedEdges,
        leftCount,
        rightCount,
        idf,
        realizations=100,
        threads=1,
        seed=0,
        showProgress=True,
        progressIntervalSeconds=30.0,
        progressCallback=None,
        progressPath=None):
    """
    Estimate shuffled IDF weights for each original edge in the C extension.
    """
    bipartiteIndexedEdges = np.asarray(bipartiteIndexedEdges, dtype=np.int64)
    if idf is None or str(idf).lower() == "none":
        return None
    if progressCallback is None and showProgress:
        progressCallback = _make_pbar(
            "C IDF estimation",
            progressPath if progressPath is not None else _progress_path_for("C IDF estimation"),
        )

    return _estimate_idf_weights_shuffled_core(
        bipartiteIndexedEdges,
        int(leftCount),
        int(rightCount),
        str(idf).lower(),
        int(realizations),
        int(threads),
        int(seed),
        bool(showProgress),
        float(progressIntervalSeconds),
        progressCallback,
    )









def _slowCosineThresholded(matrix, threshold, showProgress=True):
    results = {}
    fromNormalizations = np.sqrt(matrix.power(2).sum(axis=1))

    indicesRange = range(matrix.shape[0])
    if(showProgress):
        indicesRange = tqdm(indicesRange, desc="Calculating cosine similarity", leave=False)

    # Iterate over each row to calculate cosine similarity with all other rows
    for fromIndex in indicesRange:
        if fromNormalizations[fromIndex] == 0:
            continue  # Skip rows with no connections to avoid division by zero
        dotProducts = matrix[fromIndex].dot(matrix.transpose())
        similarities = dotProducts / (fromNormalizations[fromIndex] * fromNormalizations.transpose())
        # similarities is a scipy.sparse._coo.coo_matrix
        similaritiesValues = similarities.data
        toIndices = similarities.col
        if(threshold>0):
            mask = similaritiesValues > threshold
            toIndices = toIndices[mask]
            similaritiesValues = similaritiesValues[mask]
        for edgeIndex, toIndex in enumerate(toIndices):
            if(toIndex>fromIndex):
                results[(fromIndex,toIndex)] = similaritiesValues[edgeIndex]
    return results


def bipartiteSlowCosineThresholded(indexedEdges, leftCount=None, rightCount=None, threshold=0.0):
    """
    Calculate the cosine similarity matrix of a bipartite graph
    given the indexed edges of the bipartite graph.

    Parameters:
    ----------
    indexedEdges: np.ndarray
        The indexed edges of the bipartite graph
    leftCount: int
        The number of nodes on the left side of the bipartite graph
    rightCount: int
        The number of nodes on the right side of the bipartite graph
    threshold: float
        The threshold to use for the cosine similarity matrix
    Returns:
    --------
    cosineSimilarities: dict
        A dictionary containing the cosine similarities among the left nodes
    """
    # import csr_matrix
    from scipy.sparse import csr_matrix
    data = np.ones(len(indexedEdges))
    fromIndices = indexedEdges[:, 0]
    toIndices = indexedEdges[:, 1]

    if(leftCount is None):
        leftCount = np.max(fromIndices) + 1
    if(rightCount is None):
        rightCount = np.max(toIndices) + 1

    adjacencyMatrix = csr_matrix((data, (fromIndices, toIndices)), shape=(leftCount, rightCount))

    return _slowCosineThresholded(adjacencyMatrix, threshold)



def bipartiteSlowCosine(indexedEdges, leftCount=None, rightCount=None):
    """
    Calculate the cosine similarity matrix of a bipartite graph
    given the indexed edges of the bipartite graph.

    Parameters:
    ----------
    indexedEdges: np.ndarray
        The indexed edges of the bipartite graph
    leftCount: int
        The number of nodes on the left side of the bipartite graph
    rightCount: int
        The number of nodes on the right side of the bipartite graph

    Returns:
    --------
    cosineMatrix: csr_matrix
        The cosine similarity matrix of the bipartite graph in CSR format
    """
    from scipy.sparse import csr_matrix
    data = np.ones(len(indexedEdges))
    fromIndices = indexedEdges[:, 0]
    toIndices = indexedEdges[:, 1]

    if(leftCount is None):
        leftCount = np.max(fromIndices) + 1
    if(rightCount is None):
        rightCount = np.max(toIndices) + 1

    adjacencyMatrix = csr_matrix((data, (fromIndices, toIndices)), shape=(leftCount, rightCount))
    fromNormalized = np.sqrt(adjacencyMatrix.power(2).sum(axis=1))
    normalizedMatrix = adjacencyMatrix.multiply(1 / fromNormalized)

    cosineMatrix = normalizedMatrix.dot(normalizedMatrix.transpose())
    return cosineMatrix
