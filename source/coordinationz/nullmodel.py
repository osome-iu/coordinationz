
# from __future__ import annotations

import numpy as np
from tqdm.auto import tqdm
from itertools import combinations
import multiprocessing as mp
from multiprocessing import Pool
from array import array
from . import fastcosine
from numpy.random import SeedSequence, default_rng
from scipy.stats import rankdata
# import tracemalloc
from contextlib import closing

# fastcosine

def _tqdmDummy(*args, **kwargs):
    return args[0]

def _processBatch(parameters):
        batchRealizations,currentTQDM, \
        allowedCombinations, \
        repeatedUniqueLeftDegreesIndices, \
        shuffledEdges,allWeights,rightCount, \
        repeatedUniqueLeftDegrees, \
        isSingleBatch,childSeed, \
        normalizeRealizationsPerDegreePair = parameters \


        # properly handling multiprocessing random number generation
        if(childSeed is not None):
            rng = default_rng(childSeed)
        else:
            rng = default_rng()

        realizationsRange = range(batchRealizations)
        if(isSingleBatch):
            realizationsRange = currentTQDM(realizationsRange, desc="Null model realizations")

        batchDegreePair2similarity = {}
        if allowedCombinations is not None:
            allowedCombinationsArray = np.asarray(allowedCombinations, dtype=np.int64)
        else:
            allowedCombinationsArray = None

        degreePair2CombinationOptions = None
        if normalizeRealizationsPerDegreePair:
            degreePair2CombinationOptions = {}
            if allowedCombinationsArray is None:
                edgeCombinations = combinations(range(len(repeatedUniqueLeftDegrees)), 2)
            else:
                edgeCombinations = allowedCombinationsArray
            for fromIndex, toIndex in edgeCombinations:
                fromIndex = int(fromIndex)
                toIndex = int(toIndex)
                fromDegree = repeatedUniqueLeftDegrees[fromIndex]
                toDegree = repeatedUniqueLeftDegrees[toIndex]
                degreeEdge = (min(fromDegree, toDegree), max(fromDegree, toDegree))
                if degreeEdge not in degreePair2CombinationOptions:
                    degreePair2CombinationOptions[degreeEdge] = []
                degreePair2CombinationOptions[degreeEdge].append((fromIndex, toIndex))
            degreePair2CombinationOptions = {
                degreePair: np.asarray(combinationList, dtype=np.int64)
                for degreePair, combinationList in degreePair2CombinationOptions.items()
            }

        batchReducedShuffledEdges = np.zeros((len(repeatedUniqueLeftDegreesIndices), 2), dtype=int)
        batchReducedShuffledEdges[:,0] = repeatedUniqueLeftDegreesIndices


        for _ in realizationsRange:
            if allowedCombinationsArray is not None:
                edgeCombinations = allowedCombinationsArray
            else:
                edgeCombinations = combinations(range(len(repeatedUniqueLeftDegrees)), 2)
            # FIXME: There is a chance that the combination of degrees may be larger than the number of edges
            # For now, if that is the case, it will enable replacement
            # Once that only degrees combinations existing in the data will be used
            # then we can remove the replacement
            if(len(shuffledEdges[:,1])<len(batchReducedShuffledEdges)):
                choiceIndices = rng.choice(len(shuffledEdges[:,1]), len(batchReducedShuffledEdges), replace=True)
            else:
                choiceIndices = rng.choice(len(shuffledEdges[:,1]), len(batchReducedShuffledEdges), replace=False)

            batchReducedShuffledEdges[:,1] = shuffledEdges[choiceIndices,1]
            if(allWeights is not None):
                weights = allWeights[choiceIndices]
            else:
                weights = None

            # FIXME: Incude the option to choose the similarity metric
            # or to send a custom function
            modelSimilarityDictionary={}
            modelSimilarityDictionary = fastcosine.bipartiteCosine(
                batchReducedShuffledEdges,
                weights=weights,
                rightCount=rightCount,
                returnDictionary=True,
                leftEdges=allowedCombinationsArray,
                threshold=0.0,
            )

            if normalizeRealizationsPerDegreePair:
                for degreeEdge, combinationOptions in degreePair2CombinationOptions.items():
                    randomIndex = rng.integers(len(combinationOptions))
                    fromIndex = int(combinationOptions[randomIndex, 0])
                    toIndex = int(combinationOptions[randomIndex, 1])
                    similarity = modelSimilarityDictionary.get((fromIndex, toIndex), 0.0)
                    if(degreeEdge not in batchDegreePair2similarity):
                        # Keep compact C-level doubles to reduce Python object memory pressure.
                        batchDegreePair2similarity[degreeEdge] = array("d")
                    batchDegreePair2similarity[degreeEdge].append(similarity)
                continue

            for fromIndex, toIndex in edgeCombinations:
                if(fromIndex==toIndex):
                    continue
                combinationIndices = (int(fromIndex), int(toIndex))
                if(combinationIndices not in modelSimilarityDictionary):
                    similarity=0.0
                else:
                    similarity = modelSimilarityDictionary[combinationIndices]
                fromDegree = repeatedUniqueLeftDegrees[combinationIndices[0]]
                toDegree = repeatedUniqueLeftDegrees[combinationIndices[1]]
                degreeEdge = (min(fromDegree, toDegree), max(fromDegree, toDegree))
                if(degreeEdge not in batchDegreePair2similarity):
                    # Keep compact C-level doubles to reduce Python object memory pressure.
                    batchDegreePair2similarity[degreeEdge] = array("d")
                batchDegreePair2similarity[degreeEdge].append(similarity)
        return batchDegreePair2similarity

# repetitionCount*realizations = 10000


def calculateRightIDFWeights(bipartiteIndexedEdges, leftCount, rightCount, idf):
    # weights = None
    right2IDF = None
    if(idf is not None and idf.lower() != "none"):
        idfLeftCount = leftCount
        right2IDF = np.zeros(rightCount, dtype=np.float64)
        rightCounts = np.zeros(rightCount, dtype=np.float64)
        # calculate on the Unique right counts
        # get unique edges
        bipartiteIndexedUniqueEdges = np.unique(bipartiteIndexedEdges, axis=0)
        rightBinCounts = np.bincount(bipartiteIndexedUniqueEdges[:, 1])
        # rightBinCounts = np.bincount(bipartiteIndexedEdges[:, 1])
        rightCounts[:len(rightBinCounts)] = rightBinCounts
        if(idf.lower() == "linear"):
            right2IDF = idfLeftCount / rightCounts# unique
        elif(idf.lower() == "smoothlinear"):
            right2IDF = (idfLeftCount + 1) / (rightCounts + 1)
        elif(idf.lower() == "log"):
            right2IDF = np.log(idfLeftCount / rightCounts)
        elif(idf.lower() == "smoothlog"):
            right2IDF = np.log((idfLeftCount / rightCounts) + 1)
        else:
            raise ValueError(f"Invalid idf type: {idf}")
    return right2IDF
    #     weights = right2IDF[bipartiteIndexedEdges[:, 1]]
    #     # print("weights: ",len(weights),"edges: ",len(indexedEdges))
    # # print("weights:",weights)
    # return weights
    
def calculateIDFWeights(bipartiteIndexedEdges, leftCount, rightCount, idf):
    right2IDF = calculateRightIDFWeights(bipartiteIndexedEdges, leftCount, rightCount, idf)
    if(right2IDF is None):
        return None
    weights = right2IDF[bipartiteIndexedEdges[:, 1]]
    return weights

def estimateIDFWeightsShuffled(
        bipartiteIndexedEdges,
        leftCount,
        rightCount,
        idf,
        realizations=10000,
        showProgress=True,
        workers=1,
        seed=0,
        progressIntervalSeconds=30.0):
    avgWeights = fastcosine.estimateIDFWeightsShuffled(
        bipartiteIndexedEdges,
        leftCount,
        rightCount,
        idf,
        realizations=realizations,
        threads=workers,
        seed=seed,
        showProgress=showProgress,
        progressIntervalSeconds=progressIntervalSeconds,
    )

    # varCoefficients = stdWeights/avgWeights
    # print("Average varCoefficients",np.nanmean(varCoefficients))
    # print("Max varCoefficients",np.nanmax(varCoefficients))
    # print("Min varCoefficients",np.nanmin(varCoefficients))
    # print("Median varCoefficients",np.nanmedian(varCoefficients))
    # print("Std varCoefficients",np.nanstd(varCoefficients))
    
    return avgWeights


def bipartiteNullModelSimilarity(
        bipartiteEdges,
        scoreType=["pvalue"], # "pvalue", "zscore", "quantile", "quantilesimilarity" are valid
        realizations = 10000,
        repetitionCount = 2,
        minSimilarity = 0.0,
        idf = None, # None, "none", "log","log1p",
        IDFWeightsRealizations = 100,
        returnDegreeSimilarities = False,
        returnDegreeValues = False,
        showProgress=True,
        batchSize = 100,
        workers = -1,
        normalizeRealizationsPerDegreePair = True,
        backend = "c_streaming",
        seed = 0,
        progressIntervalSeconds = 30.0,
        pvalueScreenThreshold = 1.0,
        ):
    """
    Calculate the null model similarity of a bipartite graph
    given the indexed edges of the bipartite graph.

    Parameters:
    ----------
    bipartiteEdges: np.ndarray
        The indexed edges of the bipartite graph
    scoreType: string or list containing "pvalue", "zscore", "quantile", "quantilesimilarity" or "onlynullmodel"
        The type of score to calculate, can be "pvalue", "zscore",
        "quantile","quantilesimilarity", or "onlynullmodel",
        "onlynullmodel" is currently not implemented and raises NotImplementedError.
        if "quantile" is used, then it will return the quantile of the similarity across all possible links
        defaults to ["pvalue"]
    realizations: int
        The number of realizations to use for the null model
        if 0, then it will only return the similarities,
        defaults to 10000
    repetitionCount: int
        The number of times to repeat the degrees for the null model.
        Only values > 2 are valid, defaults to 2
    minSimilarity: float
        The minimum similarity to consider for the null model
        defaults to 0.0
    idf: str or None
        The type of idf to use for the cosine similarity.
        Can be:
         - None or "none" for no idf
         - "linear" for an idf term of totalFreq/freq
         - "smoothlinear" for an idf term of (totalFreq+1)/(freq+1)
         - "log" for an idf term of log(totalFreq/freq)
         - "smoothlog for an idf term of log((totalFreq)/(freq+1)+1)
        default: None
    IDFWeightsRealizations: int
        The number of realizations to use for estimating the idf weights of the
        null model.
        defaults to 1000
    returnDegreeSimilarities: bool
        Whether to return the degree similarities
        defaults to False
    returnDegreeValues: bool
        Whether to return the degree values
        defaults to False
    showProgress: bool
        Whether to show the progress bar
        defaults to True
    storeAllSimilarities: bool
        Whether to store all similarities in the null model
    batchSize: int
        The batch size to use for the parallel processing
        defaults to 100
    workers: int
        Number of native OpenMP threads to request. Use -1 to request the CPU
        count or 1 for a serial run. The OpenMP runtime may limit the team size.
        defaults to -1
    normalizeRealizationsPerDegreePair: bool
        If True, normalizes null sampling so each degree pair gets exactly
        `realizations` samples overall. This avoids over-representing degree
        pairs that have more repeated combinations.
        defaults to True
    backend: str
        Null-model backend. The supported backend is "c_streaming", which uses
        the C extension with OpenMP threads and releases the Python GIL.
        defaults to "c_streaming"
    seed: int
        Base seed for the C backend. The Python backend keeps its historical
        SeedSequence behavior when this is not used.
        defaults to 0
    progressIntervalSeconds: float
        Minimum interval for C backend progress updates.
        defaults to 30.0

    Returns:
    --------
    returnValue: dict
        A dictionary containing the indexed edges, the similarities, the pvalues and the labels of the nodes.
        Streaming runs also report their actual OpenMP team size as `workers_used`.
        If returnDegreeSimilarities is True, then the dictionary will also
        contain the degree similarities.
        If returnDegreeValues is True, then the dictionary will also contain
        the degrees of the nodes in indexed order.
    """
    # print all parameters:
    # print("bipartiteEdges: ",bipartiteEdges)
    # print("scoreType: ",scoreType)
    # print("realizations: ",realizations)
    # print("repetitionCount: ",repetitionCount)
    # print("minSimilarity: ",minSimilarity)
    # print("idf: ",idf)
    # print("IDFWeightsRealizations: ",IDFWeightsRealizations)
    # print("returnDegreeSimilarities: ",returnDegreeSimilarities)
    # print("returnDegreeValues: ",returnDegreeValues)
    # print("showProgress: ",showProgress)
    # print("batchSize: ",batchSize)
    # print("workers: ",workers)
    # print("\n")

    # scoreType can be a list or string, "pvalue", "onlynullmodel"
    # "onlynullmodel" can not be used in list
    
    if(isinstance(scoreType, str)):
        scoreTypes = set([scoreType])
    else:
        scoreTypes = set(scoreType)

    if("onlynullmodel" in scoreTypes):
        if(len(scoreTypes)>1):
            raise ValueError("onlynullmodel can not be used with other score types")
        raise NotImplementedError("scoreType='onlynullmodel' is not implemented in the current null model.")


    shouldCalculatePvalues = "pvalue" in scoreTypes
    shouldCalculateZScores = "zscore" in scoreTypes
    onlyNullModel = "onlynullmodel" in scoreTypes

    if(shouldCalculateZScores and realizations <= 0):
        raise ValueError("scoreType='zscore' requires realizations > 0.")

    currentTQDM = tqdm if showProgress else _tqdmDummy
    
    if(workers == -1):
        workers = mp.cpu_count()
    elif(workers <= 0):
        workers = 1

    if(batchSize <= 0):
        raise ValueError("batchSize must be a positive integer.")
    if(str(backend).lower() not in {"c_streaming", "c", "openmp"}):
        raise ValueError("Only backend='c_streaming' is supported.")
    if returnDegreeSimilarities:
        raise ValueError("backend='c_streaming' does not support returnDegreeSimilarities=True.")
    if not normalizeRealizationsPerDegreePair:
        raise ValueError("backend='c_streaming' currently requires normalizeRealizationsPerDegreePair=True.")
    
    # reindexing the edges
    # if bipartiteEdges is not nupmy array, then convert it to numpy array
    # if(not isinstance(bipartiteEdges, np.ndarray)):
    #     bipartiteEdges = np.array(bipartiteEdges)
    bipartiteIndexedEdges = np.zeros((len(bipartiteEdges),2), dtype=int)
    # bipartiteEdges is a python list of tuples
    leftIndex2Label = list(set( edge[0] for edge in bipartiteEdges))
    leftLabel2Index = {label: index for index, label in enumerate(leftIndex2Label)}
    rightIndex2Label = list(set( edge[1] for edge in bipartiteEdges))
    rightLabel2Index = {label: index for index, label in enumerate(rightIndex2Label)}
    
    # create indexed edges in a numpy array integers
    bipartiteIndexedEdges[:,0] = [leftLabel2Index[edge[0]] for edge in bipartiteEdges]
    bipartiteIndexedEdges[:,1] = [rightLabel2Index[edge[1]] for edge in bipartiteEdges]

    leftCount = len(leftIndex2Label)
    rightCount = len(rightIndex2Label)


    weights = calculateIDFWeights(bipartiteIndexedEdges, leftCount, rightCount, idf)
        # print("weights: ",len(weights),"edges: ",len(indexedEdges))
    # print("weights:",weights)
    
    similarityDataIndices = None
    similarityDataValues = None
    
    if(not onlyNullModel):
        for _ in currentTQDM(range(1), desc="Calculating original similarity matrix"):
            # similarityDictionary = bipartiteCosineSimilarityMatrixThresholded(bipartiteIndexedEdges,leftCount=leftCount,rightCount=rightCount,threshold=minSimilarity)
            similarityDataIndices, similarityDataValues = fastcosine.bipartiteCosine(
                bipartiteIndexedEdges,
                weights=weights,
                leftCount=leftCount,
                rightCount=rightCount,
                returnDictionary=False,
                updateCallback = "progress" if showProgress else None,
                threshold=minSimilarity,
            )
            # {(4654, 5164): 0.5051814855409226, (7766, 12298): 0.5477225575051662, (10260, 23710): 0.5000000000000001, (12490, 16857): 0.5454545454545455, (15455, 19562): 0.5000000000000001, (15548, 20969): 0.5222329678670936}

    leftDegrees = np.bincount(bipartiteIndexedEdges[:, 0], minlength=leftCount).astype(np.int64)
    rightDegrees = np.bincount(bipartiteIndexedEdges[:, 1], minlength=rightCount).astype(np.int64)

    uniqueDegreePairs = np.empty((0, 2), dtype=np.int64)
    groupOrder = np.empty(0, dtype=np.int64)
    groupOffsets = np.zeros(1, dtype=np.int64)
    if(similarityDataIndices is not None and len(similarityDataIndices) > 0):
        groupData = fastcosine.nullModelGroups(
            similarityDataIndices,
            leftDegrees,
            showProgress=showProgress,
            progressIntervalSeconds=progressIntervalSeconds,
        )
        uniqueDegreePairs = groupData["degree_pairs"]
        groupOrder = groupData["group_order"]
        groupOffsets = groupData["group_offsets"]
    
    if(onlyNullModel):
        # calculate degrees for each node on both sides


        uniqueLeftDegrees = np.unique(leftDegrees)
        # uniqueRightDegrees = np.unique(rightDegrees) # not used

        # Need to repeat at least one time so that we can calculate the similarity
        # between nodes with the same degree
        repeatedUniqueLeftDegrees = np.repeat(uniqueLeftDegrees, repetitionCount)
        repeatedUniqueLeftDegreesIndices = np.repeat(np.arange(len(repeatedUniqueLeftDegrees)), repeatedUniqueLeftDegrees)

        repeatedUniqueLeftDegrees = repeatedUniqueLeftDegrees.astype(int)
        allowedCombinations = None
    else:
        # use degrees from the degreePairsInSimilarity
        uniqueLeftDegrees = np.unique(uniqueDegreePairs)
        # print(uniqueLeftDegrees)
        repeatedUniqueLeftDegrees = np.repeat(uniqueLeftDegrees, repetitionCount)
        # setdtype to int
        repeatedUniqueLeftDegrees = repeatedUniqueLeftDegrees.astype(int)
        # print(repeatedUniqueLeftDegrees)
        repeatedUniqueLeftDegreesIndices = np.repeat(np.arange(len(repeatedUniqueLeftDegrees)), repeatedUniqueLeftDegrees)

        allowedCombinations = None
    
    # print("\n")
    # print("degreePairsInSimilarity",degreePairsInSimilarity)
    # print("uniqueLeftDegrees", uniqueLeftDegrees)
    # print("repeatedUniqueLeftDegrees", repeatedUniqueLeftDegrees)
    # print("repeatedUniqueLeftDegreesIndices", repeatedUniqueLeftDegreesIndices)
    # print("degreeCombinationIndices", list(combinations(range(len(repeatedUniqueLeftDegrees)), 2)))
    # print("allowedCombinations", allowedCombinations)
    # print("\n")

    degreePair2similarityComplete = {}

    
    cResults = {}
    similarityPValues = np.zeros(similarityDataValues.shape[0], dtype=int)
    nullSimilaritySum = np.zeros(similarityDataValues.shape[0], dtype=np.float64)
    nullSimilaritySqSum = np.zeros(similarityDataValues.shape[0], dtype=np.float64)
    nullSimilarityCount = np.zeros(similarityDataValues.shape[0], dtype=np.int64)
    if(realizations>0 and len(uniqueDegreePairs) > 0):
        estimatedIDFWeights = estimateIDFWeightsShuffled(
            bipartiteIndexedEdges,
            leftCount,
            rightCount,
            idf,
            IDFWeightsRealizations,
            showProgress=showProgress,
            workers=workers,
            seed=seed,
            progressIntervalSeconds=progressIntervalSeconds,
        )

        if showProgress:
            sampleCounts = uniqueDegreePairs[:, 0] + uniqueDegreePairs[:, 1]
            print(
                "C null model setup: "
                f"{len(uniqueDegreePairs)} degree-pair groups, "
                f"{len(similarityDataValues)} original similarities, "
                f"sampleCount min/median/p99/max="
                f"{int(np.min(sampleCounts))}/"
                f"{int(np.median(sampleCounts))}/"
                f"{int(np.quantile(sampleCounts, 0.99))}/"
                f"{int(np.max(sampleCounts))}, "
                f"realizations={realizations}, workers={workers}",
                flush=True,
            )

        effectivePvalueScreenThreshold = pvalueScreenThreshold
        if shouldCalculateZScores:
            effectivePvalueScreenThreshold = 1.0

        if shouldCalculateZScores:
            cResults = fastcosine.nullModelPValues(
                bipartiteIndexedEdges,
                estimatedIDFWeights,
                uniqueDegreePairs,
                groupOrder,
                groupOffsets,
                similarityDataValues,
                realizations=realizations,
                threads=workers,
                seed=seed,
                totalStubCount=len(repeatedUniqueLeftDegreesIndices),
                showProgress=showProgress,
                progressIntervalSeconds=progressIntervalSeconds,
                pvalueScreenThreshold=effectivePvalueScreenThreshold,
            )
        else:
            cResults = fastcosine.nullModelPValuesStreaming(
                bipartiteIndexedEdges,
                estimatedIDFWeights,
                uniqueDegreePairs,
                groupOrder,
                groupOffsets,
                similarityDataValues,
                uniqueLeftDegrees,
                realizations=realizations,
                repetitionCount=repetitionCount,
                threads=workers,
                seed=seed,
                showProgress=showProgress,
                progressIntervalSeconds=progressIntervalSeconds,
                pvalueScreenThreshold=effectivePvalueScreenThreshold,
            )
        similarityPValues = cResults["pvalues"]
        nullSimilaritySum = cResults["null_sum"]
        nullSimilaritySqSum = cResults["null_sq_sum"]
        nullSimilarityCount = cResults["null_count"]
    # print({degreePair: len(similarities) for degreePair, similarities in degreePair2similarity.items()})

    if degreePair2similarityComplete:
        degreePair2similarityComplete = {
            degreePair: np.concatenate(similarityChunks)
            for degreePair, similarityChunks in degreePair2similarityComplete.items()
        }

        if(onlyNullModel):
            returnValues = {}
            returnValues["nullmodelDegreePairsSimilarities"] = degreePair2similarityComplete
            return returnValues
    
    # tracemalloc.stop()
    # # apply arctanh to the similarities
    # if(fisherTransform):
    #     degreePair2similarity = {degreePair: np.arctanh(similarities) for degreePair, similarities in degreePair2similarity.items()}
    #     # originalSimilarityMatrix.data = np.arctanh(originalSimilarityMatrix.data)
    #     # apply np.arctanh(similarity) on similarityData
    #     similarityData = [(fromIndex, toIndex, np.arctanh(similarity)) for fromIndex, toIndex, similarity in similarityData]
    


    # get >0 indices: fromIndex, toIndex, similarity
    # remember that  originalSimilarityMatrix is a symmetric matrix sparse CRS matrix

    # fromIndices, toIndices = originalSimilarityMatrix.nonzero()
    # similarities = originalSimilarityMatrix.data
    # aboveThresholdIndices = similarities>minSimilarity
    # fromIndices = fromIndices[aboveThresholdIndices]
    # toIndices = toIndices[aboveThresholdIndices]
    # similarities = similarities[aboveThresholdIndices]
    # originalSimilarityEdges = zip(fromIndices, toIndices, similarities)
    # originalSimilarityEdges = [(fromIndex, toIndex, similarity) for fromIndex, toIndex, similarity in originalSimilarityEdges if similarity>minSimilarity]


    # FIXME: This should be faster, but requires fixing the code
    # mask = originalSimilarityMatrix.data > minSimilarity
    # dataThresholded = originalSimilarityMatrix.data[mask]
    # fromIndices = originalSimilarityMatrix.indices[mask]

    # toPointers = originalSimilarityMatrix.indptr
    # toIndices = np.zeros(len(dataThresholded), dtype=int)
    # startIndex = 0
    # for row in currentTQDM(range(len(toPointers) - 1)):
    #     endIndex = toPointers[row + 1]
    #     toIndices[startIndex:endIndex] = row
    #     startIndex = endIndex
    # toIndices = toIndices[mask]

    # originalSimilarityEdges = zip(fromIndices, toIndices, dataThresholded)

    

    returnValues = {}
    returnValues["indexedEdges"] = similarityDataIndices
    returnValues["similarities"] = similarityDataValues
    if "workers_used" in cResults:
        returnValues["workers_used"] = cResults["workers_used"]

    # calculate quantiles
    if("quantile" in scoreTypes):
        # will calculate the quantiles, i.e., how many similarities are above each similarity value
        # (for each pair in resultSimilarities)
        pairsCount = leftCount*(leftCount-1)//2
        rank = rankdata(similarityDataValues, method="max")
        returnValues["quantiles"] = (pairsCount-len(rank)+rank)/pairsCount

    if("quantilesimilarity" in scoreTypes):
        # will calculate the quantiles, i.e., how many similarities are above each similarity value
        # (for each pair in resultSimilarities)
        pairsCount = leftCount*(leftCount-1)//2
        rank = rankdata(similarityDataValues, method="max")
        returnValues["quantilesimilarities"] = ((pairsCount-len(rank)+rank)/pairsCount)*similarityDataValues

        # print(f"LeftCount: {pairsCount} len(resultSimilarities): {len(resultSimilarities)}")
    if(returnDegreeValues):
        returnValues["degrees"] = leftDegrees
    returnValues["labels"] = leftIndex2Label

    if(shouldCalculatePvalues and realizations>0):
        returnValues["pvalues"] = similarityPValues

    if(shouldCalculateZScores and realizations>0):
        nullMeans = np.divide(
            nullSimilaritySum,
            nullSimilarityCount,
            out=np.zeros_like(nullSimilaritySum),
            where=nullSimilarityCount > 0
        )
        nullVariances = np.divide(
            nullSimilaritySqSum,
            nullSimilarityCount,
            out=np.zeros_like(nullSimilaritySqSum),
            where=nullSimilarityCount > 0
        ) - nullMeans*nullMeans
        nullVariances = np.maximum(nullVariances, 0.0)
        nullStds = np.sqrt(nullVariances)
        zscores = np.empty_like(similarityDataValues, dtype=np.float64)
        validStdMask = nullStds > 0
        zscores[validStdMask] = (similarityDataValues[validStdMask] - nullMeans[validStdMask]) / nullStds[validStdMask]
        zeroStdMask = ~validStdMask
        if(np.any(zeroStdMask)):
            deltas = similarityDataValues[zeroStdMask] - nullMeans[zeroStdMask]
            zscores[zeroStdMask] = np.where(
                deltas > 0,
                np.inf,
                np.where(deltas < 0, -np.inf, 0.0)
            )
        returnValues["zscores"] = zscores
    
    if(returnDegreeSimilarities):
        returnValues["nullmodelDegreePairsSimilarities"] = degreePair2similarityComplete
    return returnValues
