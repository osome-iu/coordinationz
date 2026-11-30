/*
Fast Cosine Similarity Core
Fast cosine similarity calculation for bipartite graphs in Python using C.

This module is part of the CoordinationZ project.

MIT License

Copyright (c) 2024 Filipi Nascimento Silva

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/




#include <Python.h>
#include "cxnetwork/CVCommons.h"
#include "cxnetwork/CVNetwork.h"
#include <stdint.h>
#include <time.h>
#include <string.h>
#include <math.h>

// #define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL fastcosine_core_ARRAY_API
#include <numpy/arrayobject.h>
#ifdef CV_USE_OPENMP
#include <omp.h>
#endif

// Function to free the allocated memory when the capsule is garbage collected
void capsule_cleanup(PyObject *capsule) {
    void *memory = PyCapsule_GetPointer(capsule, NULL);
    free(memory);
}

CV_INLINE CVBool process_similarity_result(
	size_t i, size_t j, double similarity, double threshold,
	int returnDictionary, PyObject *similaritiesDict,
	npy_int64 **aboveThresholdEdges, double **similarities,
	size_t *similaritiesCount, size_t *similaritiesCapacity)
{
	if (similarity <= threshold) {
		return CVFalse;
	}

	if (returnDictionary) {
		PyObject *leftIndexObj = PyLong_FromSize_t(i);
		PyObject *rightIndexObj = PyLong_FromSize_t(j);
		if (leftIndexObj == NULL || rightIndexObj == NULL) {
			Py_XDECREF(leftIndexObj);
			Py_XDECREF(rightIndexObj);
			return CVTrue;
		}

		PyObject *key = PyTuple_Pack(2, leftIndexObj, rightIndexObj);
		Py_XDECREF(leftIndexObj);
		Py_XDECREF(rightIndexObj);
		if (key == NULL) {
			return CVTrue;
		}

		PyObject *value = PyFloat_FromDouble(similarity);
		if (value == NULL) {
			Py_XDECREF(key);
			return CVTrue;
		}

		if (PyDict_SetItem(similaritiesDict, key, value) < 0) {
			Py_XDECREF(key);
			Py_XDECREF(value);
			return CVTrue;
		}

		Py_XDECREF(key);
		Py_XDECREF(value);
		return CVFalse;
	}

	if (CVUnlikely(*similaritiesCount == *similaritiesCapacity)) {
		size_t newCapacity = (*similaritiesCapacity) * 2;
		npy_int64 *newAboveThresholdEdges = (npy_int64 *)realloc(
			*aboveThresholdEdges, newCapacity * 2 * sizeof(npy_int64));
		double *newSimilarities = (double *)realloc(
			*similarities, newCapacity * sizeof(double));
		if (newAboveThresholdEdges == NULL || newSimilarities == NULL) {
			if (newAboveThresholdEdges != NULL) {
				*aboveThresholdEdges = newAboveThresholdEdges;
			}
			if (newSimilarities != NULL) {
				*similarities = newSimilarities;
			}
			PyErr_NoMemory();
			return CVTrue;
		}
		*similaritiesCapacity = newCapacity;
		*aboveThresholdEdges = newAboveThresholdEdges;
		*similarities = newSimilarities;
	}

	(*aboveThresholdEdges)[2 * (*similaritiesCount)] = i;
	(*aboveThresholdEdges)[2 * (*similaritiesCount) + 1] = j;
	(*similarities)[*similaritiesCount] = similarity;
	(*similaritiesCount)++;
	return CVFalse;
}

CV_INLINE double compute_dot_product(
	size_t leftNode1Start, size_t leftNode1End,
	size_t leftNode2Start, size_t leftNode2End,
	npy_int64 *uniqueEdges, npy_double *uniqueEdgesWeight)
{
	double dotProduct = 0.0;
	size_t leftNode1Index = leftNode1Start;
	size_t leftNode2Index = leftNode2Start;
	while (leftNode1Index < leftNode1End && leftNode2Index < leftNode2End) {
		npy_int64 rightNode1 = uniqueEdges[2 * leftNode1Index + 1];
		npy_int64 rightNode2 = uniqueEdges[2 * leftNode2Index + 1];
		if (rightNode1 == rightNode2) {
			dotProduct += uniqueEdgesWeight[leftNode1Index] * uniqueEdgesWeight[leftNode2Index];
			leftNode1Index++;
			leftNode2Index++;
		} else if (rightNode1 < rightNode2) {
			leftNode1Index++;
		} else {
			leftNode2Index++;
		}
	}
	return dotProduct;
}

typedef struct {
	npy_int64 right;
	double weight;
} WeightedRight;

typedef struct {
	npy_int64 key;
	npy_int64 value;
	uint32_t stamp;
} SampleMapEntry;

typedef struct {
	npy_int64 right;
	double weightA;
	double weightB;
	uint32_t stamp;
} CosineMapEntry;

typedef struct {
	npy_int64 groupIndex;
	npy_int64 sampleCount;
} GroupScheduleEntry;

typedef struct {
	npy_int64 originalIndex;
	double similarity;
} SimilaritySortEntry;

typedef struct {
	npy_int64 degreeA;
	npy_int64 degreeB;
	npy_int64 groupId;
	unsigned char used;
} DegreePairEntry;

typedef struct {
	npy_int64 left;
	npy_int64 right;
	uint32_t stamp;
} IdfPairEntry;

static uint64_t splitmix64_next(uint64_t *state)
{
	uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
	z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
	z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
	return z ^ (z >> 31);
}

static int compare_weighted_right(const void *a, const void *b)
{
	const WeightedRight *wa = (const WeightedRight *)a;
	const WeightedRight *wb = (const WeightedRight *)b;
	if (wa->right < wb->right) {
		return -1;
	}
	if (wa->right > wb->right) {
		return 1;
	}
	return 0;
}

static int compare_double(const void *a, const void *b)
{
	double da = *(const double *)a;
	double db = *(const double *)b;
	return (da > db) - (da < db);
}

static int compare_group_schedule(const void *a, const void *b)
{
	const GroupScheduleEntry *left = (const GroupScheduleEntry *)a;
	const GroupScheduleEntry *right = (const GroupScheduleEntry *)b;
	if (left->sampleCount < right->sampleCount) {
		return -1;
	}
	if (left->sampleCount > right->sampleCount) {
		return 1;
	}
	if (left->groupIndex < right->groupIndex) {
		return -1;
	}
	if (left->groupIndex > right->groupIndex) {
		return 1;
	}
	return 0;
}

static int compare_similarity_sort_entry(const void *a, const void *b)
{
	const SimilaritySortEntry *left = (const SimilaritySortEntry *)a;
	const SimilaritySortEntry *right = (const SimilaritySortEntry *)b;
	if (left->similarity < right->similarity) {
		return -1;
	}
	if (left->similarity > right->similarity) {
		return 1;
	}
	if (left->originalIndex < right->originalIndex) {
		return -1;
	}
	if (left->originalIndex > right->originalIndex) {
		return 1;
	}
	return 0;
}

static npy_int64 binary_search_int64(const npy_int64 *values, npy_int64 count, npy_int64 target)
{
	npy_int64 lo = 0;
	npy_int64 hi = count;
	while (lo < hi) {
		npy_int64 mid = lo + (hi - lo) / 2;
		if (values[mid] < target) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	if (lo < count && values[lo] == target) {
		return lo;
	}
	return -1;
}

static npy_int64 lower_bound_double(const double *values, npy_int64 count, double target)
{
	npy_int64 lo = 0;
	npy_int64 hi = count;
	while (lo < hi) {
		npy_int64 mid = lo + (hi - lo) / 2;
		if (values[mid] < target) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	return lo;
}

static npy_int64 upper_bound_double(const double *values, npy_int64 count, double target)
{
	npy_int64 lo = 0;
	npy_int64 hi = count;
	while (lo < hi) {
		npy_int64 mid = lo + (hi - lo) / 2;
		if (values[mid] <= target) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	return lo;
}

static size_t next_power_of_two(size_t value)
{
	size_t result = 1;
	while (result < value) {
		result <<= 1;
	}
	return result;
}

static size_t degree_pair_hash(npy_int64 degreeA, npy_int64 degreeB)
{
	uint64_t x = (uint64_t)degreeA + UINT64_C(0x9e3779b97f4a7c15);
	uint64_t y = (uint64_t)degreeB + UINT64_C(0xbf58476d1ce4e5b9);
	x ^= y + UINT64_C(0x9e3779b97f4a7c15) + (x << 6) + (x >> 2);
	x ^= x >> 30;
	x *= UINT64_C(0xbf58476d1ce4e5b9);
	x ^= x >> 27;
	x *= UINT64_C(0x94d049bb133111eb);
	x ^= x >> 31;
	return (size_t)x;
}

static int degree_pair_table_rehash(
	DegreePairEntry **tablePtr, size_t *capacityPtr, size_t newCapacity)
{
	DegreePairEntry *oldTable = *tablePtr;
	size_t oldCapacity = *capacityPtr;
	DegreePairEntry *newTable = (DegreePairEntry *)calloc(newCapacity, sizeof(DegreePairEntry));
	if (newTable == NULL) {
		return -1;
	}
	size_t mask = newCapacity - 1;
	for (size_t i = 0; i < oldCapacity; i++) {
		if (!oldTable[i].used) {
			continue;
		}
		size_t slot = degree_pair_hash(oldTable[i].degreeA, oldTable[i].degreeB) & mask;
		while (newTable[slot].used) {
			slot = (slot + 1) & mask;
		}
		newTable[slot] = oldTable[i];
	}
	free(oldTable);
	*tablePtr = newTable;
	*capacityPtr = newCapacity;
	return 0;
}

static int ensure_degree_group_capacity(
	npy_int64 **degreePairsPtr, npy_int64 **groupCountsPtr,
	npy_int64 required, npy_int64 *capacityPtr)
{
	if (required <= *capacityPtr) {
		return 0;
	}
	npy_int64 newCapacity = *capacityPtr > 0 ? *capacityPtr : 1024;
	while (newCapacity < required) {
		newCapacity *= 2;
	}
	npy_int64 *newDegreePairs = (npy_int64 *)realloc(
		*degreePairsPtr, (size_t)newCapacity * 2 * sizeof(npy_int64));
	if (newDegreePairs == NULL) {
		return -1;
	}
	*degreePairsPtr = newDegreePairs;
	npy_int64 *newGroupCounts = (npy_int64 *)realloc(
		*groupCountsPtr, (size_t)newCapacity * sizeof(npy_int64));
	if (newGroupCounts == NULL) {
		return -1;
	}
	*groupCountsPtr = newGroupCounts;
	*capacityPtr = newCapacity;
	return 0;
}

static npy_int64 degree_pair_table_find(
	DegreePairEntry *table, size_t capacity, npy_int64 degreeA, npy_int64 degreeB)
{
	size_t mask = capacity - 1;
	size_t slot = degree_pair_hash(degreeA, degreeB) & mask;
	while (table[slot].used) {
		if (table[slot].degreeA == degreeA && table[slot].degreeB == degreeB) {
			return table[slot].groupId;
		}
		slot = (slot + 1) & mask;
	}
	return -1;
}

static npy_int64 degree_pair_table_get_or_insert(
	DegreePairEntry **tablePtr, size_t *capacityPtr, size_t *usedPtr,
	npy_int64 degreeA, npy_int64 degreeB,
	npy_int64 **degreePairsPtr, npy_int64 **groupCountsPtr,
	npy_int64 *groupCapacityPtr, npy_int64 *groupCountPtr)
{
	if (((*usedPtr + 1) * 3) >= ((*capacityPtr) * 2)) {
		if (degree_pair_table_rehash(tablePtr, capacityPtr, (*capacityPtr) * 2) != 0) {
			return -1;
		}
	}

	DegreePairEntry *table = *tablePtr;
	size_t mask = *capacityPtr - 1;
	size_t slot = degree_pair_hash(degreeA, degreeB) & mask;
	while (table[slot].used) {
		if (table[slot].degreeA == degreeA && table[slot].degreeB == degreeB) {
			return table[slot].groupId;
		}
		slot = (slot + 1) & mask;
	}

	if (ensure_degree_group_capacity(
			degreePairsPtr, groupCountsPtr, *groupCountPtr + 1, groupCapacityPtr) != 0) {
		return -1;
	}
	npy_int64 groupId = *groupCountPtr;
	(*degreePairsPtr)[2 * groupId] = degreeA;
	(*degreePairsPtr)[2 * groupId + 1] = degreeB;
	(*groupCountsPtr)[groupId] = 0;
	(*groupCountPtr)++;

	table[slot].used = 1;
	table[slot].degreeA = degreeA;
	table[slot].degreeB = degreeB;
	table[slot].groupId = groupId;
	(*usedPtr)++;
	return groupId;
}

static int idf_pair_set_insert_if_new(
	IdfPairEntry *table, size_t capacity, uint32_t stamp,
	npy_int64 left, npy_int64 right)
{
	size_t mask = capacity - 1;
	size_t slot = degree_pair_hash(left, right) & mask;
	while (table[slot].stamp == stamp) {
		if (table[slot].left == left && table[slot].right == right) {
			return 0;
		}
		slot = (slot + 1) & mask;
	}
	table[slot].stamp = stamp;
	table[slot].left = left;
	table[slot].right = right;
	return 1;
}

#ifdef CV_USE_OPENMP
static inline uint32_t parallel_load_u32(const uint32_t *value) {
#ifdef _MSC_VER
	return (uint32_t)InterlockedCompareExchange((volatile LONG *)value, 0, 0);
#else
	return __atomic_load_n(value, __ATOMIC_ACQUIRE);
#endif
}

static inline void parallel_store_u32(uint32_t *value, uint32_t next) {
#ifdef _MSC_VER
	InterlockedExchange((volatile LONG *)value, (LONG)next);
#else
	__atomic_store_n(value, next, __ATOMIC_RELEASE);
#endif
}

static inline npy_int64 parallel_load_count(const npy_int64 *value) {
#ifdef _MSC_VER
	return (npy_int64)InterlockedCompareExchange64((volatile LONGLONG *)value, 0, 0);
#else
	return __atomic_load_n(value, __ATOMIC_RELAXED);
#endif
}
#else
static inline uint32_t parallel_load_u32(const uint32_t *value) { return *value; }
static inline void parallel_store_u32(uint32_t *value, uint32_t next) { *value = next; }
static inline npy_int64 parallel_load_count(const npy_int64 *value) { return *value; }
#endif

#ifdef CV_USE_OPENMP
static int idf_pair_set_insert_if_new_atomic(
	IdfPairEntry *table, size_t capacity, uint32_t stamp,
	npy_int64 left, npy_int64 right)
{
	const uint32_t claimStamp = stamp | UINT32_C(0x80000000);
	size_t mask = capacity - 1;
	size_t slot = degree_pair_hash(left, right) & mask;
	for (;;) {
		uint32_t observed = parallel_load_u32(&table[slot].stamp);
		if (observed == stamp) {
			if (table[slot].left == left && table[slot].right == right) {
				return 0;
			}
			slot = (slot + 1) & mask;
			continue;
		}
		if (observed == claimStamp) {
			continue;
		}
		if (CVAtomicCompareAndSwap32Barrier((int32_t)observed, (int32_t)claimStamp,
				(volatile int32_t *)&table[slot].stamp)) {
			table[slot].left = left;
			table[slot].right = right;
			parallel_store_u32(&table[slot].stamp, stamp);
			return 1;
		}
	}
}
#else
#define idf_pair_set_insert_if_new_atomic idf_pair_set_insert_if_new
#endif

static npy_int64 sample_map_get(
	SampleMapEntry *map, size_t capacity, npy_int64 key, npy_int64 fallback,
	uint32_t stamp)
{
	size_t mask = capacity - 1;
	size_t slot = ((uint64_t)key * UINT64_C(11400714819323198485)) & mask;
	while (map[slot].stamp == stamp) {
		if (map[slot].key == key) {
			return map[slot].value;
		}
		slot = (slot + 1) & mask;
	}
	return fallback;
}

static int sample_map_set(
	SampleMapEntry *map, size_t capacity, npy_int64 key, npy_int64 value,
	uint32_t stamp)
{
	size_t mask = capacity - 1;
	size_t slot = ((uint64_t)key * UINT64_C(11400714819323198485)) & mask;
	while (map[slot].stamp == stamp) {
		if (map[slot].key == key) {
			map[slot].value = value;
			return 0;
		}
		slot = (slot + 1) & mask;
	}
	map[slot].stamp = stamp;
	map[slot].key = key;
	map[slot].value = value;
	return 0;
}

static uint64_t bounded_random_u64(uint64_t *state, uint64_t bound)
{
	if (bound == 0) {
		return 0;
	}
	return splitmix64_next(state) % bound;
}

static int sample_indices(
	npy_int64 *out, npy_int64 sampleCount, npy_int64 populationCount,
	int withReplacement, uint64_t *rngState, SampleMapEntry *sampleMap,
	size_t sampleMapCapacity, uint32_t stamp)
{
	if (withReplacement) {
		for (npy_int64 i = 0; i < sampleCount; i++) {
			out[i] = (npy_int64)bounded_random_u64(rngState, (uint64_t)populationCount);
		}
		return 0;
	}

	if (sampleCount > populationCount) {
		return -1;
	}

	for (npy_int64 i = 0; i < sampleCount; i++) {
		npy_int64 j = i + (npy_int64)bounded_random_u64(rngState, (uint64_t)(populationCount - i));
		npy_int64 selected = sample_map_get(sampleMap, sampleMapCapacity, j, j, stamp);
		npy_int64 replacement = sample_map_get(sampleMap, sampleMapCapacity, i, i, stamp);
		out[i] = selected;
		if (sample_map_set(sampleMap, sampleMapCapacity, j, replacement, stamp) != 0) {
			return -1;
		}
	}
	return 0;
}

static npy_int64 aggregate_weighted_rights(WeightedRight *items, npy_int64 count)
{
	if (count <= 0) {
		return 0;
	}
	qsort(items, (size_t)count, sizeof(WeightedRight), compare_weighted_right);
	npy_int64 outCount = 0;
	for (npy_int64 i = 0; i < count; i++) {
		if (outCount > 0 && items[outCount - 1].right == items[i].right) {
			items[outCount - 1].weight += items[i].weight;
		} else {
			items[outCount++] = items[i];
		}
	}
	return outCount;
}

static double weighted_range_cosine(
	WeightedRight *items, npy_int64 startA, npy_int64 countA,
	npy_int64 startB, npy_int64 countB, double normA, double normB)
{
	if (normA <= 0.0 || normB <= 0.0) {
		return 0.0;
	}
	double dot = 0.0;
	npy_int64 ia = 0;
	npy_int64 ib = 0;
	while (ia < countA && ib < countB) {
		WeightedRight *left = &items[startA + ia];
		WeightedRight *right = &items[startB + ib];
		if (left->right == right->right) {
			dot += left->weight * right->weight;
			ia++;
			ib++;
		} else if (left->right < right->right) {
			ia++;
		} else {
			ib++;
		}
	}
	return dot / (sqrt(normA) * sqrt(normB));
}

static int cosine_map_add(
	CosineMapEntry *map, size_t capacity, npy_int64 right, double weightA,
	double weightB, uint32_t stamp, npy_int64 *touchedSlots,
	npy_int64 *touchedCount)
{
	size_t mask = capacity - 1;
	size_t slot = ((uint64_t)right * UINT64_C(11400714819323198485)) & mask;
	for (size_t probe = 0; probe < capacity; probe++) {
		if (map[slot].stamp == stamp) {
			if (map[slot].right == right) {
				map[slot].weightA += weightA;
				map[slot].weightB += weightB;
				return 0;
			}
		} else {
			map[slot].stamp = stamp;
			map[slot].right = right;
			map[slot].weightA = weightA;
			map[slot].weightB = weightB;
			touchedSlots[*touchedCount] = (npy_int64)slot;
			(*touchedCount)++;
			return 0;
		}
		slot = (slot + 1) & mask;
	}
	return -1;
}

static double sampled_pair_cosine_hashed(
	npy_int64 degreeA, npy_int64 degreeB,
	npy_int64 *sampledIndices, npy_int64 *edgeRights, double *weights,
	CosineMapEntry *cosineMap, npy_int64 *touchedSlots,
	size_t cosineMapCapacity, uint32_t stamp)
{
	npy_int64 touchedCount = 0;
	double normA = 0.0;
	double normB = 0.0;
	double dot = 0.0;

	for (npy_int64 i = 0; i < degreeA; i++) {
		npy_int64 edgeIndex = sampledIndices[i];
		double weight = weights ? weights[edgeIndex] : 1.0;
		if (cosine_map_add(cosineMap, cosineMapCapacity, edgeRights[edgeIndex],
				weight, 0.0, stamp, touchedSlots, &touchedCount) != 0) {
			return -1.0;
		}
	}
	for (npy_int64 i = 0; i < degreeB; i++) {
		npy_int64 edgeIndex = sampledIndices[degreeA + i];
		double weight = weights ? weights[edgeIndex] : 1.0;
		if (cosine_map_add(cosineMap, cosineMapCapacity, edgeRights[edgeIndex],
				0.0, weight, stamp, touchedSlots, &touchedCount) != 0) {
			return -1.0;
		}
	}

	for (npy_int64 i = 0; i < touchedCount; i++) {
		CosineMapEntry *entry = &cosineMap[touchedSlots[i]];
		normA += entry->weightA * entry->weightA;
		normB += entry->weightB * entry->weightB;
		dot += entry->weightA * entry->weightB;
	}
	if (normA > 0.0 && normB > 0.0) {
		return dot / (sqrt(normA) * sqrt(normB));
	}
	return 0.0;
}

static double sampled_range_pair_cosine_hashed(
	npy_int64 degreeA, npy_int64 degreeB,
	npy_int64 offsetA, npy_int64 offsetB,
	npy_int64 *sampledIndices, npy_int64 *edgeRights, double *weights,
	CosineMapEntry *cosineMap, npy_int64 *touchedSlots,
	size_t cosineMapCapacity, uint32_t stamp)
{
	npy_int64 touchedCount = 0;
	double normA = 0.0;
	double normB = 0.0;
	double dot = 0.0;

	for (npy_int64 i = 0; i < degreeA; i++) {
		npy_int64 edgeIndex = sampledIndices[offsetA + i];
		double weight = weights ? weights[edgeIndex] : 1.0;
		if (cosine_map_add(cosineMap, cosineMapCapacity, edgeRights[edgeIndex],
				weight, 0.0, stamp, touchedSlots, &touchedCount) != 0) {
			return -1.0;
		}
	}
	for (npy_int64 i = 0; i < degreeB; i++) {
		npy_int64 edgeIndex = sampledIndices[offsetB + i];
		double weight = weights ? weights[edgeIndex] : 1.0;
		if (cosine_map_add(cosineMap, cosineMapCapacity, edgeRights[edgeIndex],
				0.0, weight, stamp, touchedSlots, &touchedCount) != 0) {
			return -1.0;
		}
	}

	for (npy_int64 i = 0; i < touchedCount; i++) {
		CosineMapEntry *entry = &cosineMap[touchedSlots[i]];
		normA += entry->weightA * entry->weightA;
		normB += entry->weightB * entry->weightB;
		dot += entry->weightA * entry->weightB;
	}
	if (normA > 0.0 && normB > 0.0) {
		return dot / (sqrt(normA) * sqrt(normB));
	}
	return 0.0;
}

static double sampled_pair_cosine_with_buffers(
	npy_int64 degreeA, npy_int64 degreeB,
	npy_int64 *sampledIndices, npy_int64 *edgeRights, double *weights,
	WeightedRight *leftA, WeightedRight *leftB)
{
	double similarity = 0.0;

	for (npy_int64 i = 0; i < degreeA; i++) {
		npy_int64 edgeIndex = sampledIndices[i];
		leftA[i].right = edgeRights[edgeIndex];
		leftA[i].weight = weights ? weights[edgeIndex] : 1.0;
	}
	for (npy_int64 i = 0; i < degreeB; i++) {
		npy_int64 edgeIndex = sampledIndices[degreeA + i];
		leftB[i].right = edgeRights[edgeIndex];
		leftB[i].weight = weights ? weights[edgeIndex] : 1.0;
	}

	npy_int64 uniqueA = aggregate_weighted_rights(leftA, degreeA);
	npy_int64 uniqueB = aggregate_weighted_rights(leftB, degreeB);
	double normA = 0.0;
	double normB = 0.0;
	double dot = 0.0;
	for (npy_int64 i = 0; i < uniqueA; i++) {
		normA += leftA[i].weight * leftA[i].weight;
	}
	for (npy_int64 i = 0; i < uniqueB; i++) {
		normB += leftB[i].weight * leftB[i].weight;
	}
	npy_int64 ia = 0;
	npy_int64 ib = 0;
	while (ia < uniqueA && ib < uniqueB) {
		if (leftA[ia].right == leftB[ib].right) {
			dot += leftA[ia].weight * leftB[ib].weight;
			ia++;
			ib++;
		} else if (leftA[ia].right < leftB[ib].right) {
			ia++;
		} else {
			ib++;
		}
	}
	if (normA > 0.0 && normB > 0.0) {
		similarity = dot / (sqrt(normA) * sqrt(normB));
	}
	return similarity;
}

static double sampled_pair_cosine(
	npy_int64 degreeA, npy_int64 degreeB,
	npy_int64 *sampledIndices, npy_int64 *edgeRights, double *weights)
{
	WeightedRight *leftA = NULL;
	WeightedRight *leftB = NULL;
	double similarity = 0.0;

	if (degreeA > 0) {
		leftA = (WeightedRight *)malloc((size_t)degreeA * sizeof(WeightedRight));
	}
	if (degreeB > 0) {
		leftB = (WeightedRight *)malloc((size_t)degreeB * sizeof(WeightedRight));
	}
	if ((degreeA > 0 && leftA == NULL) || (degreeB > 0 && leftB == NULL)) {
		free(leftA);
		free(leftB);
		return -1.0;
	}

	similarity = sampled_pair_cosine_with_buffers(
		degreeA, degreeB, sampledIndices, edgeRights, weights, leftA, leftB);

	free(leftA);
	free(leftB);
	return similarity;
}

static PyObject *estimate_idf_weights_shuffled(PyObject *self, PyObject *args, PyObject *kwds) {
	static char *kwlist[] = {
		"bipartite_edges", "left_count", "right_count", "idf",
		"realizations", "threads", "seed", "show_progress",
		"progress_interval_seconds", "progress_callback", NULL};

	PyObject *edgesObject = NULL;
	const char *idf = NULL;
	Py_ssize_t leftCountArg = 0;
	Py_ssize_t rightCountArg = 0;
	Py_ssize_t realizationsArg = 0;
	Py_ssize_t threadsArg = 1;
	unsigned long long seedArg = 0;
	int showProgress = 0;
	double progressIntervalSeconds = 30.0;
	PyObject *progressCallback = NULL;
	PyArrayObject *edgesArray = NULL;

	if (!PyArg_ParseTupleAndKeywords(
			args, kwds, "OnnsnnK|idO", kwlist,
			&edgesObject, &leftCountArg, &rightCountArg, &idf,
			&realizationsArg, &threadsArg, &seedArg,
			&showProgress, &progressIntervalSeconds, &progressCallback)) {
		return NULL;
	}
	if (progressCallback == Py_None) {
		progressCallback = NULL;
	}
	if (progressCallback != NULL && !PyCallable_Check(progressCallback)) {
		PyErr_SetString(PyExc_TypeError, "progress_callback must be callable or None.");
		return NULL;
	}
	if (leftCountArg <= 0 || rightCountArg <= 0) {
		PyErr_SetString(PyExc_ValueError, "left_count and right_count must be positive.");
		return NULL;
	}
	if (realizationsArg < 0) {
		PyErr_SetString(PyExc_ValueError, "realizations must be non-negative.");
		return NULL;
	}
	if (threadsArg <= 0) {
		threadsArg = 1;
	}
	if (idf == NULL ||
			(strcmp(idf, "linear") != 0 &&
			strcmp(idf, "smoothlinear") != 0 &&
			strcmp(idf, "log") != 0 &&
			strcmp(idf, "smoothlog") != 0 &&
			strcmp(idf, "none") != 0 &&
			strcmp(idf, "None") != 0)) {
		PyErr_SetString(PyExc_ValueError, "Invalid idf type.");
		return NULL;
	}

	edgesArray = (PyArrayObject *)PyArray_FROM_OTF(edgesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	if (edgesArray == NULL) {
		return NULL;
	}
	if (PyArray_NDIM(edgesArray) != 2 || PyArray_DIM(edgesArray, 1) != 2) {
		PyErr_SetString(PyExc_ValueError, "bipartite_edges must have shape (n, 2).");
		goto idf_fail;
	}

	npy_int64 edgeCount = (npy_int64)PyArray_DIM(edgesArray, 0);
	npy_int64 leftCount = (npy_int64)leftCountArg;
	npy_int64 rightCount = (npy_int64)rightCountArg;
	npy_int64 *edges = (npy_int64 *)PyArray_DATA(edgesArray);
	npy_intp outDims[1] = {edgeCount};
	PyArrayObject *avgWeightsArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_FLOAT64, 0);
	if (avgWeightsArray == NULL) {
		goto idf_fail;
	}
	double *avgWeights = (double *)PyArray_DATA(avgWeightsArray);

	if (realizationsArg == 0 || idf == NULL || strcmp(idf, "none") == 0 || strcmp(idf, "None") == 0) {
		Py_XDECREF(edgesArray);
		return (PyObject *)avgWeightsArray;
	}

	npy_int64 *shuffledRights = (npy_int64 *)malloc((size_t)edgeCount * sizeof(npy_int64));
	npy_int64 *rightCounts = (npy_int64 *)malloc((size_t)rightCount * sizeof(npy_int64));
	double *rightWeights = (double *)malloc((size_t)rightCount * sizeof(double));
	size_t idfTableCapacity = next_power_of_two((size_t)edgeCount * 2 + 16);
	IdfPairEntry *pairTable = (IdfPairEntry *)calloc(idfTableCapacity, sizeof(IdfPairEntry));
	if (shuffledRights == NULL || rightCounts == NULL || rightWeights == NULL || pairTable == NULL) {
		free(shuffledRights);
		free(rightCounts);
		free(rightWeights);
		free(pairTable);
		Py_XDECREF(avgWeightsArray);
		PyErr_NoMemory();
		goto idf_fail;
	}

	for (npy_int64 i = 0; i < edgeCount; i++) {
		npy_int64 left = edges[2 * i];
		npy_int64 right = edges[2 * i + 1];
		if (left < 0 || left >= leftCount || right < 0 || right >= rightCount) {
			free(shuffledRights);
			free(rightCounts);
			free(rightWeights);
			free(pairTable);
			Py_XDECREF(avgWeightsArray);
			PyErr_SetString(PyExc_ValueError, "bipartite_edges contain an out-of-range node index.");
			goto idf_fail;
		}
	}

	if (progressCallback != NULL) {
		PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn", (Py_ssize_t)0, realizationsArg);
		if (callbackResult == NULL) {
			free(shuffledRights);
			free(rightCounts);
			free(rightWeights);
			free(pairTable);
			Py_XDECREF(avgWeightsArray);
			goto idf_fail;
		}
		Py_DECREF(callbackResult);
	}

	int errorCode = 0;
	npy_int64 completed = 0;
	time_t lastProgressTime = time(NULL);
	uint64_t rngState = (uint64_t)seedArg ^ UINT64_C(0xd1b54a32d192ed03);

	Py_BEGIN_ALLOW_THREADS
#ifdef CV_USE_OPENMP
	omp_set_num_threads((int)threadsArg);
#endif
	for (npy_int64 realizationIndex = 0; realizationIndex < (npy_int64)realizationsArg; realizationIndex++) {
		uint32_t stamp = (uint32_t)(realizationIndex + 1);
		memset(rightCounts, 0, (size_t)rightCount * sizeof(npy_int64));
		for (npy_int64 i = 0; i < edgeCount; i++) {
			shuffledRights[i] = edges[2 * i + 1];
		}
		for (npy_int64 i = edgeCount - 1; i > 0; i--) {
			npy_int64 j = (npy_int64)bounded_random_u64(&rngState, (uint64_t)(i + 1));
			npy_int64 tmp = shuffledRights[i];
			shuffledRights[i] = shuffledRights[j];
			shuffledRights[j] = tmp;
		}

		npy_int64 edgeIndex;
#ifdef CV_USE_OPENMP
#pragma omp parallel for schedule(static)
#endif
		for (edgeIndex = 0; edgeIndex < edgeCount; edgeIndex++) {
			int inserted = idf_pair_set_insert_if_new_atomic(
				pairTable, idfTableCapacity, stamp, edges[2 * edgeIndex], shuffledRights[edgeIndex]);
			if (inserted) {
#ifdef CV_USE_OPENMP
#pragma omp atomic
#endif
				rightCounts[shuffledRights[edgeIndex]]++;
			}
		}
		if (errorCode) {
			break;
		}

		npy_int64 right;
#ifdef CV_USE_OPENMP
#pragma omp parallel for schedule(static)
#endif
		for (right = 0; right < rightCount; right++) {
			double count = (double)rightCounts[right];
			if (strcmp(idf, "linear") == 0) {
				rightWeights[right] = (double)leftCount / count;
			} else if (strcmp(idf, "smoothlinear") == 0) {
				rightWeights[right] = ((double)leftCount + 1.0) / (count + 1.0);
			} else if (strcmp(idf, "log") == 0) {
				rightWeights[right] = log((double)leftCount / count);
			} else {
				rightWeights[right] = log(((double)leftCount / count) + 1.0);
			}
		}

#ifdef CV_USE_OPENMP
#pragma omp parallel for schedule(static)
#endif
		for (edgeIndex = 0; edgeIndex < edgeCount; edgeIndex++) {
			avgWeights[edgeIndex] += rightWeights[edges[2 * edgeIndex + 1]];
		}

		completed = realizationIndex + 1;
			if (showProgress) {
				time_t now = time(NULL);
				if (difftime(now, lastProgressTime) >= progressIntervalSeconds || completed == (npy_int64)realizationsArg) {
					lastProgressTime = now;
					if (progressCallback != NULL) {
					PyGILState_STATE gilState = PyGILState_Ensure();
					PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn",
						(Py_ssize_t)completed, realizationsArg);
					if (callbackResult == NULL) {
						PyErr_Print();
						errorCode = 2;
					} else {
						Py_DECREF(callbackResult);
					}
						PyGILState_Release(gilState);
					}
				}
			}
		if (errorCode) {
			break;
		}
	}

	if (!errorCode) {
		npy_int64 i;
#ifdef CV_USE_OPENMP
#pragma omp parallel for schedule(static)
#endif
		for (i = 0; i < edgeCount; i++) {
			avgWeights[i] /= (double)realizationsArg;
		}
	}
	Py_END_ALLOW_THREADS

	free(shuffledRights);
	free(rightCounts);
	free(rightWeights);
	free(pairTable);

	if (errorCode) {
		Py_XDECREF(avgWeightsArray);
		PyErr_SetString(PyExc_RuntimeError, "C IDF shuffle estimation failed.");
		goto idf_fail;
	}

	Py_XDECREF(edgesArray);
	return (PyObject *)avgWeightsArray;

idf_fail:
	Py_XDECREF(edgesArray);
	return NULL;
}

static PyObject *null_model_groups(PyObject *self, PyObject *args, PyObject *kwds) {
	static char *kwlist[] = {
		"similarity_edges", "left_degrees", "show_progress",
		"progress_interval_seconds", "progress_callback", NULL};

	PyObject *similarityEdgesObject = NULL;
	PyObject *leftDegreesObject = NULL;
	int showProgress = 0;
	double progressIntervalSeconds = 30.0;
	PyObject *progressCallback = NULL;
	PyArrayObject *similarityEdgesArray = NULL;
	PyArrayObject *leftDegreesArray = NULL;

	if (!PyArg_ParseTupleAndKeywords(
			args, kwds, "OO|idO", kwlist,
			&similarityEdgesObject, &leftDegreesObject,
			&showProgress, &progressIntervalSeconds, &progressCallback)) {
		return NULL;
	}
	if (progressCallback == Py_None) {
		progressCallback = NULL;
	}
	if (progressCallback != NULL && !PyCallable_Check(progressCallback)) {
		PyErr_SetString(PyExc_TypeError, "progress_callback must be callable or None.");
		return NULL;
	}

	similarityEdgesArray = (PyArrayObject *)PyArray_FROM_OTF(
		similarityEdgesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	leftDegreesArray = (PyArrayObject *)PyArray_FROM_OTF(
		leftDegreesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	if (similarityEdgesArray == NULL || leftDegreesArray == NULL) {
		goto groups_fail;
	}
	if (PyArray_NDIM(similarityEdgesArray) != 2 || PyArray_DIM(similarityEdgesArray, 1) != 2) {
		PyErr_SetString(PyExc_ValueError, "similarity_edges must have shape (n, 2).");
		goto groups_fail;
	}
	if (PyArray_NDIM(leftDegreesArray) != 1) {
		PyErr_SetString(PyExc_ValueError, "left_degrees must be one-dimensional.");
		goto groups_fail;
	}

	npy_int64 originalCount = (npy_int64)PyArray_DIM(similarityEdgesArray, 0);
	npy_int64 leftCount = (npy_int64)PyArray_DIM(leftDegreesArray, 0);
	npy_int64 *similarityEdges = (npy_int64 *)PyArray_DATA(similarityEdgesArray);
	npy_int64 *leftDegrees = (npy_int64 *)PyArray_DATA(leftDegreesArray);

	npy_int64 *degreePairs = NULL;
	npy_int64 *groupCounts = NULL;
	npy_int64 *groupOffsets = NULL;
	npy_int64 *groupOrder = NULL;
	npy_int64 *cursor = NULL;
	npy_int64 groupCapacity = 1024;
	npy_int64 groupCount = 0;
	DegreePairEntry *table = NULL;
	size_t tableCapacity = 2048;
	size_t tableUsed = 0;
	int errorCode = 0;
	npy_int64 completed = 0;
	time_t lastProgressTime = time(NULL);

	degreePairs = (npy_int64 *)malloc((size_t)groupCapacity * 2 * sizeof(npy_int64));
	groupCounts = (npy_int64 *)malloc((size_t)groupCapacity * sizeof(npy_int64));
	table = (DegreePairEntry *)calloc(tableCapacity, sizeof(DegreePairEntry));
	if (degreePairs == NULL || groupCounts == NULL || table == NULL) {
		free(degreePairs);
		free(groupCounts);
		free(table);
		PyErr_NoMemory();
		goto groups_fail;
	}

	if (progressCallback != NULL) {
		PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn",
			(Py_ssize_t)0, (Py_ssize_t)originalCount * 2);
		if (callbackResult == NULL) {
			free(degreePairs);
			free(groupCounts);
			free(table);
			goto groups_fail;
		}
		Py_DECREF(callbackResult);
	}

	Py_BEGIN_ALLOW_THREADS
	for (npy_int64 i = 0; i < originalCount; i++) {
		npy_int64 leftA = similarityEdges[2 * i];
		npy_int64 leftB = similarityEdges[2 * i + 1];
		if (leftA < 0 || leftA >= leftCount || leftB < 0 || leftB >= leftCount) {
			errorCode = 2;
			break;
		}
		npy_int64 degreeA = leftDegrees[leftA];
		npy_int64 degreeB = leftDegrees[leftB];
		if (degreeA > degreeB) {
			npy_int64 tmp = degreeA;
			degreeA = degreeB;
			degreeB = tmp;
		}
		npy_int64 groupId = degree_pair_table_get_or_insert(
			&table, &tableCapacity, &tableUsed, degreeA, degreeB,
			&degreePairs, &groupCounts, &groupCapacity, &groupCount);
		if (groupId < 0) {
			errorCode = 1;
			break;
		}
		groupCounts[groupId]++;
		completed = i + 1;
		if (showProgress) {
			time_t now = time(NULL);
			if (difftime(now, lastProgressTime) >= progressIntervalSeconds) {
				lastProgressTime = now;
				if (progressCallback != NULL) {
					PyGILState_STATE gilState = PyGILState_Ensure();
					PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn",
						(Py_ssize_t)completed, (Py_ssize_t)originalCount * 2);
					if (callbackResult == NULL) {
						PyErr_Print();
						errorCode = 3;
					} else {
						Py_DECREF(callbackResult);
					}
					PyGILState_Release(gilState);
				}
			}
		}
		if (errorCode) {
			break;
		}
	}

	if (!errorCode) {
		groupOffsets = (npy_int64 *)malloc((size_t)(groupCount + 1) * sizeof(npy_int64));
		cursor = (npy_int64 *)malloc((size_t)groupCount * sizeof(npy_int64));
		groupOrder = (npy_int64 *)malloc((size_t)originalCount * sizeof(npy_int64));
		if (groupOffsets == NULL || cursor == NULL || groupOrder == NULL) {
			errorCode = 1;
		}
	}

	if (!errorCode) {
		groupOffsets[0] = 0;
		for (npy_int64 groupIndex = 0; groupIndex < groupCount; groupIndex++) {
			groupOffsets[groupIndex + 1] = groupOffsets[groupIndex] + groupCounts[groupIndex];
			cursor[groupIndex] = groupOffsets[groupIndex];
		}

		for (npy_int64 i = 0; i < originalCount; i++) {
			npy_int64 degreeA = leftDegrees[similarityEdges[2 * i]];
			npy_int64 degreeB = leftDegrees[similarityEdges[2 * i + 1]];
			if (degreeA > degreeB) {
				npy_int64 tmp = degreeA;
				degreeA = degreeB;
				degreeB = tmp;
			}
			npy_int64 groupId = degree_pair_table_find(table, tableCapacity, degreeA, degreeB);
			if (groupId < 0) {
				errorCode = 4;
				break;
			}
			groupOrder[cursor[groupId]++] = i;
			completed = originalCount + i + 1;
			if (showProgress) {
				time_t now = time(NULL);
				if (difftime(now, lastProgressTime) >= progressIntervalSeconds) {
					lastProgressTime = now;
					if (progressCallback != NULL) {
						PyGILState_STATE gilState = PyGILState_Ensure();
						PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn",
							(Py_ssize_t)completed, (Py_ssize_t)originalCount * 2);
						if (callbackResult == NULL) {
							PyErr_Print();
							errorCode = 3;
						} else {
							Py_DECREF(callbackResult);
						}
						PyGILState_Release(gilState);
					}
				}
			}
			if (errorCode) {
				break;
			}
		}
	}
	Py_END_ALLOW_THREADS

	free(cursor);
	free(groupCounts);
	free(table);

	if (errorCode) {
		free(degreePairs);
		free(groupOffsets);
		free(groupOrder);
		if (errorCode == 2) {
			PyErr_SetString(PyExc_ValueError, "similarity_edges contain a left node outside left_degrees.");
		} else if (errorCode == 3) {
			PyErr_SetString(PyExc_RuntimeError, "progress callback failed while building null-model groups.");
		} else {
			PyErr_SetString(PyExc_RuntimeError, "failed to build null-model degree groups.");
		}
		goto groups_fail;
	}

	if (progressCallback != NULL) {
		PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn",
			(Py_ssize_t)originalCount * 2, (Py_ssize_t)originalCount * 2);
		if (callbackResult == NULL) {
			free(degreePairs);
			free(groupOffsets);
			free(groupOrder);
			goto groups_fail;
		}
		Py_DECREF(callbackResult);
	}

	npy_intp degreePairDims[2] = {groupCount, 2};
	npy_intp groupOrderDims[1] = {originalCount};
	npy_intp groupOffsetsDims[1] = {groupCount + 1};
	PyObject *degreePairsArray = PyArray_SimpleNewFromData(2, degreePairDims, NPY_INT64, degreePairs);
	PyObject *groupOrderArray = PyArray_SimpleNewFromData(1, groupOrderDims, NPY_INT64, groupOrder);
	PyObject *groupOffsetsArray = PyArray_SimpleNewFromData(1, groupOffsetsDims, NPY_INT64, groupOffsets);
	PyObject *degreePairsCapsule = PyCapsule_New(degreePairs, NULL, capsule_cleanup);
	PyObject *groupOrderCapsule = PyCapsule_New(groupOrder, NULL, capsule_cleanup);
	PyObject *groupOffsetsCapsule = PyCapsule_New(groupOffsets, NULL, capsule_cleanup);
	if (degreePairsArray == NULL || groupOrderArray == NULL || groupOffsetsArray == NULL ||
			degreePairsCapsule == NULL || groupOrderCapsule == NULL || groupOffsetsCapsule == NULL) {
		Py_XDECREF(degreePairsArray);
		Py_XDECREF(groupOrderArray);
		Py_XDECREF(groupOffsetsArray);
		Py_XDECREF(degreePairsCapsule);
		Py_XDECREF(groupOrderCapsule);
		Py_XDECREF(groupOffsetsCapsule);
		free(degreePairs);
		free(groupOrder);
		free(groupOffsets);
		goto groups_fail;
	}
	PyArray_SetBaseObject((PyArrayObject *)degreePairsArray, degreePairsCapsule);
	PyArray_SetBaseObject((PyArrayObject *)groupOrderArray, groupOrderCapsule);
	PyArray_SetBaseObject((PyArrayObject *)groupOffsetsArray, groupOffsetsCapsule);

	PyObject *result = Py_BuildValue(
		"{s:N,s:N,s:N,s:n}",
		"degree_pairs", degreePairsArray,
		"group_order", groupOrderArray,
		"group_offsets", groupOffsetsArray,
		"groups", groupCount);

	Py_XDECREF(similarityEdgesArray);
	Py_XDECREF(leftDegreesArray);
	return result;

groups_fail:
	Py_XDECREF(similarityEdgesArray);
	Py_XDECREF(leftDegreesArray);
	return NULL;
}

static PyObject *cosine(PyObject *self, PyObject *args, PyObject *kwds) {
	
	static char *kwlist[] = {
		"sortedEdges", "weights", "leftCount","rightCount",
		"threshold","leftEdges","returnDictionary",
		"updateCallback","callbackUpdateInterval", NULL};
	// sortedEdges: list or nparray (they are sorted by left and then right node indices)
	// leftCount: int
	// rightCount: int
	// threshold: float/double
	PyObject* edgesObject = NULL;
	PyArrayObject *edgesArray = NULL;
	
	PyObject* leftEdgesObject = NULL;
	PyArrayObject *leftEdgesArray = NULL;

	PyObject* weightsObject = NULL;
	PyArrayObject *weightsArray = NULL;

	Py_ssize_t leftCount = 0;
	Py_ssize_t rightCount = 0;
	double threshold = 0.0;
	int returnDictionary = 0;
	PyObject *updateCallback = NULL;
	Py_ssize_t updateInterval = 0;

	if (!PyArg_ParseTupleAndKeywords(
			args, kwds, "O|OnndOpOn", kwlist, &edgesObject,&weightsObject, &leftCount, &rightCount, &threshold, &leftEdgesObject,&returnDictionary, &updateCallback, &updateInterval)) {

		return NULL;
	}
	
	if (leftCount <= 0 || rightCount<=0) {
		PyErr_SetString(
			PyExc_TypeError, "The number of ndoes (leftCount or rightCount) must be a positive integer.");
		return NULL;
	}
	
	if(updateCallback == NULL || updateCallback == Py_None){
		updateCallback = NULL;
	}

	// check if updateCallback is a callable object
	if (updateCallback != NULL && !PyCallable_Check(updateCallback)) {
		PyErr_SetString(PyExc_TypeError, "The updateCallback must be a callable object.");
		return NULL;
	}

	// convert edgesObject to numpy array of integers if needed (will be readonly)
	// lists are also supported
	// Check if edgesObject is a numpy array
	if (PyArray_Check(edgesObject)) {
		PyArrayObject *edgesObjectArray = (PyArrayObject *)edgesObject;
		// Check if the numpy array is of type int64 and contiguous
		if (PyArray_TYPE(edgesObjectArray) == NPY_INT64 && PyArray_IS_C_CONTIGUOUS(edgesObjectArray)) {
			edgesArray = edgesObjectArray;
			Py_INCREF(edgesArray);
			// printf("edgesArray is a numpy array of int64 and contiguous...\n");
		} else {
			// Convert edgesObject to numpy array of int64
			edgesArray = (PyArrayObject *)PyArray_FROM_OTF(edgesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
			// printf("Had to convert to array...\n");
		}
	} else {
		// Convert edgesObject to numpy array of int64
		edgesArray = (PyArrayObject *)PyArray_FROM_OTF(edgesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
		// printf("Not NP array, converting...\n");
	}

	size_t edgeCount = (size_t)PyArray_SIZE(edgesArray) / 2;
	npy_int64 *edges = PyArray_DATA(edgesArray);


	npy_float64 *weights = NULL;

	if(weightsObject!=NULL && weightsObject!=Py_None){
		// convert weightsObject to numpy array of doubles if needed (will be readonly)
		if (PyArray_Check(weightsObject)) {
			PyArrayObject *weightsObjectArray = (PyArrayObject *)weightsObject;
			// Check if the numpy array is of type double and contiguous
			if (PyArray_TYPE(weightsObjectArray) == NPY_FLOAT64 && PyArray_IS_C_CONTIGUOUS(weightsObjectArray)) {
				weightsArray = weightsObjectArray;
				Py_INCREF(weightsArray);
				// printf("edgesArray is a numpy array of double and contiguous...\n");
			} else {
				// Convert edgesObject to numpy array of int64
				weightsArray = (PyArrayObject *)PyArray_FROM_OTF(weightsObject, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS);
				// printf("Had to convert to array...\n");
			}
		} else {
			// Convert edgesObject to numpy array of int64
			weightsArray = (PyArrayObject *)PyArray_FROM_OTF(weightsObject, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS);
			// printf("Not NP array, converting...\n");
		}


		

		size_t weightsCount = (size_t)PyArray_SIZE(weightsArray);
		weights = PyArray_DATA(weightsArray);
		
		// // print weights
		// printf("\n----------\n");
		// for (size_t i = 0; i < weightsCount; i++) {
		// 	// edge: weight
		// 	printf("|%ld,%ld : ",edges[2 * i], edges[2 * i + 1]);
		// 	printf("%g", weights[i]);
		// 	printf("\n");
		// }

		if(weightsCount!=edgeCount){
			PyErr_SetString(PyExc_TypeError, "The number of weights must be equal to the number of edges.");
			return NULL;
		}
	}
	
	// same for leftEdges but check if it is not NULL, if it is NULL keep it NULL


	if (leftEdgesObject != NULL && leftEdgesObject != Py_None) {
		if (PyArray_Check(leftEdgesObject)) {
			PyArrayObject *leftEdgesObjectArray = (PyArrayObject *)leftEdgesObject;
			// Check if the numpy array is of type int64 and contiguous
			if (PyArray_TYPE(leftEdgesObjectArray) == NPY_INT64 && PyArray_ISCONTIGUOUS(leftEdgesObjectArray)) {
				leftEdgesArray = leftEdgesObjectArray;
				Py_INCREF(leftEdgesArray);
				// printf("leftEdgesArray is a numpy array of int64 and contiguous...\n");
			} else {
				// Convert leftEdgesObject to numpy array of int64
				leftEdgesArray = (PyArrayObject *)PyArray_FROM_OTF(leftEdgesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
				// printf("Had to convert to array...\n");
			}
		} else {
			// Convert leftEdgesObject to numpy array of int64
			leftEdgesArray = (PyArrayObject *)PyArray_FROM_OTF(leftEdgesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
			// printf("Not NP array, converting...\n");
		}
	}else{
		leftEdgesObject = NULL;
	}


	size_t leftEdgeCount = 0;
	npy_int64 *leftEdges = NULL;
	if (leftEdgesArray != NULL) {
		leftEdgeCount = (size_t)PyArray_SIZE(leftEdgesArray) / 2;
		leftEdges = PyArray_DATA(leftEdgesArray);
	}

	npy_int64 *leftNodeStartEndIndices = (npy_int64 *)calloc((leftCount+1),sizeof(npy_int64));

	// create multiplicity array countaining for each edge, the number of repetitions
	npy_int64 *uniqueEdges = calloc((edgeCount*2),sizeof(npy_int64));
	npy_double *uniqueEdgesWeight = calloc((edgeCount),sizeof(npy_double));
	size_t uniqueEdgeCount = 0;
	npy_int64 previousLeftNode = -1;
	npy_int64 previousRightNode = -1;
	npy_double previousWeight = -1;
	size_t multiplicity = 1;

	for (size_t i = 0; i < edgeCount; i++) {
		npy_int64 leftNode = edges[2 * i];
		npy_int64 rightNode = edges[2 * i + 1];
		npy_double weight = 1.0;
		if(weights){
			weight = weights[i];
		}
		if (leftNode == previousLeftNode && rightNode == previousRightNode) {
			multiplicity++;
		} else {
			if (CVLikely(i != 0)) {
				uniqueEdges[2 * uniqueEdgeCount] = previousLeftNode;
				uniqueEdges[2 * uniqueEdgeCount + 1] = previousRightNode;
				if(weights){
					uniqueEdgesWeight[uniqueEdgeCount] = previousWeight*(double)multiplicity;
					// printf("!weight: %g, %ld\n", previousWeight,multiplicity);
				}else{
					uniqueEdgesWeight[uniqueEdgeCount] = (double)multiplicity;
				}
				uniqueEdgeCount++;
			}
			previousLeftNode = leftNode;
			previousRightNode = rightNode;
			previousWeight = weight;
			multiplicity = 1;
		}
		if(CVUnlikely(i == edgeCount-1)) {
			uniqueEdges[2 * uniqueEdgeCount] = leftNode;
			uniqueEdges[2 * uniqueEdgeCount + 1] = rightNode;
			if(weights){
				uniqueEdgesWeight[uniqueEdgeCount] = weight*(double)multiplicity;
			}else{
				uniqueEdgesWeight[uniqueEdgeCount] = multiplicity;
			}
			uniqueEdgeCount++;
		}
	}

	


	// printf("repetitions:\n");
	// for (size_t i = 0; i < uniqueEdgeCount; i++) {
	// 	npy_int64 leftNode = uniqueEdges[2 * i];
	// 	npy_int64 rightNode = uniqueEdges[2 * i + 1];
	// 	printf("%ld %ld: %g\n", leftNode, rightNode, uniqueEdgesWeight[i]);
	// }
	
	// loop over edges and find the start and end indices of each left node
	// if not found then set to start=end=previous index
	// For instance:
	// 0-5
	// 5-7
	// 7-7
	// 7-9
	// meaning that node 2 has no edges
	previousLeftNode = -1;
	for (size_t i = 0; i < uniqueEdgeCount; i++) {
		npy_int64 leftNode = uniqueEdges[2 * i];
		if (leftNode != previousLeftNode) {
			for (size_t j = previousLeftNode + 1; j <= leftNode; j++) {
				leftNodeStartEndIndices[j] = i;
			}
			previousLeftNode = leftNode;
		}
	}

	// fix the last node
	for (size_t j = previousLeftNode + 1; j <= leftCount; j++) {
		leftNodeStartEndIndices[j] = uniqueEdgeCount;
	}




	// // print edges

	// printf("edges: \n");
	// for (size_t i = 0; i < edgeCount; i++) {
	// 	printf("%ld: %ld %ld\n",i, edges[2 * i], edges[2 * i + 1]);
	// }

	// printf("start-end indices\n");
	// // print all the start-end indices write NO if not found
	// for (size_t i = 0; i < leftCount; i++) {
	// 	if (leftNodeStartEndIndices[i] == -1) {
	// 		printf("%ld: NO\n", i);
	// 	} else {
	// 		printf("%ld: %ld-%ld\n", i, leftNodeStartEndIndices[i], leftNodeStartEndIndices[i + 1]);
	// 	}
	// }

	// printf("node degrees\n");
	// // print all the node degrees
	// for (size_t i = 0; i < leftCount; i++) {
	// 	if (leftNodeStartEndIndices[i] == -1) {
	// 		printf("%ld: 0\n", i);
	// 	} else {
	// 		printf("%ld: %ld\n", i, leftNodeStartEndIndices[i + 1] - leftNodeStartEndIndices[i]);
	// 	}
	// }
	
	// printf("Normalization factors:\n");
	double *normalizationFactor = calloc(leftCount, sizeof(double));
	// calculate the cosine similarity normalization factor for each left node
	// based on unique edges and their multiplicity
	for (size_t i = 0; i < leftCount; i++) {
		size_t leftNodeStart = leftNodeStartEndIndices[i];
		size_t leftNodeEnd = leftNodeStartEndIndices[i + 1];
		double normalizationFactorValue = 0.0;
		for (size_t j = leftNodeStart; j < leftNodeEnd; j++) {
			normalizationFactorValue += uniqueEdgesWeight[j] * uniqueEdgesWeight[j];
		}
		normalizationFactor[i] = 1.0 / sqrt(normalizationFactorValue);
		// printf("%ld: %f\n", i, normalizationFactor[i]);
	}


	size_t similaritiesCapacity = 1000;
	size_t similaritiesCount = 0;
	npy_int64 *aboveThresholdEdges = NULL;
	double *similarities = NULL;
	PyObject *similaritiesDict = NULL;

	if(returnDictionary){
		similaritiesDict = PyDict_New();
	}else{
		aboveThresholdEdges = calloc(similaritiesCapacity*2, sizeof(npy_int64)); 
		similarities = calloc(similaritiesCapacity, sizeof(double));
	}

	// calculate the cosine similarity among all pairs of left nodes
	CVBool errorOccured = CVFalse;

	if(updateInterval==0){
		updateInterval = leftCount*10;
	}
	size_t totalIterations = leftCount*(leftCount-1)/2;
	npy_int64 iterations = -1;
	if(leftEdgesArray == NULL) {
		for(size_t i = 0; i < leftCount; i++) {
			if(CVUnlikely(errorOccured)){
				break;
			}
			for(size_t j = i+1; j < leftCount; j++) {
				iterations++;
				if(iterations % updateInterval == 0) {
					if (updateCallback != NULL) {
						PyObject *result = PyObject_CallFunction(updateCallback, "nn", iterations, totalIterations);
						if (result == NULL) {
							errorOccured = CVTrue;
							break;
						}
						Py_XDECREF(result);
					}
					if (PyErr_CheckSignals() != 0) {
						errorOccured = CVTrue;
						break;
					}
				}
				size_t leftNode1Start = leftNodeStartEndIndices[i];
				size_t leftNode1End = leftNodeStartEndIndices[i+1];
				size_t leftNode2Start = leftNodeStartEndIndices[j];
				size_t leftNode2End = leftNodeStartEndIndices[j+1];
					double dotProduct = compute_dot_product(
						leftNode1Start, leftNode1End,
						leftNode2Start, leftNode2End,
						uniqueEdges, uniqueEdgesWeight);
					double similarity = dotProduct*normalizationFactor[i]*normalizationFactor[j];
					if (process_similarity_result(i, j, similarity, threshold, returnDictionary, similaritiesDict,
						&aboveThresholdEdges, &similarities, &similaritiesCount, &similaritiesCapacity)) {
						errorOccured = CVTrue;
						break;
					}
				}
			}
		} else {
		totalIterations = leftEdgeCount;
		for(size_t leftEdgeIndex = 0; leftEdgeIndex < leftEdgeCount; leftEdgeIndex++) {
			size_t i = leftEdges[2 * leftEdgeIndex];
			size_t j = leftEdges[2 * leftEdgeIndex + 1];
			iterations++;
			if(iterations % updateInterval == 0) {
				if (updateCallback != NULL) {
					PyObject *result = PyObject_CallFunction(updateCallback, "nn", iterations, totalIterations);
					if (result == NULL) {
						errorOccured = CVTrue;
						break;
					}
					Py_XDECREF(result);
				}
				if (PyErr_CheckSignals() != 0) {
					errorOccured = CVTrue;
					break;
				}
			}
			size_t leftNode1Start = leftNodeStartEndIndices[i];
			size_t leftNode1End = leftNodeStartEndIndices[i+1];
			size_t leftNode2Start = leftNodeStartEndIndices[j];
			size_t leftNode2End = leftNodeStartEndIndices[j+1];
				double dotProduct = compute_dot_product(
					leftNode1Start, leftNode1End,
					leftNode2Start, leftNode2End,
					uniqueEdges, uniqueEdgesWeight);
				double similarity = dotProduct*normalizationFactor[i]*normalizationFactor[j];
				if (process_similarity_result(i, j, similarity, threshold, returnDictionary, similaritiesDict,
					&aboveThresholdEdges, &similarities, &similaritiesCount, &similaritiesCapacity)) {
					errorOccured = CVTrue;
					break;
				}
			}
		}


	Py_XDECREF(edgesArray);

	if(leftEdgesArray != NULL) {
		Py_XDECREF(leftEdgesArray);
	}

	if(weightsArray != NULL) {
		Py_XDECREF(weightsArray);
	}

	free(normalizationFactor);
	free(uniqueEdges);
	free(uniqueEdgesWeight);
	free(leftNodeStartEndIndices);

	if(errorOccured) {
		// clean up
		free(aboveThresholdEdges);
		free(similarities);
		Py_XDECREF(similaritiesDict);
		
		return NULL;
	}

	// final update callback
	if (updateCallback != NULL) {
		PyObject *result = PyObject_CallFunction(updateCallback, "nn", totalIterations, totalIterations);
		if (result == NULL) {
			errorOccured = CVTrue;
		}
		Py_XDECREF(result);
	}


	// // print the similarities as node, node: similarity
	// printf("\n");
	// for (size_t i = 0; i < similaritiesCount; i++) {
	// 	printf("%ld, %ld: %f\n", aboveThresholdEdges[2 * i], aboveThresholdEdges[2 * i + 1], similarities[i]);
	// }

	PyObject *result;
	if(returnDictionary){
		result = similaritiesDict;
	}else{
		// return a tuple of 2 numpy arrays based aboveThresholdEdges (dimension 2) and similarities
		npy_intp dims[2] = {similaritiesCount, 2};
		PyObject *aboveThresholdEdgesArray = PyArray_SimpleNewFromData(2, dims, NPY_INT64, aboveThresholdEdges);
		PyObject *similaritiesArray = PyArray_SimpleNewFromData(1, dims, NPY_DOUBLE, similarities);

		PyObject *aboveThresholdEdgesCapsule = PyCapsule_New(aboveThresholdEdges, NULL, capsule_cleanup);
		PyObject *similaritiesCapsule = PyCapsule_New(similarities, NULL, capsule_cleanup);

		if (!aboveThresholdEdgesCapsule || !similaritiesCapsule) {
			// Cleanup if capsule creation fails
			Py_XDECREF(aboveThresholdEdgesCapsule);
			Py_XDECREF(similaritiesCapsule);
			free(aboveThresholdEdges);
			free(similarities);
			return NULL;
		}

		PyArray_SetBaseObject((PyArrayObject *)aboveThresholdEdgesArray, aboveThresholdEdgesCapsule);
		PyArray_SetBaseObject((PyArrayObject *)similaritiesArray, similaritiesCapsule);

		result = PyTuple_Pack(2, aboveThresholdEdgesArray, similaritiesArray);
		
		// free(aboveThresholdEdges);
		// free(similarities);
		Py_XDECREF(aboveThresholdEdgesArray);
		Py_XDECREF(similaritiesArray);
	}
	return result;
	// Py_RETURN_NONE;
}

static PyObject *null_model_pvalues_streaming(PyObject *self, PyObject *args, PyObject *kwds) {
	static char *kwlist[] = {
		"bipartite_edges", "weights", "degree_pairs",
		"group_order", "group_offsets", "original_similarities",
		"unique_degrees", "realizations", "repetition_count", "threads",
		"seed", "show_progress", "progress_interval_seconds",
		"pvalue_screen_threshold", "progress_callback", NULL};

	PyObject *edgesObject = NULL;
	PyObject *weightsObject = NULL;
	PyObject *degreePairsObject = NULL;
	PyObject *groupOrderObject = NULL;
	PyObject *groupOffsetsObject = NULL;
	PyObject *originalSimilaritiesObject = NULL;
	PyObject *uniqueDegreesObject = NULL;
	PyArrayObject *edgesArray = NULL;
	PyArrayObject *weightsArray = NULL;
	PyArrayObject *degreePairsArray = NULL;
	PyArrayObject *groupOrderArray = NULL;
	PyArrayObject *groupOffsetsArray = NULL;
	PyArrayObject *originalSimilaritiesArray = NULL;
	PyArrayObject *uniqueDegreesArray = NULL;
	Py_ssize_t realizationsArg = 0;
	Py_ssize_t repetitionCountArg = 2;
	Py_ssize_t threadsArg = 1;
	unsigned long long seedArg = 0;
	int showProgress = 0;
	double progressIntervalSeconds = 30.0;
	double pvalueScreenThreshold = 1.0;
	PyObject *progressCallback = NULL;

	if (!PyArg_ParseTupleAndKeywords(
			args, kwds, "OOOOOOOnnnKiddO", kwlist,
			&edgesObject, &weightsObject, &degreePairsObject,
			&groupOrderObject, &groupOffsetsObject, &originalSimilaritiesObject,
			&uniqueDegreesObject, &realizationsArg, &repetitionCountArg,
			&threadsArg, &seedArg, &showProgress, &progressIntervalSeconds,
			&pvalueScreenThreshold, &progressCallback)) {
		return NULL;
	}
	if (progressCallback == Py_None) {
		progressCallback = NULL;
	}
	if (progressCallback != NULL && !PyCallable_Check(progressCallback)) {
		PyErr_SetString(PyExc_TypeError, "progress_callback must be callable or None.");
		return NULL;
	}
	if (realizationsArg < 0 || repetitionCountArg < 2) {
		PyErr_SetString(PyExc_ValueError, "realizations must be non-negative and repetition_count must be at least 2.");
		return NULL;
	}
	if (threadsArg <= 0) {
		threadsArg = 1;
	}

	edgesArray = (PyArrayObject *)PyArray_FROM_OTF(edgesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	degreePairsArray = (PyArrayObject *)PyArray_FROM_OTF(degreePairsObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	groupOrderArray = (PyArrayObject *)PyArray_FROM_OTF(groupOrderObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	groupOffsetsArray = (PyArrayObject *)PyArray_FROM_OTF(groupOffsetsObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	originalSimilaritiesArray = (PyArrayObject *)PyArray_FROM_OTF(originalSimilaritiesObject, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS);
	uniqueDegreesArray = (PyArrayObject *)PyArray_FROM_OTF(uniqueDegreesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	if (edgesArray == NULL || degreePairsArray == NULL || groupOrderArray == NULL ||
			groupOffsetsArray == NULL || originalSimilaritiesArray == NULL || uniqueDegreesArray == NULL) {
		goto streaming_fail;
	}
	if (weightsObject != NULL && weightsObject != Py_None) {
		weightsArray = (PyArrayObject *)PyArray_FROM_OTF(weightsObject, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS);
		if (weightsArray == NULL) {
			goto streaming_fail;
		}
	}
	if (PyArray_NDIM(edgesArray) != 2 || PyArray_DIM(edgesArray, 1) != 2 ||
			PyArray_NDIM(degreePairsArray) != 2 || PyArray_DIM(degreePairsArray, 1) != 2 ||
			PyArray_NDIM(groupOrderArray) != 1 || PyArray_NDIM(groupOffsetsArray) != 1 ||
			PyArray_NDIM(originalSimilaritiesArray) != 1 || PyArray_NDIM(uniqueDegreesArray) != 1) {
		PyErr_SetString(PyExc_ValueError, "invalid array dimensions for streaming null model.");
		goto streaming_fail;
	}

	npy_int64 edgeCount = (npy_int64)PyArray_DIM(edgesArray, 0);
	npy_int64 groupCount = (npy_int64)PyArray_DIM(degreePairsArray, 0);
	npy_int64 originalCount = (npy_int64)PyArray_DIM(originalSimilaritiesArray, 0);
	npy_int64 uniqueDegreeCount = (npy_int64)PyArray_DIM(uniqueDegreesArray, 0);
	if ((npy_int64)PyArray_DIM(groupOrderArray, 0) != originalCount ||
			(npy_int64)PyArray_DIM(groupOffsetsArray, 0) != groupCount + 1) {
		PyErr_SetString(PyExc_ValueError, "group arrays are inconsistent.");
		goto streaming_fail;
	}
	if (weightsArray != NULL && (npy_int64)PyArray_DIM(weightsArray, 0) != edgeCount) {
		PyErr_SetString(PyExc_ValueError, "weights length must match bipartite_edges length.");
		goto streaming_fail;
	}

	npy_intp outDims[1] = {originalCount};
	PyArrayObject *pvaluesArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_FLOAT64, 0);
	PyArrayObject *nullSumArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_FLOAT64, 0);
	PyArrayObject *nullSqSumArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_FLOAT64, 0);
	PyArrayObject *nullCountArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_INT64, 0);
	if (pvaluesArray == NULL || nullSumArray == NULL || nullSqSumArray == NULL || nullCountArray == NULL) {
		Py_XDECREF(pvaluesArray);
		Py_XDECREF(nullSumArray);
		Py_XDECREF(nullSqSumArray);
		Py_XDECREF(nullCountArray);
		goto streaming_fail;
	}

	npy_int64 *edges = (npy_int64 *)PyArray_DATA(edgesArray);
	double *weights = weightsArray != NULL ? (double *)PyArray_DATA(weightsArray) : NULL;
	npy_int64 *degreePairs = (npy_int64 *)PyArray_DATA(degreePairsArray);
	npy_int64 *groupOrder = (npy_int64 *)PyArray_DATA(groupOrderArray);
	npy_int64 *groupOffsets = (npy_int64 *)PyArray_DATA(groupOffsetsArray);
	double *originalSimilarities = (double *)PyArray_DATA(originalSimilaritiesArray);
	npy_int64 *uniqueDegrees = (npy_int64 *)PyArray_DATA(uniqueDegreesArray);
	double *pvalues = (double *)PyArray_DATA(pvaluesArray);
	double *nullSums = (double *)PyArray_DATA(nullSumArray);
	double *nullSqSums = (double *)PyArray_DATA(nullSqSumArray);
	npy_int64 *nullCounts = (npy_int64 *)PyArray_DATA(nullCountArray);

	npy_int64 nodeCount = uniqueDegreeCount * (npy_int64)repetitionCountArg;
	npy_int64 totalStubCount = 0;
	npy_int64 maxSampleCount = 0;
	for (npy_int64 i = 0; i < uniqueDegreeCount; i++) {
		totalStubCount += uniqueDegrees[i] * (npy_int64)repetitionCountArg;
	}
	for (npy_int64 i = 0; i < groupCount; i++) {
		npy_int64 sampleCount = degreePairs[2 * i] + degreePairs[2 * i + 1];
		if (sampleCount > maxSampleCount) {
			maxSampleCount = sampleCount;
		}
	}

	npy_int64 *edgeRights = (npy_int64 *)malloc((size_t)edgeCount * sizeof(npy_int64));
	npy_int64 *sampledIndices = (npy_int64 *)malloc((size_t)totalStubCount * sizeof(npy_int64));
	WeightedRight *nodeItems = (WeightedRight *)malloc((size_t)totalStubCount * sizeof(WeightedRight));
	npy_int64 *nodeOffsets = (npy_int64 *)malloc((size_t)nodeCount * sizeof(npy_int64));
	npy_int64 *nodeDegrees = (npy_int64 *)malloc((size_t)nodeCount * sizeof(npy_int64));
	npy_int64 *nodeUniqueCounts = (npy_int64 *)malloc((size_t)nodeCount * sizeof(npy_int64));
	double *nodeNorms = (double *)malloc((size_t)nodeCount * sizeof(double));
	npy_int64 *groupDegreeIndexA = (npy_int64 *)malloc((size_t)groupCount * sizeof(npy_int64));
	npy_int64 *groupDegreeIndexB = (npy_int64 *)malloc((size_t)groupCount * sizeof(npy_int64));
	npy_int64 *sortedOrder = (npy_int64 *)malloc((size_t)originalCount * sizeof(npy_int64));
	double *sortedSimilarities = (double *)malloc((size_t)originalCount * sizeof(double));
	SimilaritySortEntry *sortEntries = (SimilaritySortEntry *)malloc((size_t)originalCount * sizeof(SimilaritySortEntry));
	npy_int64 *aboveDiff = (npy_int64 *)calloc((size_t)originalCount + 1, sizeof(npy_int64));
	double *groupNullSums = (double *)calloc((size_t)groupCount, sizeof(double));
	double *groupNullSqSums = (double *)calloc((size_t)groupCount, sizeof(double));
	npy_int64 *groupNullCounts = (npy_int64 *)calloc((size_t)groupCount, sizeof(npy_int64));
	npy_int64 *aboveGroupMax = (npy_int64 *)calloc((size_t)groupCount, sizeof(npy_int64));
	double *groupMaxThresholds = (double *)malloc((size_t)groupCount * sizeof(double));
	double *groupScreenedPvalues = (double *)calloc((size_t)groupCount, sizeof(double));
	unsigned char *groupActive = (unsigned char *)malloc((size_t)groupCount * sizeof(unsigned char));
	int withReplacement = edgeCount < totalStubCount;
	size_t sampleMapCapacity = withReplacement ? 1 : next_power_of_two((size_t)(totalStubCount * 4 + 16));
	SampleMapEntry *sampleMap = (SampleMapEntry *)calloc(sampleMapCapacity, sizeof(SampleMapEntry));
	if (edgeRights == NULL || sampledIndices == NULL || nodeItems == NULL ||
			nodeOffsets == NULL || nodeDegrees == NULL || nodeUniqueCounts == NULL || nodeNorms == NULL ||
			groupDegreeIndexA == NULL || groupDegreeIndexB == NULL || sortedOrder == NULL ||
			sortedSimilarities == NULL || sortEntries == NULL || aboveDiff == NULL ||
			groupNullSums == NULL || groupNullSqSums == NULL || groupNullCounts == NULL ||
			aboveGroupMax == NULL || groupMaxThresholds == NULL || groupScreenedPvalues == NULL ||
			groupActive == NULL || sampleMap == NULL) {
		PyErr_NoMemory();
		goto streaming_compute_fail;
	}

	for (npy_int64 i = 0; i < edgeCount; i++) {
		edgeRights[i] = edges[2 * i + 1];
	}
	npy_int64 cursor = 0;
	for (npy_int64 degreeIndex = 0; degreeIndex < uniqueDegreeCount; degreeIndex++) {
		for (npy_int64 rep = 0; rep < (npy_int64)repetitionCountArg; rep++) {
			npy_int64 nodeIndex = degreeIndex * (npy_int64)repetitionCountArg + rep;
			nodeOffsets[nodeIndex] = cursor;
			nodeDegrees[nodeIndex] = uniqueDegrees[degreeIndex];
			cursor += uniqueDegrees[degreeIndex];
		}
	}
	for (npy_int64 groupIndex = 0; groupIndex < groupCount; groupIndex++) {
		groupActive[groupIndex] = 1;
		groupDegreeIndexA[groupIndex] = binary_search_int64(uniqueDegrees, uniqueDegreeCount, degreePairs[2 * groupIndex]);
		groupDegreeIndexB[groupIndex] = binary_search_int64(uniqueDegrees, uniqueDegreeCount, degreePairs[2 * groupIndex + 1]);
		if (groupDegreeIndexA[groupIndex] < 0 || groupDegreeIndexB[groupIndex] < 0) {
			PyErr_SetString(PyExc_ValueError, "degree pair references a degree not present in unique_degrees.");
			goto streaming_compute_fail;
		}
		npy_int64 start = groupOffsets[groupIndex];
		npy_int64 end = groupOffsets[groupIndex + 1];
		for (npy_int64 pos = start; pos < end; pos++) {
			npy_int64 originalIndex = groupOrder[pos];
			sortEntries[pos].originalIndex = originalIndex;
			sortEntries[pos].similarity = originalSimilarities[originalIndex];
		}
		qsort(&sortEntries[start], (size_t)(end - start), sizeof(SimilaritySortEntry), compare_similarity_sort_entry);
		for (npy_int64 pos = start; pos < end; pos++) {
			sortedOrder[pos] = sortEntries[pos].originalIndex;
			sortedSimilarities[pos] = sortEntries[pos].similarity;
		}
		groupMaxThresholds[groupIndex] = end > start ? sortedSimilarities[end - 1] - 1e-12 : INFINITY;
	}
	free(sortEntries);
	sortEntries = NULL;

	if (showProgress) {
		fprintf(stderr,
			"C streaming null model setup: groups=%ld original=%ld realizations=%ld nodes=%ld stubs=%ld maxSample=%ld requested_threads=%ld\n",
			(long)groupCount, (long)originalCount, (long)realizationsArg, (long)nodeCount,
			(long)totalStubCount, (long)maxSampleCount, (long)threadsArg);
		fflush(stderr);
	}
	if (progressCallback != NULL) {
		PyObject *callbackResult = PyObject_CallFunction(
			progressCallback, "nn", (Py_ssize_t)0, (Py_ssize_t)realizationsArg);
		if (callbackResult == NULL) {
			goto streaming_compute_fail;
		}
		Py_DECREF(callbackResult);
	}

	int errorOccurred = 0;
	npy_int64 completedRealizations = 0;
	int workersUsed = 0;
	time_t lastProgressTime = time(NULL);
	Py_BEGIN_ALLOW_THREADS
#ifdef CV_USE_OPENMP
	omp_set_num_threads((int)threadsArg);
#endif
	for (npy_int64 realizationIndex = 0; realizationIndex < (npy_int64)realizationsArg; realizationIndex++) {
		uint64_t sampleRng = (uint64_t)seedArg ^
			(UINT64_C(0x9e3779b97f4a7c15) * (uint64_t)(realizationIndex + 1));
		if (sample_indices(sampledIndices, totalStubCount, edgeCount, withReplacement,
				&sampleRng, sampleMap, sampleMapCapacity, (uint32_t)(realizationIndex + 1)) != 0) {
			errorOccurred = 1;
			break;
		}

		npy_int64 nodeIndex;
#ifdef CV_USE_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
		for (nodeIndex = 0; nodeIndex < nodeCount; nodeIndex++) {
			if (realizationIndex == 0 && nodeIndex == 0) {
#ifdef CV_USE_OPENMP
				workersUsed = omp_get_num_threads();
#else
				workersUsed = 1;
#endif
			}
			npy_int64 start = nodeOffsets[nodeIndex];
			npy_int64 degree = nodeDegrees[nodeIndex];
			double norm = 0.0;
			for (npy_int64 i = 0; i < degree; i++) {
				npy_int64 edgeIndex = sampledIndices[start + i];
				double weight = weights ? weights[edgeIndex] : 1.0;
				nodeItems[start + i].right = edgeRights[edgeIndex];
				nodeItems[start + i].weight = weight;
			}
			npy_int64 uniqueCount = aggregate_weighted_rights(&nodeItems[start], degree);
			nodeUniqueCounts[nodeIndex] = uniqueCount;
			for (npy_int64 i = 0; i < uniqueCount; i++) {
				double weight = nodeItems[start + i].weight;
				norm += weight * weight;
			}
			nodeNorms[nodeIndex] = norm;
		}

		npy_int64 groupIndex;
#ifdef CV_USE_OPENMP
#pragma omp parallel for schedule(guided, 256)
#endif
		for (groupIndex = 0; groupIndex < groupCount; groupIndex++) {
			if (errorOccurred || !groupActive[groupIndex]) {
				continue;
			}
			uint64_t pairRng = (uint64_t)seedArg ^
				(UINT64_C(0xbf58476d1ce4e5b9) * (uint64_t)(realizationIndex + 1)) ^
				(UINT64_C(0x94d049bb133111eb) * (uint64_t)(groupIndex + 1));
			npy_int64 degreeIndexA = groupDegreeIndexA[groupIndex];
			npy_int64 degreeIndexB = groupDegreeIndexB[groupIndex];
			npy_int64 repA = 0;
			npy_int64 repB = 0;
			if (degreeIndexA == degreeIndexB) {
				npy_int64 pairCount = ((npy_int64)repetitionCountArg * ((npy_int64)repetitionCountArg - 1)) / 2;
				npy_int64 pairIndex = (npy_int64)bounded_random_u64(&pairRng, (uint64_t)pairCount);
				npy_int64 seen = 0;
				for (npy_int64 a = 0; a < (npy_int64)repetitionCountArg; a++) {
					for (npy_int64 b = a + 1; b < (npy_int64)repetitionCountArg; b++) {
						if (seen == pairIndex) {
							repA = a;
							repB = b;
							a = (npy_int64)repetitionCountArg;
							break;
						}
						seen++;
					}
				}
			} else {
				repA = (npy_int64)bounded_random_u64(&pairRng, (uint64_t)repetitionCountArg);
				repB = (npy_int64)bounded_random_u64(&pairRng, (uint64_t)repetitionCountArg);
			}
			npy_int64 nodeA = degreeIndexA * (npy_int64)repetitionCountArg + repA;
			npy_int64 nodeB = degreeIndexB * (npy_int64)repetitionCountArg + repB;
			double similarity = weighted_range_cosine(
				nodeItems,
				nodeOffsets[nodeA], nodeUniqueCounts[nodeA],
				nodeOffsets[nodeB], nodeUniqueCounts[nodeB],
				nodeNorms[nodeA], nodeNorms[nodeB]);
			groupNullSums[groupIndex] += similarity;
			groupNullSqSums[groupIndex] += similarity * similarity;
			groupNullCounts[groupIndex]++;
			npy_int64 start = groupOffsets[groupIndex];
			npy_int64 end = groupOffsets[groupIndex + 1];
			npy_int64 aboveEnd = upper_bound_double(&sortedSimilarities[start],
				end - start, similarity + 1e-12);
			if (aboveEnd > 0) {
				aboveDiff[start] += 1;
				if (start + aboveEnd < end) {
					aboveDiff[start + aboveEnd] -= 1;
				}
			}
			if (pvalueScreenThreshold < 1.0 && pvalueScreenThreshold > 0.0 &&
					similarity >= groupMaxThresholds[groupIndex]) {
				aboveGroupMax[groupIndex]++;
				if (((double)aboveGroupMax[groupIndex] + 1.0) >=
						pvalueScreenThreshold * ((double)realizationsArg + 1.0)) {
					groupScreenedPvalues[groupIndex] =
						((double)aboveGroupMax[groupIndex] + 1.0) / ((double)realizationsArg + 1.0);
					groupActive[groupIndex] = 0;
				}
			}
		}
		completedRealizations = realizationIndex + 1;
		if (showProgress) {
			time_t now = time(NULL);
			if (difftime(now, lastProgressTime) >= progressIntervalSeconds ||
					completedRealizations == (npy_int64)realizationsArg) {
				lastProgressTime = now;
				if (progressCallback != NULL) {
					PyGILState_STATE gilState = PyGILState_Ensure();
					PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn",
						(Py_ssize_t)completedRealizations, (Py_ssize_t)realizationsArg);
					if (callbackResult == NULL) {
						PyErr_Print();
						errorOccurred = 1;
					} else {
						Py_DECREF(callbackResult);
					}
					PyGILState_Release(gilState);
				}
			}
		}
		if (errorOccurred) {
			break;
		}
	}
	Py_END_ALLOW_THREADS

	if (errorOccurred) {
		PyErr_SetString(PyExc_RuntimeError, "streaming C null model simulation failed.");
		goto streaming_compute_fail;
	}

	for (npy_int64 groupIndex = 0; groupIndex < groupCount; groupIndex++) {
		npy_int64 start = groupOffsets[groupIndex];
		npy_int64 end = groupOffsets[groupIndex + 1];
		npy_int64 running = 0;
		if (groupScreenedPvalues[groupIndex] > 0.0) {
			for (npy_int64 pos = start; pos < end; pos++) {
				npy_int64 originalIndex = sortedOrder[pos];
				pvalues[originalIndex] = groupScreenedPvalues[groupIndex];
				nullSums[originalIndex] = groupNullSums[groupIndex];
				nullSqSums[originalIndex] = groupNullSqSums[groupIndex];
				nullCounts[originalIndex] = groupNullCounts[groupIndex];
			}
			continue;
		}
		for (npy_int64 pos = start; pos < end; pos++) {
			running += aboveDiff[pos];
			npy_int64 originalIndex = sortedOrder[pos];
			pvalues[originalIndex] = ((double)running + 1.0) / ((double)groupNullCounts[groupIndex] + 1.0);
			nullSums[originalIndex] = groupNullSums[groupIndex];
			nullSqSums[originalIndex] = groupNullSqSums[groupIndex];
			nullCounts[originalIndex] = groupNullCounts[groupIndex];
		}
	}

	PyObject *streamingResult = Py_BuildValue(
		"{s:N,s:N,s:N,s:N,s:n,s:n,s:i}",
		"pvalues", pvaluesArray,
		"null_sum", nullSumArray,
		"null_sq_sum", nullSqSumArray,
		"null_count", nullCountArray,
		"realizations", completedRealizations,
		"groups", groupCount,
		"workers_used", workersUsed);

	free(edgeRights);
	free(sampledIndices);
	free(nodeItems);
	free(nodeOffsets);
	free(nodeDegrees);
	free(nodeUniqueCounts);
	free(nodeNorms);
	free(groupDegreeIndexA);
	free(groupDegreeIndexB);
	free(sortedOrder);
	free(sortedSimilarities);
	free(aboveDiff);
	free(groupNullSums);
	free(groupNullSqSums);
	free(groupNullCounts);
	free(aboveGroupMax);
	free(groupMaxThresholds);
	free(groupScreenedPvalues);
	free(groupActive);
	free(sampleMap);
	Py_XDECREF(edgesArray);
	Py_XDECREF(weightsArray);
	Py_XDECREF(degreePairsArray);
	Py_XDECREF(groupOrderArray);
	Py_XDECREF(groupOffsetsArray);
	Py_XDECREF(originalSimilaritiesArray);
	Py_XDECREF(uniqueDegreesArray);
	return streamingResult;

streaming_compute_fail:
	Py_XDECREF(pvaluesArray);
	Py_XDECREF(nullSumArray);
	Py_XDECREF(nullSqSumArray);
	Py_XDECREF(nullCountArray);
	free(edgeRights);
	free(sampledIndices);
	free(nodeItems);
	free(nodeOffsets);
	free(nodeDegrees);
	free(nodeUniqueCounts);
	free(nodeNorms);
	free(groupDegreeIndexA);
	free(groupDegreeIndexB);
	free(sortedOrder);
	free(sortedSimilarities);
	free(sortEntries);
	free(aboveDiff);
	free(groupNullSums);
	free(groupNullSqSums);
	free(groupNullCounts);
	free(aboveGroupMax);
	free(groupMaxThresholds);
	free(groupScreenedPvalues);
	free(groupActive);
	free(sampleMap);
streaming_fail:
	Py_XDECREF(edgesArray);
	Py_XDECREF(weightsArray);
	Py_XDECREF(degreePairsArray);
	Py_XDECREF(groupOrderArray);
	Py_XDECREF(groupOffsetsArray);
	Py_XDECREF(originalSimilaritiesArray);
	Py_XDECREF(uniqueDegreesArray);
	return NULL;
}

static PyObject *null_model_pvalues(PyObject *self, PyObject *args, PyObject *kwds) {
	static char *kwlist[] = {
		"bipartite_edges", "weights", "degree_pairs",
		"group_order", "group_offsets", "original_similarities",
		"realizations", "threads", "seed", "total_stub_count",
		"show_progress", "progress_interval_seconds",
		"pvalue_screen_threshold", "progress_callback", NULL};

	PyObject *edgesObject = NULL;
	PyObject *weightsObject = NULL;
	PyObject *degreePairsObject = NULL;
	PyObject *groupOrderObject = NULL;
	PyObject *groupOffsetsObject = NULL;
	PyObject *originalSimilaritiesObject = NULL;
	PyArrayObject *edgesArray = NULL;
	PyArrayObject *weightsArray = NULL;
	PyArrayObject *degreePairsArray = NULL;
	PyArrayObject *groupOrderArray = NULL;
	PyArrayObject *groupOffsetsArray = NULL;
	PyArrayObject *originalSimilaritiesArray = NULL;
	Py_ssize_t realizationsArg = 0;
	Py_ssize_t threadsArg = 1;
	unsigned long long seedArg = 0;
	Py_ssize_t totalStubCountArg = 0;
	int showProgress = 0;
	double progressIntervalSeconds = 30.0;
	double pvalueScreenThreshold = 1.0;
	PyObject *progressCallback = NULL;

	if (!PyArg_ParseTupleAndKeywords(
			args, kwds, "OOOOOOnnKn|iddO", kwlist,
			&edgesObject, &weightsObject, &degreePairsObject,
			&groupOrderObject, &groupOffsetsObject, &originalSimilaritiesObject,
			&realizationsArg, &threadsArg, &seedArg, &totalStubCountArg,
			&showProgress, &progressIntervalSeconds, &pvalueScreenThreshold,
			&progressCallback)) {
		return NULL;
	}
	if (progressCallback == Py_None) {
		progressCallback = NULL;
	}
	if (progressCallback != NULL && !PyCallable_Check(progressCallback)) {
		PyErr_SetString(PyExc_TypeError, "progress_callback must be callable or None.");
		return NULL;
	}

	if (realizationsArg < 0) {
		PyErr_SetString(PyExc_ValueError, "realizations must be non-negative.");
		return NULL;
	}
	if (threadsArg <= 0) {
		threadsArg = 1;
	}
	if (totalStubCountArg <= 0) {
		PyErr_SetString(PyExc_ValueError, "total_stub_count must be positive.");
		return NULL;
	}

	edgesArray = (PyArrayObject *)PyArray_FROM_OTF(edgesObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	degreePairsArray = (PyArrayObject *)PyArray_FROM_OTF(degreePairsObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	groupOrderArray = (PyArrayObject *)PyArray_FROM_OTF(groupOrderObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	groupOffsetsArray = (PyArrayObject *)PyArray_FROM_OTF(groupOffsetsObject, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS);
	originalSimilaritiesArray = (PyArrayObject *)PyArray_FROM_OTF(originalSimilaritiesObject, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS);
	if (edgesArray == NULL || degreePairsArray == NULL ||
			groupOrderArray == NULL || groupOffsetsArray == NULL || originalSimilaritiesArray == NULL) {
		goto fail;
	}
	if (weightsObject != NULL && weightsObject != Py_None) {
		weightsArray = (PyArrayObject *)PyArray_FROM_OTF(weightsObject, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS);
		if (weightsArray == NULL) {
			goto fail;
		}
	}

	if (PyArray_NDIM(edgesArray) != 2 || PyArray_DIM(edgesArray, 1) != 2) {
		PyErr_SetString(PyExc_ValueError, "bipartite_edges must have shape (n, 2).");
		goto fail;
	}
	if (PyArray_NDIM(degreePairsArray) != 2 || PyArray_DIM(degreePairsArray, 1) != 2) {
		PyErr_SetString(PyExc_ValueError, "degree_pairs must have shape (g, 2).");
		goto fail;
	}
	if (PyArray_NDIM(groupOrderArray) != 1 ||
			PyArray_NDIM(groupOffsetsArray) != 1 || PyArray_NDIM(originalSimilaritiesArray) != 1) {
		PyErr_SetString(PyExc_ValueError, "group_order, group_offsets, and original_similarities must be one-dimensional.");
		goto fail;
	}

	npy_int64 edgeCount = (npy_int64)PyArray_DIM(edgesArray, 0);
	npy_int64 groupCount = (npy_int64)PyArray_DIM(degreePairsArray, 0);
	npy_int64 originalCount = (npy_int64)PyArray_DIM(originalSimilaritiesArray, 0);
	if ((npy_int64)PyArray_DIM(groupOrderArray, 0) != originalCount ||
			(npy_int64)PyArray_DIM(groupOffsetsArray, 0) != groupCount + 1) {
		PyErr_SetString(PyExc_ValueError, "group array dimensions are inconsistent with original similarities.");
		goto fail;
	}
	if (weightsArray != NULL && (npy_int64)PyArray_DIM(weightsArray, 0) != edgeCount) {
		PyErr_SetString(PyExc_ValueError, "weights length must match bipartite_edges length.");
		goto fail;
	}

	npy_intp outDims[1] = {originalCount};
	PyArrayObject *pvaluesArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_FLOAT64, 0);
	PyArrayObject *nullSumArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_FLOAT64, 0);
	PyArrayObject *nullSqSumArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_FLOAT64, 0);
	PyArrayObject *nullCountArray = (PyArrayObject *)PyArray_ZEROS(1, outDims, NPY_INT64, 0);
	if (pvaluesArray == NULL || nullSumArray == NULL || nullSqSumArray == NULL || nullCountArray == NULL) {
		Py_XDECREF(pvaluesArray);
		Py_XDECREF(nullSumArray);
		Py_XDECREF(nullSqSumArray);
		Py_XDECREF(nullCountArray);
		goto fail;
	}

	npy_int64 *edges = (npy_int64 *)PyArray_DATA(edgesArray);
	double *weights = weightsArray != NULL ? (double *)PyArray_DATA(weightsArray) : NULL;
	npy_int64 *degreePairs = (npy_int64 *)PyArray_DATA(degreePairsArray);
	npy_int64 *groupOrder = (npy_int64 *)PyArray_DATA(groupOrderArray);
	npy_int64 *groupOffsets = (npy_int64 *)PyArray_DATA(groupOffsetsArray);
	double *originalSimilarities = (double *)PyArray_DATA(originalSimilaritiesArray);
	double *pvalues = (double *)PyArray_DATA(pvaluesArray);
	double *nullSums = (double *)PyArray_DATA(nullSumArray);
	double *nullSqSums = (double *)PyArray_DATA(nullSqSumArray);
	npy_int64 *nullCounts = (npy_int64 *)PyArray_DATA(nullCountArray);

	npy_int64 *edgeRights = (npy_int64 *)malloc((size_t)edgeCount * sizeof(npy_int64));
	GroupScheduleEntry *groupSchedule = (GroupScheduleEntry *)malloc((size_t)groupCount * sizeof(GroupScheduleEntry));
	if (edgeRights == NULL || groupSchedule == NULL) {
		Py_XDECREF(pvaluesArray);
		Py_XDECREF(nullSumArray);
		Py_XDECREF(nullSqSumArray);
		Py_XDECREF(nullCountArray);
		free(edgeRights);
		free(groupSchedule);
		PyErr_NoMemory();
		goto fail;
	}
	for (npy_int64 i = 0; i < edgeCount; i++) {
		edgeRights[i] = edges[2 * i + 1];
	}
	for (npy_int64 groupIndex = 0; groupIndex < groupCount; groupIndex++) {
		groupSchedule[groupIndex].groupIndex = groupIndex;
		groupSchedule[groupIndex].sampleCount =
			degreePairs[2 * groupIndex] + degreePairs[2 * groupIndex + 1];
	}
	qsort(groupSchedule, (size_t)groupCount, sizeof(GroupScheduleEntry), compare_group_schedule);
	if (showProgress) {
		fprintf(stderr,
			"C null model pvalues setup: groups=%ld original=%ld realizations=%ld threads=%ld sampleCount[min,max]=[%ld,%ld]\n",
			(long)groupCount, (long)originalCount, (long)realizationsArg, (long)threadsArg,
			(long)(groupCount > 0 ? groupSchedule[0].sampleCount : 0),
			(long)(groupCount > 0 ? groupSchedule[groupCount - 1].sampleCount : 0));
		fflush(stderr);
	}

	uint32_t errorOccurred = 0;
	npy_int64 completedGroups = 0;
	npy_int64 completedRealizations = 0;
	npy_int64 totalRealizationWork = groupCount * (npy_int64)realizationsArg;
	time_t startTime = time(NULL);
	time_t lastProgressTime = startTime;
	if (progressCallback != NULL) {
		PyObject *callbackResult = PyObject_CallFunction(
			progressCallback, "nn", (Py_ssize_t)0, (Py_ssize_t)totalRealizationWork);
		if (callbackResult == NULL) {
			Py_XDECREF(pvaluesArray);
			Py_XDECREF(nullSumArray);
			Py_XDECREF(nullSqSumArray);
			Py_XDECREF(nullCountArray);
			free(edgeRights);
			free(groupSchedule);
			goto fail;
		}
		Py_DECREF(callbackResult);
	}

	npy_int64 scheduleIndex;
	Py_BEGIN_ALLOW_THREADS
#ifdef CV_USE_OPENMP
	omp_set_num_threads((int)threadsArg);
#pragma omp parallel for schedule(dynamic)
#endif
	for (scheduleIndex = 0; scheduleIndex < groupCount; scheduleIndex++) {
		if (parallel_load_u32(&errorOccurred)) {
			continue;
		}
		npy_int64 groupIndex = groupSchedule[scheduleIndex].groupIndex;
		npy_int64 degreeA = degreePairs[2 * groupIndex];
		npy_int64 degreeB = degreePairs[2 * groupIndex + 1];
		npy_int64 sampleCount = degreeA + degreeB;
		npy_int64 groupStart = groupOffsets[groupIndex];
		npy_int64 groupEnd = groupOffsets[groupIndex + 1];
		int withReplacement = edgeCount < (npy_int64)totalStubCountArg;
		double *nullSimilarities = NULL;
		npy_int64 *sampledIndices = NULL;
		SampleMapEntry *sampleMap = NULL;
		CosineMapEntry *cosineMap = NULL;
		npy_int64 *touchedSlots = NULL;
		size_t sampleMapCapacity = next_power_of_two((size_t)(sampleCount * 4 + 16));
		size_t cosineMapCapacity = next_power_of_two((size_t)(sampleCount * 4 + 16));
		double nullSum = 0.0;
		double nullSqSum = 0.0;
		double groupMaxSimilarity = -INFINITY;
		double groupMaxThreshold = -INFINITY;
		npy_int64 aboveGroupMax = 0;
		npy_int64 actualRealizations = 0;
		int stoppedByScreen = 0;
		uint64_t rngState = (uint64_t)seedArg ^
			(UINT64_C(0x9e3779b97f4a7c15) * (uint64_t)(groupIndex + 1));

		nullSimilarities = (double *)malloc((size_t)realizationsArg * sizeof(double));
		sampledIndices = (npy_int64 *)malloc((size_t)sampleCount * sizeof(npy_int64));
		sampleMap = (SampleMapEntry *)calloc(sampleMapCapacity, sizeof(SampleMapEntry));
		cosineMap = (CosineMapEntry *)calloc(cosineMapCapacity, sizeof(CosineMapEntry));
		touchedSlots = (npy_int64 *)malloc((size_t)sampleCount * sizeof(npy_int64));
		if (nullSimilarities == NULL || sampledIndices == NULL || sampleMap == NULL ||
				cosineMap == NULL || (sampleCount > 0 && touchedSlots == NULL)) {
			parallel_store_u32(&errorOccurred, 1);
			free(nullSimilarities);
			free(sampledIndices);
			free(sampleMap);
			free(cosineMap);
			free(touchedSlots);
			continue;
		}
		for (npy_int64 pos = groupStart; pos < groupEnd; pos++) {
			npy_int64 originalIndex = groupOrder[pos];
			if (originalSimilarities[originalIndex] > groupMaxSimilarity) {
				groupMaxSimilarity = originalSimilarities[originalIndex];
			}
		}
		groupMaxThreshold = groupMaxSimilarity - 1e-12;

		for (npy_int64 realizationIndex = 0; realizationIndex < (npy_int64)realizationsArg; realizationIndex++) {
			double similarity = 0.0;
			if (sample_indices(sampledIndices, sampleCount, edgeCount, withReplacement,
					&rngState, sampleMap, sampleMapCapacity, (uint32_t)(realizationIndex + 1)) != 0) {
				parallel_store_u32(&errorOccurred, 1);
				break;
			}
			similarity = sampled_pair_cosine_hashed(
				degreeA, degreeB, sampledIndices, edgeRights, weights,
				cosineMap, touchedSlots, cosineMapCapacity, (uint32_t)(realizationIndex + 1));
			if (similarity < 0.0) {
				parallel_store_u32(&errorOccurred, 1);
				break;
			}
			nullSimilarities[realizationIndex] = similarity;
			nullSum += similarity;
			nullSqSum += similarity * similarity;
			actualRealizations = realizationIndex + 1;
			if (pvalueScreenThreshold < 1.0 && pvalueScreenThreshold > 0.0 &&
					similarity >= groupMaxThreshold) {
				aboveGroupMax++;
				if (((double)aboveGroupMax + 1.0) >=
						pvalueScreenThreshold * ((double)realizationsArg + 1.0)) {
					stoppedByScreen = 1;
					break;
				}
			}
				if (((realizationIndex + 1) % 16) == 0) {
#ifdef CV_USE_OPENMP
#pragma omp atomic
#endif
				completedRealizations += 16;
				if (showProgress) {
					time_t now = time(NULL);
#ifdef CV_USE_OPENMP
#pragma omp critical(null_model_progress)
#endif
					{
						if (difftime(now, lastProgressTime) >= progressIntervalSeconds) {
							lastProgressTime = now;
							if (progressCallback != NULL) {
								PyGILState_STATE gilState = PyGILState_Ensure();
								PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn",
									(Py_ssize_t)parallel_load_count(&completedRealizations), (Py_ssize_t)totalRealizationWork);
								if (callbackResult == NULL) {
									PyErr_Print();
									parallel_store_u32(&errorOccurred, 1);
								} else {
									Py_DECREF(callbackResult);
								}
								PyGILState_Release(gilState);
							}
						}
					}
				}
				if (parallel_load_u32(&errorOccurred)) {
					break;
				}
			}
		}
		npy_int64 remainingRealizations = actualRealizations % 16;
		if (remainingRealizations != 0) {
#ifdef CV_USE_OPENMP
#pragma omp atomic
#endif
			completedRealizations += remainingRealizations;
		}
		if (stoppedByScreen && actualRealizations < (npy_int64)realizationsArg) {
#ifdef CV_USE_OPENMP
#pragma omp atomic
#endif
			completedRealizations += (npy_int64)realizationsArg - actualRealizations;
		}

		if (!parallel_load_u32(&errorOccurred)) {
			if (stoppedByScreen) {
				double screenedPvalue = ((double)aboveGroupMax + 1.0) / ((double)realizationsArg + 1.0);
				for (npy_int64 pos = groupStart; pos < groupEnd; pos++) {
					npy_int64 originalIndex = groupOrder[pos];
					pvalues[originalIndex] = screenedPvalue;
					nullSums[originalIndex] = nullSum;
					nullSqSums[originalIndex] = nullSqSum;
					nullCounts[originalIndex] = actualRealizations;
				}
			} else {
				qsort(nullSimilarities, (size_t)actualRealizations, sizeof(double), compare_double);
				for (npy_int64 pos = groupStart; pos < groupEnd; pos++) {
					npy_int64 originalIndex = groupOrder[pos];
					double threshold = originalSimilarities[originalIndex] - 1e-12;
					npy_int64 below = lower_bound_double(nullSimilarities, actualRealizations,
						threshold);
					npy_int64 aboveOrEqual = actualRealizations - below;
					pvalues[originalIndex] = ((double)aboveOrEqual + 1.0) / ((double)actualRealizations + 1.0);
					nullSums[originalIndex] = nullSum;
					nullSqSums[originalIndex] = nullSqSum;
					nullCounts[originalIndex] = actualRealizations;
				}
			}
		}

		free(nullSimilarities);
		free(sampledIndices);
		free(sampleMap);
		free(cosineMap);
		free(touchedSlots);

#ifdef CV_USE_OPENMP
#pragma omp atomic
#endif
		completedGroups++;
		if (showProgress) {
			time_t now = time(NULL);
			int shouldPrint = 0;
#ifdef CV_USE_OPENMP
#pragma omp critical(null_model_progress)
#endif
			{
				npy_int64 done = parallel_load_count(&completedGroups);
				if (difftime(now, lastProgressTime) >= progressIntervalSeconds || done == groupCount) {
					lastProgressTime = now;
					shouldPrint = 1;
				}
				if (shouldPrint) {
					if (progressCallback != NULL) {
						npy_int64 progressValue = done == groupCount ?
							totalRealizationWork : parallel_load_count(&completedRealizations);
						PyGILState_STATE gilState = PyGILState_Ensure();
						PyObject *callbackResult = PyObject_CallFunction(progressCallback, "nn",
							(Py_ssize_t)progressValue, (Py_ssize_t)totalRealizationWork);
						if (callbackResult == NULL) {
							PyErr_Print();
							parallel_store_u32(&errorOccurred, 1);
						} else {
							Py_DECREF(callbackResult);
						}
						PyGILState_Release(gilState);
					} else {
						double elapsed = difftime(now, startTime);
						double rate = elapsed > 0.0 ? (double)done / elapsed : 0.0;
						fprintf(stderr, "C null model: %ld/%ld groups complete (%.2f groups/sec)\n",
							(long)done, (long)groupCount, rate);
						fflush(stderr);
					}
				}
			}
		}
	}
	Py_END_ALLOW_THREADS

	free(edgeRights);
	free(groupSchedule);

	if (parallel_load_u32(&errorOccurred)) {
		Py_XDECREF(pvaluesArray);
		Py_XDECREF(nullSumArray);
		Py_XDECREF(nullSqSumArray);
		Py_XDECREF(nullCountArray);
		PyErr_SetString(PyExc_RuntimeError, "C null model simulation failed, likely due to memory allocation failure.");
		goto fail;
	}

	PyObject *result = Py_BuildValue(
		"{s:N,s:N,s:N,s:N,s:n,s:n}",
		"pvalues", pvaluesArray,
		"null_sum", nullSumArray,
		"null_sq_sum", nullSqSumArray,
		"null_count", nullCountArray,
		"realizations", realizationsArg,
		"groups", groupCount);

	Py_XDECREF(edgesArray);
	Py_XDECREF(weightsArray);
	Py_XDECREF(degreePairsArray);
	Py_XDECREF(groupOrderArray);
	Py_XDECREF(groupOffsetsArray);
	Py_XDECREF(originalSimilaritiesArray);
	return result;

fail:
	Py_XDECREF(edgesArray);
	Py_XDECREF(weightsArray);
	Py_XDECREF(degreePairsArray);
	Py_XDECREF(groupOrderArray);
	Py_XDECREF(groupOffsetsArray);
	Py_XDECREF(originalSimilaritiesArray);
	return NULL;
}

static PyMethodDef methods[] = {
	{"cosine", (PyCFunction)cosine, METH_VARARGS | METH_KEYWORDS, "Calculate cosine similarity with threshold."},
	{"estimate_idf_weights_shuffled", (PyCFunction)estimate_idf_weights_shuffled, METH_VARARGS | METH_KEYWORDS, "Estimate shuffled IDF edge weights in C."},
	{"null_model_groups", (PyCFunction)null_model_groups, METH_VARARGS | METH_KEYWORDS, "Build degree-pair groups for null-model similarities."},
	{"null_model_pvalues_streaming", (PyCFunction)null_model_pvalues_streaming, METH_VARARGS | METH_KEYWORDS, "Calculate normalized null-model p-values by streaming realizations."},
	{"null_model_pvalues", (PyCFunction)null_model_pvalues, METH_VARARGS | METH_KEYWORDS, "Calculate null-model p-values for bipartite cosine similarities."},
	{NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
	PyModuleDef_HEAD_INIT,
	"fastcosine_core",
	NULL,
	-1,
	methods,
};

PyMODINIT_FUNC PyInit_fastcosine_core(void) {
	import_array();
	return PyModule_Create(&module);
}
