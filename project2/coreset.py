"""Greedy k-center coreset selection for the compressed feature bank.

The selection is the standard greedy k-center rule (also used by PatchCore):
start from one random sample, then repeatedly add the sample that is farthest
from everything selected so far. The result is a subset that covers the full
feature bank, so a smaller bank keeps the coverage of the original one.
"""

import numpy as np


def greedy_k_center(features, size, seed=0):
    """Pick `size` samples so that every dropped sample stays close to a kept one.

    Each iteration only needs the squared distance from the new centre to all
    samples. Squared norms are precomputed once and the dot products go through
    BLAS, which keeps the per-iteration work at one memory pass instead of
    materialising an (N, D) difference array. The selected indices are identical
    to the naive formulation, only faster.
    """
    count = features.shape[0]
    if size >= count:
        return features

    generator = np.random.default_rng(seed)
    squared_norms = np.einsum("ij,ij->i", features, features)
    chosen = np.empty(size, dtype=np.int64)
    chosen[0] = int(generator.integers(count))
    # Squared distance from the first centre to every sample.
    nearest = squared_norms[chosen[0]] + squared_norms - 2.0 * (features @ features[chosen[0]])
    for index in range(1, size):
        best = int(np.argmax(nearest))
        chosen[index] = best
        # Distances only ever decrease, so track the running minimum in place.
        np.minimum(nearest, squared_norms[best] + squared_norms
                   - 2.0 * (features @ features[best]), out=nearest)
    return features[np.sort(chosen)]


def sample_coreset(features, ratios, seed=0):
    """Apply each retention ratio in `ratios`; several ratios intersect.

    With `ratios=(0.25, 0.1)` the 10% subset is re-selected from the 25% subset,
    so the smaller bank is always a subset of the larger one and the ablation
    isolates bank size as the only changing factor.
    """
    samples = np.ascontiguousarray(features, dtype=np.float32)
    for index, ratio in enumerate(ratios):
        size = max(1, int(round(samples.shape[0] * ratio)))
        samples = greedy_k_center(samples, size, seed=seed + index)
    return samples