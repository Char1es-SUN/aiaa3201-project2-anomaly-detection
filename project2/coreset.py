"""Greedy k-center coreset selection for the compressed feature bank."""

import numpy as np


def _pairwise_sq_distances(x, y):
    distances = np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - 2 * x @ y.T
    return np.maximum(distances, 0)


def greedy_k_center(features, size, seed=0):
    """Pick `size` samples so that every dropped sample stays close to a kept one."""
    count = features.shape[0]
    if size >= count:
        return features
    generator = np.random.default_rng(seed)
    chosen = [int(generator.integers(count))]
    nearest = _pairwise_sq_distances(features, features[chosen[0]][None, :])[:, 0]
    for _ in range(size - 1):
        index = int(np.argmax(nearest))
        chosen.append(index)
        distance = _pairwise_sq_distances(features, features[index][None, :])[:, 0]
        nearest = np.minimum(nearest, distance)
    return features[np.sort(np.array(chosen, dtype=np.int64))]


def sample_coreset(features, ratios, seed=0):
    """Apply each retention ratio in `ratios`; several ratios intersect.

    With `ratios=(0.25, 0.1)` the 10% subset is re-selected from the 25% subset,
    so the smaller bank is always a subset of the larger one and the ablation
    isolates bank size as the only changing factor.
    """
    samples = np.asarray(features, dtype=np.float32)
    if not ratios:
        return samples
    for index, ratio in enumerate(ratios):
        size = max(1, int(round(samples.shape[0] * ratio)))
        samples = greedy_k_center(samples, size, seed=seed + index)
    return samples