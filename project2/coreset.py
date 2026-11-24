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
    nearest[chosen[0]] = -np.inf
    for _ in range(size - 1):
        index = int(np.argmax(nearest))
        chosen.append(index)
        distance = _pairwise_sq_distances(features, features[index][None, :])[:, 0]
        nearest = np.minimum(nearest, distance)
        nearest[chosen] = -np.inf
    return features[np.sort(np.array(chosen, dtype=np.int64))]


def greedy_k_center_cuda(features, size, seed=0):
    """Run the same full-dimensional greedy selection on the CUDA device."""
    import torch

    if size >= features.shape[0]:
        return features
    with torch.inference_mode():
        points = torch.as_tensor(features, dtype=torch.float32, device="cuda")
        norms = torch.sum(points * points, dim=1)
        first = int(np.random.default_rng(seed).integers(len(points)))
        selected = torch.empty(size, dtype=torch.long, device=points.device)
        selected[0] = first
        nearest = (norms + norms[first] - 2 * (points @ points[first])).clamp_min_(0)
        nearest[first] = -torch.inf
        for step in range(1, size):
            index = torch.argmax(nearest)
            selected[step] = index
            index_vector = index.reshape(1)
            center = points.index_select(0, index_vector).squeeze(0)
            center_norm = norms.index_select(0, index_vector).squeeze(0)
            distance = (norms + center_norm - 2 * (points @ center)).clamp_min_(0)
            torch.minimum(nearest, distance, out=nearest)
            nearest.index_fill_(0, index_vector, -torch.inf)
        indices = selected.sort().values.cpu().numpy()
    return features[indices]


def sample_coreset(features, ratios, seed=0, device="cpu"):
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
        selection = greedy_k_center_cuda if device.startswith("cuda") else greedy_k_center
        samples = selection(samples, size, seed=seed + index)
    return samples
