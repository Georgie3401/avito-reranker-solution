"""Official linear-gain NDCG, with reproducible tie handling."""
import numpy as np


DISCOUNT = 1 / np.log2(np.arange(2, 12))


def group_sizes(ids):
    ids = np.asarray(ids)
    if len(ids) == 0:
        raise ValueError("No searches")
    return np.diff(np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)])


class SearchMetric:
    """Precompute the ideal ranking for a frame sorted by search_id, item_id."""

    def __init__(self, frame):
        if not frame.search_id.is_monotonic_increasing:
            raise ValueError("Sort by search_id first")
        same = frame.search_id.eq(frame.search_id.shift())
        if (same & frame.item_id.le(frame.item_id.shift())).any():
            raise ValueError("Expected distinct ascending item IDs within searches")
        self.y = frame.target.to_numpy(dtype=np.float64)
        sizes = group_sizes(frame.search_id)
        self.starts = np.cumsum(sizes) - sizes
        self.group = np.repeat(np.arange(len(sizes)), sizes)
        self.positions = np.arange(len(frame)) - self.starts[self.group]
        self.weights = np.pad(DISCOUNT, (0, max(0, sizes.max()-10)))[self.positions]
        self.ideal = self._dcg(self.y)
        self.active = self.ideal > 0
        if not self.active.any():
            raise ValueError("No searches with positive relevance")

    def _dcg(self, scores):
        # Stable sorting preserves the lexicographic item order for tied scores.
        order = np.lexsort((-scores, self.group))
        return np.add.reduceat(self.y[order] * self.weights, self.starts)

    def per_search(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != self.y.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per impression")
        return self._dcg(scores)[self.active] / self.ideal[self.active]

    def __call__(self, scores):
        return self.per_search(scores).mean()
