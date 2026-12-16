import unittest

import numpy as np
import pandas as pd

from src.context import relevance
from src.evaluate import blend
from src.finalist import evaluate, validation_blend
from src.models import normalized_gain


class RankingTests(unittest.TestCase):
    def test_validation_blend_averages_scores_before_ranking(self):
        frame = pd.DataFrame({"base": [1, 0], "context": [0, 3]})
        scores = validation_blend(["base", "context"], "2", frame)
        np.testing.assert_array_equal(scores, [0.5, 1.5])

    def test_duplicate_validation_days_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate(["base"], ["2", "2"])

    def test_gain_normalization_reproduces_ideal_dcg(self):
        labels = np.array([3, 0, 1, 0, 3, 3, 1])
        sizes = np.array([3, 4])
        normalized = normalized_gain(labels, sizes)
        for search in np.split(normalized, [3]):
            ideal = np.sort(search)[::-1]
            dcg = (ideal/np.log2(np.arange(len(search))+2)).sum()
            self.assertAlmostEqual(dcg, 1)

    def test_empty_queries_and_repeated_titles(self):
        features = relevance(["", "кот", "кот"], ["кот", "кот", "кот серый"], [1, 2])
        np.testing.assert_array_equal(features[0], [0, 0])
        self.assertAlmostEqual(features[1, 1], 1)
        self.assertLess(features[2, 1], features[1, 1])

    def test_blending_constant_groups(self):
        frame = pd.DataFrame({
            "search_id": ["a", "b", "b", "c", "c"],
            "pctr": [0, 1, 1, 0.1, 0.2],
            "cat": [1, 0, 0, -2, 1],
        })
        for method in ["score", "rank"]:
            scores = blend(frame, ["pctr", "cat"], method)
            np.testing.assert_array_equal(scores[:3], np.zeros(3))
            self.assertGreater(scores[-1], scores[-2])
