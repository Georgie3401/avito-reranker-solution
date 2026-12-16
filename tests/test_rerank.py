import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.competition import local_prices, neural
from src.lexical import NAMES, compare
from src.neural import BatchedScorer


class RerankTests(unittest.TestCase):
    def test_neural_scores_follow_pair_ids_but_ranks_are_search_local(self):
        frame = pd.DataFrame({
            "search_id": ["a", "a", "b", "b"], "price": [10, 20, 30, 40],
            "pctr": [1, 0, 1, 0], "pctr_percentile": [.5, 1, .5, 1],
            "trigram_recall": [1, 0, 1, 0],
        })
        mapping = pd.DataFrame({"pair": [1, 0, 1, 2]})
        with TemporaryDirectory(dir=".") as tmp, patch("src.competition.WORK", Path(tmp)):
            folder = Path(tmp)/"bge_scores"
            folder.mkdir()
            pd.DataFrame({"pair": [0, 1], "bge": [-1, 2]}).to_parquet(folder/"0.parquet")
            with self.assertRaisesRegex(ValueError, "1 missing bge"):
                neural(frame, mapping, "bge")
            pd.DataFrame({"pair": [2], "bge": [4]}).to_parquet(folder/"2.parquet")
            extra = neural(frame, mapping, "bge")
            np.testing.assert_array_equal(extra.bge, [2, -1, 2, 4])
            np.testing.assert_array_equal(extra.bge_gap, [0, 3, 2, 0])
            np.testing.assert_array_equal(extra.bge_rank, [1, 2, 2, 1])

    def test_numeric_variant_not_confused_with_brand_alias(self):
        scores = dict(zip(NAMES, compare("айфон 13 про", "iPhone 14 Pro"), strict=True))
        self.assertEqual(scores["numeric_conflict"], 1)
        self.assertAlmostEqual(scores["lemma_recall"], 2/3)
        match = dict(zip(NAMES, compare("айфон 13 про", "iPhone 13 Pro"), strict=True))
        self.assertEqual(match["lemma_recall"], 1)

    def test_comparable_price_is_search_local(self):
        frame = pd.DataFrame({
            "search_id": ["a"]*9 + ["b"],
            "price": [10]*8 + [100, 500],
            "pctr": list(range(9, 0, -1)) + [1],
        })
        extra = local_prices(frame, frame.pctr)
        self.assertAlmostEqual(extra["match_price"].iloc[8], np.log(10))
        self.assertEqual(extra["match_price"].iloc[9], 0)

    def test_length_sort_preserves_pair_order(self):
        class FakeScorer(BatchedScorer):
            def encode(self, texts):
                return texts

            def forward(self, sequences):
                return np.array([s[0] for s in sequences])

        inputs = [[3]*3, [1], [9]*2, [7], [5]*4]
        np.testing.assert_array_equal(FakeScorer().score(inputs, 2), [3, 1, 9, 7, 5])
