import unittest

import numpy as np
import pandas as pd

from src.repeats import links, summarize


def candidate_list(s, seconds, scores, day=1):
    return pd.DataFrame({"search_id":s, "item_id":["1","2","3"], "query":"q", "day":day,
                         "category":3, "location_id":57, "views":51, "cat_views":18, "median":110,
                         "hours":10+seconds/3600, "age":np.array([2., 4., 7.])+seconds/86400,
                         "pctr":scores})


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.concat([candidate_list("a",0,[.1, .2, .3]),
                               candidate_list("b",60,[.12, .25, .32]),
                               candidate_list("c",120,[.14, .26, .33])], ignore_index=True)

    def test_past_does_not_depend_on_unseen_lists(self):
        full = summarize(links(self.data, 1), "past")
        earlier = summarize(links(self.data.iloc[:6], 1), "past")
        pd.testing.assert_frame_equal(full.loc[earlier.index], earlier)
        self.assertEqual(list(full.index), list(range(3, 9)))
        np.testing.assert_allclose(earlier.past_time, 60., atol=1e-4)
        np.testing.assert_allclose(earlier.past_dp_res, [0., -.03, 0.], atol=1e-6)

    def test_batch_isolated_by_day_and_looks_forward(self):
        z = links(self.data, 1)
        full = summarize(z, "future")
        self.assertEqual(list(full.index), list(range(6)))
        np.testing.assert_allclose(full.future_dp_res.iloc[:3], [0., .03, 0.], atol=1e-6)
        self.assertEqual(full.future_count.tolist(), [2,2,2,1,1,1])
        self.data.loc[6:, "day"] = 2
        limited = summarize(links(self.data, 1), "future")
        self.assertEqual(list(limited.index), [0,1,2])
        self.assertEqual(limited.future_count.tolist(), [1,1,1])

    def test_same_time_ignored_and_target_irrelevant(self):
        data = pd.concat([self.data.iloc[:3], candidate_list("z", 0, [.4, .5, .6])], ignore_index=True)
        for key in ["past", "future"]:
            self.assertTrue(summarize(links(data, 1), key).empty)
            a = summarize(links(self.data, 1), key)
            b = summarize(links(self.data.assign(target=np.arange(9)), 1), key)
            pd.testing.assert_frame_equal(a,b)
