import unittest

import numpy as np
import pandas as pd
import torch

from src.band import reflect
from src.batch_rank import soft_gradient
from src.browsing import context
from src.features import KEYS
from src.impressions import edge_rows, collapse
from src.set_rank import CompetitionNet, offset
from src.title_model import ridge
from src.token_adjust import gradient, labeled_terms
from scipy import sparse
from scipy.optimize import check_grad


def example():
    return pd.DataFrame({
        "search_id":["a","a","b","b"], "item_id":["1","2","1","2"], "day":4,
        "s":[0,0,1,1], "known":1, "views":42, "q":[1,1,2,2], "loc":50,
        "cat":5,"budget":2000., "seen":0, "age":[1.,5.,1.01,5.01],
        "hours":[2.,2.,2.24,2.24], "raw":[.231,.07,.281,.071]})


class DecemberTests(unittest.TestCase):
    def test_band_boundaries(self):
        p = np.array([.03,.22,.231,.277,.281])
        y = reflect(p)
        np.testing.assert_array_equal(y[[0,1,4]],p[[0,1,4]])
        self.assertGreater(y[2],y[3])
        self.assertLess(abs(y[4]-y[2]),.003)

    def test_exposure_direction_and_no_labels(self):
        f = example()
        e = edge_rows(f,1,0)
        self.assertEqual(len(e),2)
        self.assertTrue(e.same_hist.all())
        self.assertTrue(e.consistent.all())
        self.assertTrue(e.overlap.eq(2).all())
        self.assertLess(e.dp.max(),.003)
        z = collapse(e)
        self.assertTrue(z.loc[[0,1],"b_time"].isna().all())
        self.assertTrue(z.loc[[2,3],"f_time"].isna().all())
        np.testing.assert_allclose(z.loc[[2,3],"b_time"],864)
        t = collapse(edge_rows(f.assign(target=[3,0,0,1]),1,0))
        pd.testing.assert_frame_equal(z,t)
        with self.assertRaises(ValueError):
            edge_rows(f.assign(day=[3,3,4,4]),1,0)

    def test_distinct_browsing_histories(self):
        e = edge_rows(example().assign(views=[1,1,2,2]),1,0)
        self.assertTrue(e.empty)

    def test_page_tokens(self):
        f = example().rename(columns={"views":"user_views_7d","cat":"user_logcat_views_7d",
              "budget":"user_logcat_median_view_price_7d","hours":"user_logcat_hours_since_view",
              "age":"item_age_days","raw":"pctr"})
        f = f.assign(category=5,price=[500,600,500,600],query=["лампа","лампа","лампа люкс","лампа люкс"],
                     title=["лампа люкс","лампа","лампа люкс","лампа"])
        x = context(f,1)
        self.assertTrue(x[KEYS].equals(f[KEYS]))
        self.assertEqual(list(x.refine2),[1.,0.,0.,0.])
        pd.testing.assert_frame_equal(x,context(f.assign(target=[0,3,1,1]),1))

    def test_term_groups(self):
        self.assertEqual(set(labeled_terms(("Ёлка 100","елка лес"))),{"mелка","n100","aлес"})

    def test_softmax_gradients(self):
        class Dataset:
            def get_label(self):
                return np.array([0.,1.,.4,.2,.3])
            def get_group(self):
                return np.array([2,3])
        ds = Dataset()
        raw = np.array([.5,.1,-.2,.3,-1.2])
        g,h = soft_gradient(raw,ds)
        np.testing.assert_allclose([g[:2].sum(),g[2:].sum()],0.,atol=1.e-10)
        self.assertTrue((h>0).all())
        x = sparse.csr_matrix(np.arange(15).reshape(5,3)/10)
        params = (x,np.array([0,2]),ds.get_group(),ds.get_label(),raw,np.array([1.,.9]),.1)
        err = check_grad(lambda w:gradient(w,*params)[0],lambda w:gradient(w,*params)[1],
                         np.array([.52,.23,-.76]))
        self.assertLess(err,1.e-6)

    def test_title_solver(self):
        x = np.array([[1.,2.,0.],[.2,.7,1.],[.1,1.,.2],[1.,0.,0.]],dtype="float32")
        y = np.eye(4,dtype="float32")
        expected = np.linalg.solve(x.T@x+1.6*np.eye(3),x.T)
        np.testing.assert_allclose(ridge(sparse.csr_matrix(x),y),expected,atol=2.e-6)

    def test_offset_within_search_only(self):
        f = example().assign(band_p=[.3,.1,.4,.5])
        np.testing.assert_allclose(offset(f)[:2],offset(f.iloc[:2]))
        self.assertAlmostEqual(float(offset(f).sum()),0.,places=6)

    def test_padding_and_permutation(self):
        torch.manual_seed(7)
        x = torch.randn(2,5,7)
        mask = torch.tensor([[True,True,True,False,False],[True]*5])
        for mode in ("attend","gated"):
            model = CompetitionNet(7,mode).eval()
            with torch.no_grad():
                a = model(x,mask)
                changed = x.clone()
                changed[~mask] = 100.
                b = model(changed.flip(1),mask.flip(1)).flip(1)
            torch.testing.assert_close(a,b,rtol=1.e-5,atol=1.e-6)


if __name__=="__main__":
    unittest.main()
