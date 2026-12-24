import unittest
import numpy as np
import pandas as pd
from recommender.data import synthetic,validate,chronological_split
from recommender.models import Recommender,combine
from recommender.evaluation import ranking_metrics,benchmark

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r,cls.m=synthetic(42,users=12,items=45,interactions=15)
        cls.train,cls.val,cls.test=chronological_split(cls.r)
        cls.engine=Recommender(cls.m,cls.train,rank=5)
    def test_split_no_leakage(self):
        keys=lambda x:set(zip(x.userId,x.movieId))
        self.assertFalse(keys(self.train)&keys(self.val))
        self.assertFalse(keys(self.train)&keys(self.test))
        self.assertFalse(keys(self.val)&keys(self.test))
        self.assertEqual(len(self.train)+len(self.val)+len(self.test),len(self.r))
        for u in self.val.userId.unique():
            self.assertLess(self.train[self.train.userId==u].timestamp.max(),self.val[self.val.userId==u].timestamp.min())
            self.assertLess(self.val[self.val.userId==u].timestamp.max(),self.test[self.test.userId==u].timestamp.min())
    def test_duplicate_validation(self):
        with self.assertRaises(ValueError): validate(pd.concat([self.r,self.r.iloc[:1]]),self.m)
    def test_rating_validation(self):
        r=self.r.copy();r.loc[0,"rating"]=99
        with self.assertRaises(ValueError):validate(r,self.m)
    def test_models_exclude_seen(self):
        for name in self.engine.models+["hybrid"]:
            rec=self.engine.recommend(1,name,5)
            self.assertEqual(len(rec),5);self.assertEqual(rec.movieId.nunique(),5)
            self.assertFalse(set(rec.movieId)&set(self.train[self.train.userId==1].movieId))
            self.assertTrue(np.isfinite(rec.score).all())
    def test_cold_start(self):
        expected=self.engine.recommend(-1,"popularity",5).movieId.tolist()
        self.assertEqual(expected,self.engine.recommend(-1,"hybrid",5).movieId.tolist())
    def test_metric_known_result(self):
        d=ranking_metrics([1,4,2],{1,2,3},3)
        self.assertAlmostEqual(d["precision"],2/3);self.assertAlmostEqual(d["recall"],2/3)
        self.assertEqual(d["mrr"],1);self.assertEqual(d["hit_rate"],1)
        self.assertAlmostEqual(d["ndcg"],(1+.5)/(1+1/np.log2(3)+.5))
    def test_zero_hit(self):
        self.assertEqual(ranking_metrics([1,2],{3},2)["ndcg"],0)
    def test_invalid_weights(self):
        with self.assertRaises(ValueError): combine({"a":np.zeros(2)},{"b":1})
        with self.assertRaises(ValueError): combine({"a":np.zeros(2)},{"a":0})
    def test_deterministic_recommendations(self):
        another=Recommender(self.m,self.train,rank=5)
        self.assertEqual(another.recommend(1).movieId.tolist(),self.engine.recommend(1).movieId.tolist())
    def test_benchmark(self):
        result,_=benchmark(self.r,self.m,Recommender,k=5)
        self.assertEqual(result["dataset"],"synthetic")
        self.assertAlmostEqual(sum(result["weights"].values()),1)
        self.assertGreater(result["test_users"],0)
        for row in result["test_metrics"]:
            for name in ["precision","recall","ndcg","mrr","coverage","hit_rate"]:
                self.assertTrue(0<=row[name]<=1+1e-10)
    def test_optional_neural(self):
        try: import torch
        except ImportError: self.skipTest("PyTorch not installed")
        engine=Recommender(self.m,self.train,rank=5).add_neural(epochs=1)
        rec=engine.recommend(1,"neural",5)
        self.assertEqual(len(rec),5); self.assertTrue(np.isfinite(rec.score).all())
if __name__=="__main__":unittest.main()
