"""Popularity, genre content, implicit item-CF, SVD, and optional neural CF."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD

def scale(scores):
    x=np.asarray(scores,dtype=float).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite model scores")
    lo=x.min(); hi=x.max()
    return (x-lo)/(hi-lo) if hi>lo else np.zeros_like(x)

class Recommender:
    def __init__(self,movies,train,seed=42,threshold=4.0,rank=32):
        self.movies=movies.reset_index(drop=True)
        self.ids=self.movies.movieId.to_numpy()
        self.item_index={int(x):i for i,x in enumerate(self.ids)}
        self.user_ids=sorted(train.userId.unique())
        self.user_index={int(x):i for i,x in enumerate(self.user_ids)}
        self.seed=seed; self.threshold=threshold
        self.train=train.copy(); self.history={}
        for u,g in train.groupby("userId"):
            ix=np.array([self.item_index[int(i)] for i in g.movieId],dtype=int)
            self.history[int(u)]=(ix,g.rating.to_numpy(float))
        row=train.userId.map(self.user_index).to_numpy(int)
        col=train.movieId.map(self.item_index).to_numpy(int)
        positive=(train.rating.to_numpy()>=threshold).astype(float)
        shape=(len(self.user_ids),len(self.ids))
        self.interactions=csr_matrix((positive,(row,col)),shape=shape); self.interactions.eliminate_zeros()
        self.pop=np.asarray(self.interactions.sum(axis=0)).ravel()
        # Genre features and sparse item profiles; no test ratings used.
        text=self.movies.genres.str.replace("|"," ",regex=False).fillna("unknown")
        self.content=TfidfVectorizer(token_pattern=r"(?u)\b[\w-]+\b",lowercase=True).fit_transform(text)
        self.item_vectors=normalize(self.interactions.T.tocsr(),axis=1)
        self.svd=None
        n=min(rank, min(shape)-1)
        if n>=1 and self.interactions.nnz:
            self.svd=TruncatedSVD(n_components=n,random_state=seed)
            self.user_factors=self.svd.fit_transform(self.interactions)
        self.neural=None

    def add_neural(self,epochs=8):
        from .neural import NeuralCF
        self.neural=NeuralCF(self,epochs=epochs)
        return self

    @property
    def models(self):
        return ["popularity","content","item_cf","svd"]+(["neural"] if self.neural else [])

    def components(self,user):
        user=int(user)
        if user not in self.history:
            return {k:scale(self.pop) for k in self.models}
        ix,ratings=self.history[user]
        pos=ix[ratings>=self.threshold]
        if not len(pos):
            return {k:scale(self.pop) for k in self.models}
        # Content score = mean cosine similarity to positively rated items.
        profile=self.content[pos].mean(axis=0)
        c=np.asarray(self.content @ np.asarray(profile).reshape(-1)).ravel()
        # Item-based CF = mean cosine similarity to positives in user interaction space.
        profile=self.item_vectors[pos].mean(axis=0)
        cf=np.asarray(self.item_vectors @ np.asarray(profile).reshape(-1)).ravel()
        svd=self.user_factors[self.user_index[user]] @ self.svd.components_ if self.svd is not None else self.pop
        result={"popularity":scale(self.pop), "content":scale(c),"item_cf":scale(cf),"svd":scale(svd)}
        if self.neural:
            result["neural"]=scale(self.neural.scores(self.user_index[user],len(self.ids)))
        return result

    def rank(self,user,scores,k=10):
        user=int(user); scores=np.asarray(scores,float)
        if scores.shape!=(len(self.ids),) or not np.isfinite(scores).all() or k<1:
            raise ValueError("Invalid scores or K")
        eligible=np.ones(len(self.ids),bool)
        if user in self.history:
            eligible[self.history[user][0]]=False
        ix=np.flatnonzero(eligible)
        order=np.lexsort((self.ids[ix],-scores[ix]))
        return self.ids[ix[order[:k]]]

    def recommend(self,user,method="hybrid",k=10,weights=None):
        components=self.components(user)
        if method=="hybrid":
            weights=weights or {"content":.4,"item_cf":.3,"svd":.2,"popularity":.1}
            scores=combine(components,weights)
        else:
            scores=components[method]
        ids=self.rank(user,scores,k)
        result=self.movies.set_index("movieId").loc[ids].reset_index()
        result["score"]=[float(scores[self.item_index[int(i)]]) for i in ids]
        return result

def combine(components,weights):
    if not weights or any(k not in components for k in weights) or any(not np.isfinite(w) or w<0 for w in weights.values()) or sum(weights.values())<=0:
        raise ValueError("Invalid ensemble weights")
    return sum(components[k]*w for k,w in weights.items())/sum(weights.values())
