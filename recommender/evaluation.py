"""Offline top-K ranking evaluation; validation-only blend selection and test ablations."""
import itertools
import time
import numpy as np
import pandas as pd
from .models import combine
from .data import chronological_split

def ranking_metrics(recommended,relevant,k):
    relevant=set(relevant)
    if not relevant or k<=0: raise ValueError("Metrics require nonempty relevance and positive K")
    ranked=list(recommended)[:k]
    if len(set(ranked))!=len(ranked): raise ValueError("Duplicate recommendations")
    hit=np.array([x in relevant for x in ranked],float)
    discounts=1/np.log2(np.arange(2,len(hit)+2))
    ideal=(1/np.log2(np.arange(2,min(k,len(relevant))+2))).sum()
    where=np.flatnonzero(hit)
    return {"precision":float(hit.sum()/k),"recall":float(hit.sum()/len(relevant)),"ndcg":float((hit*discounts).sum()/ideal),"mrr":float(1/(where[0]+1)) if len(where) else 0.0,"hit_rate":float(hit.any())}

def relevant_users(engine, heldout):
    # Only users with >=1 positive held-out item and history are scored.
    pairs=heldout[heldout.rating>=engine.threshold].groupby("userId").movieId.agg(set)
    return {int(u):s for u,s in pairs.items() if int(u) in engine.history}

def prepare(engine,heldout):
    truth=relevant_users(engine,heldout)
    if not truth: raise ValueError("No evaluable users with positive held-out ratings")
    return truth,{u:engine.components(u) for u in truth}

def evaluate(engine,truth,cache,k,method,weights=None):
    metrics=[]; catalog=set()
    start=time.perf_counter()
    for u,rel in truth.items():
        comp=cache[u]; scores=combine(comp,weights) if weights is not None else comp[method]
        ranked=engine.rank(u,scores,k)
        catalog.update(ranked)
        metrics.append(ranking_metrics(ranked,rel,k))
    result=pd.DataFrame(metrics).mean().to_dict()
    result.update({"method":method,"users":len(metrics),"coverage":len(catalog)/len(engine.ids),"ranking_ms_per_user":1000*(time.perf_counter()-start)/len(metrics)})
    return result

def tune(engine,truth,cache,k):
    # Discrete simplex search with all available models, granularity 0.25.
    names=engine.models
    candidates=itertools.product(range(5),repeat=len(names))
    best=None
    for parts in candidates:
        if sum(parts)!=4: continue
        weights={n:p/4 for n,p in zip(names,parts) if p}
        result=evaluate(engine,truth,cache,k,"hybrid",weights)
        quality=(result["ndcg"],result["recall"],result["precision"])
        if best is None or quality>best[0]: best=(quality,weights,result)
    return best[1],best[2]

def benchmark(ratings,movies,engine_cls,k=10,seed=42,use_neural=False,epochs=8,source="synthetic"):
    from time import perf_counter
    train,val,test=chronological_split(ratings)
    start=perf_counter()
    first=engine_cls(movies,train,seed=seed)
    if use_neural: first.add_neural(epochs)
    truth,cache=prepare(first,val)
    weights,validation=tune(first,truth,cache,k)
    # Retrain on train+validation, never tune on test.
    combined=pd.concat([train,val],ignore_index=True)
    final=engine_cls(movies,combined,seed=seed)
    if use_neural: final.add_neural(epochs)
    test_truth,test_cache=prepare(final,test)
    results=[evaluate(final,test_truth,test_cache,k,name) for name in final.models]
    results.append(evaluate(final,test_truth,test_cache,k,"hybrid",weights))
    active=list(weights)
    ablations=[]
    for name in active:
        reduced={key:value for key,value in weights.items() if key!=name}
        if reduced: ablations.append(evaluate(final,test_truth,test_cache,k,"without_"+name,reduced))
    if len(active)==1:
        # A single active component is a legitimate tuning result, not a blend.
        # Report a fixed equal-weight ensemble for comparison, not cherry-picked.
        results.append(evaluate(final,test_truth,test_cache,k,"equal_weight",{m:1 for m in final.models}))
    report={"dataset":source,"seed":seed,"k":k,"rating_threshold":4.0,"ratings":len(ratings),"movies":len(movies),"users":ratings.userId.nunique(),"split":{"train":len(train),"validation":len(val),"test":len(test)},"validation_users":len(truth),"test_users":len(test_truth),"excluded_test_users":int(ratings.userId.nunique()-len(test_truth)),"weights":weights,"validation_metrics":validation,"test_metrics":results,"ablations":ablations,"neural_enabled":use_neural,"elapsed_seconds":perf_counter()-start,"protocol":"Per-user chronological split; all unseen catalog items ranked; train+validation refit; relevance rating >=4; macro user means. Items seen in fit excluded. Validation selects blend weights; no test tuning."}
    if final.neural: report["neural_training_loss"]=final.neural.losses
    return report,final
