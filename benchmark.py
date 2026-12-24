from pathlib import Path
import argparse
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recommender.data import synthetic, load_movielens,download_movielens
from recommender.models import Recommender
from recommender.evaluation import benchmark

def main():
    p=argparse.ArgumentParser(description="Benchmark ranking models with held-out test ratings")
    p.add_argument("--dataset",choices=["synthetic","movielens"],default="movielens")
    p.add_argument("--data-dir",type=Path,default=Path("data/ml-latest-small"))
    p.add_argument("--download",action="store_true")
    p.add_argument("--neural",action="store_true")
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--k",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",type=Path,default=Path("artifacts"))
    a=p.parse_args()
    if a.k<1 or a.epochs<1: p.error("k and epochs must be positive")
    if a.download:
        if a.dataset!="movielens": p.error("--download requires MovieLens")
        print("Downloading official MovieLens dataset:",download_movielens(a.data_dir))
    r,m=synthetic(a.seed) if a.dataset=="synthetic" else load_movielens(a.data_dir)
    report,engine=benchmark(r,m,Recommender,a.k,a.seed,a.neural,a.epochs,a.dataset)
    if a.dataset=="movielens":
        import hashlib
        report["dataset_sha256"]={name:hashlib.sha256((a.data_dir/name).read_bytes()).hexdigest() for name in ("ratings.csv","movies.csv")}
    a.out.mkdir(parents=True,exist_ok=True)
    name=a.dataset+("_neural" if a.neural else "")
    (a.out/(name+"_benchmark.json")).write_text(json.dumps(report,indent=2))
    df=pd.DataFrame(report["test_metrics"])
    df.to_csv(a.out/(name+"_metrics.csv"),index=False)
    plt.figure(figsize=(9,4.5))
    plt.bar(df.method,df.ndcg,color="#2563eb")
    plt.title(f"{a.dataset.upper()} — held-out NDCG@{a.k}")
    plt.ylabel("Mean NDCG"); plt.ylim(0,1); plt.xticks(rotation=20,ha="right"); plt.tight_layout()
    plt.savefig(a.out/(name+"_ndcg.png"),dpi=160); plt.close()
    print(json.dumps({k:v for k,v in report.items() if k!="test_metrics"},indent=2)); print(df.to_string(index=False))

if __name__=="__main__": main()
