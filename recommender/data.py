"""Data loading, validation, deterministic synthetic fixture and chronological split."""
from pathlib import Path
import hashlib
import io
import json
import urllib.request
import zipfile
import numpy as np
import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
REQUIRED = {"userId", "movieId", "rating", "timestamp"}

def download_movielens(root: Path):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        raw = response.read(20_000_000)
    sha = hashlib.sha256(raw).hexdigest()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for filename in ("ratings.csv", "movies.csv", "README.txt"):
            member = "ml-latest-small/" + filename
            (root / filename).write_bytes(archive.read(member))
    (root / "source.json").write_text(json.dumps({"source": URL, "sha256": sha}, indent=2))
    return sha

def validate(ratings, movies):
    if not REQUIRED.issubset(ratings.columns) or not {"movieId","title","genres"}.issubset(movies.columns):
        raise ValueError("Expected MovieLens columns")
    r = ratings[list(sorted(REQUIRED))].copy()
    m = movies[["movieId","title","genres"]].copy()
    if r.isna().any().any() or m.isna().any().any():
        raise ValueError("Missing data in required columns")
    if m.movieId.duplicated().any() or r.duplicated(["userId","movieId"]).any():
        raise ValueError("Duplicate movie IDs or rating pairs")
    for col in ["userId","movieId","rating","timestamp"]:
        r[col] = pd.to_numeric(r[col], errors="raise")
    m.movieId = pd.to_numeric(m.movieId, errors="raise")
    for col in ["userId","movieId","timestamp"]:
        if not np.isfinite(r[col]).all() or (r[col] % 1 != 0).any():
            raise ValueError(f"Invalid integer field {col}")
        r[col] = r[col].astype("int64")
    if not np.isfinite(m.movieId).all() or (m.movieId % 1 != 0).any():
        raise ValueError("Invalid movieId")
    m.movieId = m.movieId.astype("int64")
    if not r.rating.between(.5,5).all() or not np.isfinite(r.rating).all():
        raise ValueError("Rating outside range [0.5,5]")
    if not r.movieId.isin(m.movieId).all():
        raise ValueError("Unknown movies in ratings")
    return r.sort_values(["userId","timestamp","movieId"]).reset_index(drop=True), m.sort_values("movieId").reset_index(drop=True)

def load_movielens(root):
    root=Path(root)
    if not (root/"ratings.csv").exists() or not (root/"movies.csv").exists():
        raise FileNotFoundError("MovieLens files missing. Run: python benchmark.py --download")
    return validate(pd.read_csv(root/"ratings.csv"), pd.read_csv(root/"movies.csv"))

def synthetic(seed=42, users=90, items=220, interactions=35):
    """Artificial taste clusters: only for smoke tests/demo, NOT MovieLens evidence."""
    if not 6 <= interactions <= items:
        raise ValueError("Need 6 <= interactions <= items")
    rng=np.random.default_rng(seed)
    genres=["Action","Comedy","Drama","Sci-Fi","Thriller","Romance"]
    item_g=rng.integers(0,len(genres),items)
    movies=pd.DataFrame({"movieId":np.arange(1,items+1),"title":[f"Synthetic film {i:03}" for i in range(1,items+1)],"genres":[genres[g] for g in item_g]})
    rows=[]
    for u in range(1,users+1):
        taste=rng.choice(len(genres),2,replace=False)
        favorite=np.isin(item_g,taste)
        prob=np.where(favorite,4.,1.); prob/=prob.sum()
        chosen=rng.choice(items,interactions,replace=False,p=prob)
        for step,j in enumerate(chosen):
            rating=np.clip(np.round((4.3 if favorite[j] else 2.5)+rng.normal(0,.7))*2/2,1,5)
            rows.append((u,j+1,float(rating),1_600_000_000+step*86400+u))
    return validate(pd.DataFrame(rows,columns=["userId","movieId","rating","timestamp"]), movies)

def chronological_split(ratings, validation_fraction=.2, test_fraction=.2):
    """Per-user temporal split. Each user's train precedes validation/test."""
    if not (0 < validation_fraction < .5 and 0 < test_fraction < .5 and validation_fraction+test_fraction<.8):
        raise ValueError("Invalid split fractions")
    train=[]; val=[]; test=[]
    for _, group in ratings.sort_values(["timestamp","movieId"]).groupby("userId",sort=True):
        n=len(group)
        if n<5:
            train.append(group)
            continue
        v=max(1,int(n*validation_fraction)); t=max(1,int(n*test_fraction))
        train.append(group.iloc[:n-v-t]); val.append(group.iloc[n-v-t:n-t]); test.append(group.iloc[n-t:])
    empty=ratings.iloc[:0]
    return tuple(pd.concat(x,ignore_index=True) if x else empty.copy() for x in (train,val,test))
