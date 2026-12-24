import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from recommender.data import synthetic,load_movielens,chronological_split
from recommender.models import Recommender
from recommender.evaluation import benchmark

st.set_page_config(page_title="MovieLens Recommendation Lab",layout="wide",page_icon="🎬")
st.title("Recommendation Lab")
st.caption("Explore personalized movie rankings and compare offline evaluation metrics.")
with st.sidebar:
    dataset=st.radio("Dataset",["MovieLens","Synthetic demo"],index=0 if Path("data/ml-latest-small/ratings.csv").exists() else 1)
    k=st.slider("Top K",5,30,10)
    neural=st.checkbox("Include PyTorch neural CF",value=False)
    st.caption("MovieLens is a real dataset. Synthetic demo uses generated ratings only.")
@st.cache_data(show_spinner=False)
def data(use_demo):
    return synthetic() if use_demo else load_movielens("data/ml-latest-small")
@st.cache_resource(show_spinner="Training models and selecting blend on validation data…")
def fitted(dataset,k,neural):
    r,m=data(dataset=="Synthetic demo")
    return benchmark(r,m,Recommender,k=k,use_neural=neural,source="synthetic" if dataset=="Synthetic demo" else "movielens")
try:
    r,m=data(dataset=="Synthetic demo")
    report,engine=fitted(dataset,k,neural)
except (FileNotFoundError,ImportError,ValueError) as exc:
    st.error(str(exc)); st.info("Download MovieLens with python benchmark.py --download. For neural CF install requirements-neural.txt."); st.stop()
if dataset=="Synthetic demo": st.warning("Synthetic smoke-test data. Metrics are not MovieLens results.")
a,b,c,d=st.columns(4); a.metric("Ratings",f"{len(r):,}");b.metric("Movies",f"{len(m):,}");c.metric("Users",f"{r.userId.nunique():,}");d.metric("Test users",report["test_users"])
tab1,tab2,tab3=st.tabs(["Recommendations","Model benchmark","Dataset exploration"])
with tab1:
    controls,output=st.columns([1,3])
    with controls:
        user=st.selectbox("User",engine.user_ids)
        method=st.selectbox("Model",engine.models+["hybrid"],index=len(engine.models))
        manual=st.checkbox("Customize blend",disabled=method!="hybrid")
        weights=report["weights"]
        if manual and method=="hybrid":
            weights={name:st.slider(name,0.,1.,float(weights.get(name,0.)),.05) for name in engine.models}
            if sum(weights.values())==0: st.warning("At least one weight is required");st.stop()
        st.caption("Recommendations exclude every movie already rated in the fitted data.")
    with output:
        rec=engine.recommend(user,method,k,weights)
        st.subheader("Recommended for user "+str(user))
        st.dataframe(rec[["title","genres","score"]],hide_index=True,use_container_width=True,column_config={"score":st.column_config.ProgressColumn("Relative score",min_value=0,max_value=1,format="%.3f")})
        st.subheader("Rated history (training + validation)")
        hist=engine.train[engine.train.userId==user].merge(m,on="movieId").sort_values("timestamp",ascending=False)
        st.dataframe(hist[["title","genres","rating"]],hide_index=True,use_container_width=True)
with tab2:
    st.caption(report["protocol"])
    st.info("Benchmark weights are fixed by validation results; interactive weights never change the held-out reported results.")
    df=pd.DataFrame(report["test_metrics"]).set_index("method")
    metric=st.selectbox("Compare metric",["ndcg","recall","precision","mrr","hit_rate","coverage"])
    st.bar_chart(df[metric])
    st.dataframe(df.style.format(precision=4),use_container_width=True)
    st.write("Validation-selected blend",report["weights"])
    if report["ablations"]: st.subheader("Ablation results"); st.dataframe(pd.DataFrame(report["ablations"]),hide_index=True)
    else: st.caption("No leave-one-model-out result because validation selected a single model.")
    st.download_button("Download report",json.dumps(report,indent=2),"benchmark.json","application/json")
with tab3:
    left,right=st.columns(2)
    with left:
        fig,ax=plt.subplots(); sns.countplot(data=r,x="rating",ax=ax,color="#2563eb"); ax.set_title("Rating distribution"); st.pyplot(fig); plt.close(fig)
    with right:
        genre=m.genres.str.split("|").explode().value_counts().head(12)
        st.subheader("Most common genres"); st.bar_chart(genre)
    st.subheader("Interactions per user")
    stats=r.groupby("userId").rating.agg(["count","mean"]).describe()
    st.dataframe(stats,use_container_width=True)
