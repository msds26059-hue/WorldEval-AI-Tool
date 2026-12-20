"""Reproduction of the earlier supplied six-feature synthetic benchmark.

Adapted from the user's original WorldEval/evaluator.py. This is intentionally
unchanged in its generation and learning settings so the 100% claim is audited.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from src.constants import LABELS,VECTORS

def features(points):
    d=np.diff(points,axis=0)
    return np.r_[d.mean(axis=0),d.std(axis=0),np.linalg.norm(d,axis=1).mean(),np.linalg.norm(points[-1]-points[0])/(len(points)-1)]

def legacy_set(seed,per_class):
    rng=np.random.default_rng(seed);x=[];y=[]
    for action in LABELS:
        for _ in range(per_class):
            n=int(rng.integers(10,31))
            velocity=VECTORS[action]*rng.uniform(.4,1.3)
            increments=velocity+rng.normal(0,.15,(n-1,2))
            points=np.vstack([np.zeros(2),np.cumsum(increments,axis=0)])+rng.uniform(-10,10,2)
            x.append(features(points));y.append(action)
    return np.asarray(x),np.asarray(y)

def reproduce():
    x,y=legacy_set(42,160);xt,yt=legacy_set(101,60)
    model=RandomForestClassifier(n_estimators=80,random_state=42,min_samples_leaf=2,n_jobs=1).fit(x,y)
    pred=model.predict(xt)
    return dict(train_episodes=len(y),test_episodes=len(yt),accuracy=float(accuracy_score(yt,pred)),macro_f1=float(f1_score(yt,pred,average='macro')),
                exact_duplicate_feature_rows_across_splits=len(set(map(tuple,x))&set(map(tuple,xt))),
                commands_in_feature_matrix=False,interpretation='Independent seeds, no observed command leakage; highly separable cardinal-motion generator. Not real-world accuracy or a fair same-data comparison with v2.')
