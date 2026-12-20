"""Train-only fitting and calibration-only scalar temperature scaling."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from .constants import LABELS, SEED
from .feature_extraction import matrix

@dataclass
class ActionClassifier:
    algorithm: str
    estimator: object
    temperature: float
    training_seconds: float

    def probabilities(self, features, calibrated=True):
        raw=self.estimator.predict_proba(features)
        order=[list(self.estimator.classes_).index(a) for a in LABELS]
        raw=np.clip(raw[:,order],1e-12,1)
        raw=raw/raw.sum(axis=1,keepdims=True)
        if calibrated:
            return softmax(np.log(raw)/self.temperature,axis=1)
        return raw

    def predict(self,features):
        return np.asarray(LABELS)[self.probabilities(features).argmax(axis=1)]

def fit_classifier(train, calibration, algorithm='random_forest', feature_count=10):
    import time
    start=time.perf_counter()
    if algorithm=='random_forest':
        estimator=RandomForestClassifier(n_estimators=160,max_depth=12,min_samples_leaf=4,random_state=SEED,n_jobs=1)
    elif algorithm=='logistic_regression':
        estimator=make_pipeline(StandardScaler(),LogisticRegression(C=2.0,max_iter=1500,random_state=SEED))
    else:
        raise ValueError('Choose random_forest or logistic_regression.')
    if feature_count not in [6,10]:
        raise ValueError('Feature count must be six (original) or ten (extended).')
    if feature_count==6:
        estimator=make_pipeline(FunctionTransformer(lambda x:x[:,:6]),estimator)
    for name,episodes in [('training',train),('calibration',calibration)]:
        if len(episodes)<25 or set(e.observed_action for e in episodes)!=set(LABELS):
            raise ValueError(f'{name}: need all five observed-action classes and at least 25 episodes.')
    if {e.group for e in train}&{e.group for e in calibration}:
        raise ValueError('Training and calibration scene groups must be disjoint.')
    estimator.fit(matrix(train),[e.observed_action for e in train])
    bundle=ActionClassifier(algorithm,estimator,1.0,0.)
    raw=bundle.probabilities(matrix(calibration),calibrated=False)
    target=np.asarray([LABELS.index(e.observed_action) for e in calibration])
    def objective(log_temperature):
        q=softmax(np.log(raw)/np.exp(log_temperature),axis=1)
        return -float(np.mean(np.log(np.maximum(q[np.arange(len(target)),target],1e-12))))
    result=minimize_scalar(objective,bounds=(np.log(.25),np.log(4.)),method='bounded')
    if not result.success:
        raise RuntimeError('Temperature optimization failed.')
    bundle.temperature=float(np.exp(result.x))
    bundle.training_seconds=float(time.perf_counter()-start)
    return bundle
