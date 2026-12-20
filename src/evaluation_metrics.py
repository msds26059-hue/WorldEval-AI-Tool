"""Explicitly scoped diagnostic metrics and group-aware uncertainty."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from .constants import LABELS, VECTORS, SEED

def expected_calibration_error(labels, probabilities, bins=10):
    target=np.asarray([LABELS.index(a) for a in labels])
    predicted=probabilities.argmax(axis=1)
    confidence=probabilities.max(axis=1)
    correct=predicted==target
    total=0.;rows=[]
    for i in range(bins):
        low=i/bins;high=(i+1)/bins
        mask=(confidence>=low)&((confidence<high) if i<bins-1 else (confidence<=high))
        if mask.any():
            acc=float(correct[mask].mean());conf=float(confidence[mask].mean());count=int(mask.sum())
            total+=count/len(target)*abs(acc-conf)
            rows.append(dict(lower=low,upper=high,count=count,accuracy=acc,confidence=conf))
    return float(total),rows

def classification_metrics(labels, probabilities):
    labels=np.asarray(labels)
    predicted=np.asarray(LABELS)[probabilities.argmax(axis=1)]
    target=np.asarray([LABELS.index(a) for a in labels])
    one_hot=np.eye(len(LABELS))[target]
    ece,bins=expected_calibration_error(labels,probabilities)
    return dict(n=int(len(labels)),accuracy=float(accuracy_score(labels,predicted)),balanced_accuracy=float(balanced_accuracy_score(labels,predicted)),
                macro_precision=float(precision_score(labels,predicted,average='macro',labels=LABELS,zero_division=0)),
                macro_recall=float(recall_score(labels,predicted,average='macro',labels=LABELS,zero_division=0)),
                macro_f1=float(f1_score(labels,predicted,average='macro',labels=LABELS,zero_division=0)),
                multiclass_brier=float(np.mean(np.sum((probabilities-one_hot)**2,axis=1))),
                log_loss=float(-np.mean(np.log(np.maximum(probabilities[np.arange(len(labels)),target],1e-12)))),
                ece_10_bins=ece,calibration_bins=bins,confusion_matrix=confusion_matrix(labels,predicted,labels=LABELS).tolist(),
                class_order=LABELS,classification_report=classification_report(labels,predicted,labels=LABELS,output_dict=True,zero_division=0))

def geometry_parameters(train):
    speeds=np.asarray([np.linalg.norm(e.points[-1]-e.points[0])/(len(e.points)-1) for e in train])
    staying=np.asarray([e.observed_action=='stay' for e in train])
    return dict(moving_scale=float(max(np.median(speeds[~staying]),1e-8)),stay_scale=float(max(np.quantile(speeds[staying],.95),1e-8)),
                direction_baseline_stay_threshold=float((np.median(speeds[staying])+np.median(speeds[~staying]))/2))

def geometric_score(points, command, parameters):
    velocity=(points[-1]-points[0])/(len(points)-1)
    speed=float(np.linalg.norm(velocity))
    if command=='stay':
        score=float(np.exp(-.5*(speed/parameters['stay_scale'])**2))
        cosine=None
        temporal=float(np.mean(np.linalg.norm(np.diff(points,axis=0),axis=1)>parameters['stay_scale']))
    else:
        cosine=float(np.dot(velocity,VECTORS[command])/max(speed,1e-12))
        score=max(0.,cosine)*min(1.,speed/parameters['moving_scale'])
        temporal=float(np.mean(np.diff(points,axis=0)@VECTORS[command]<0))
    return float(score),speed,cosine,temporal

def direction_predictions(episodes,parameters):
    predicted=[]
    for e in episodes:
        v=(e.points[-1]-e.points[0])/(len(e.points)-1)
        if np.linalg.norm(v)<parameters['direction_baseline_stay_threshold']:
            predicted.append('stay')
        elif abs(v[0])>=abs(v[1]):
            predicted.append('right' if v[0]>0 else 'left')
        else:
            predicted.append('up' if v[1]>0 else 'down')
    return predicted

def command_metric(labels,scores,threshold=.5):
    target=np.asarray(labels,dtype=int);scores=np.asarray(scores,dtype=float)
    pred=scores>=threshold
    prevalence=float(target.mean())
    return dict(n=len(target),positive_prevalence=prevalence,majority_class_accuracy=max(prevalence,1-prevalence),
                majority_class_balanced_accuracy=.5 if len(set(target))==2 else None,
                constant_prevalence_brier=float(prevalence*(1-prevalence)),binary_brier=float(np.mean((scores-target)**2)),
                auroc=float(roc_auc_score(target,scores)) if len(set(target))==2 else None,
                balanced_accuracy=float(balanced_accuracy_score(target,pred)) if len(set(target))==2 else None,
                accuracy=float(accuracy_score(target,pred)),threshold=float(threshold))

def group_bootstrap_classification(episodes, probabilities, repeats=1000,seed=SEED+33):
    """Resample whole scene groups; never treat trajectory frames as independent."""
    groups=sorted({e.group for e in episodes});target=np.asarray([LABELS.index(e.observed_action) for e in episodes])
    predictions=probabilities.argmax(axis=1)
    matrices=[]
    for group in groups:
        mask=np.asarray([e.group==group for e in episodes])
        matrices.append(confusion_matrix(target[mask],predictions[mask],labels=range(len(LABELS))))
    matrices=np.asarray(matrices)
    rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(repeats):
        cm=matrices[rng.integers(0,len(groups),len(groups))].sum(axis=0)
        tp=np.diag(cm);denom=cm.sum(axis=0)+cm.sum(axis=1)
        f1=np.divide(2*tp,denom,out=np.zeros(len(LABELS),dtype=float),where=denom>0).mean()
        samples.append([np.trace(cm)/cm.sum(),f1])
    arr=np.asarray(samples)
    return dict(method='Percentile bootstrap of whole scene groups',repeats=repeats,groups=len(groups),
                accuracy_95_ci=np.quantile(arr[:,0],[.025,.975]).tolist(),macro_f1_95_ci=np.quantile(arr[:,1],[.025,.975]).tolist())

def confidence_curve(labels, probabilities):
    pred=np.asarray(LABELS)[probabilities.argmax(axis=1)];target=np.asarray(labels);conf=probabilities.max(axis=1)
    rows=[]
    for threshold in [0.,.4,.5,.6,.7,.8,.9,.95]:
        mask=conf>=threshold
        rows.append(dict(threshold=threshold,coverage=float(mask.mean()),retained=int(mask.sum()),
                         selective_accuracy=float(np.mean(pred[mask]==target[mask])) if mask.any() else None))
    return rows
