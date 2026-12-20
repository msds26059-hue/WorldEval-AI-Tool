"""Fit an evaluator without accessing test labels, then evaluate separately."""
from dataclasses import dataclass
import time
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from .constants import LABELS
from .feature_extraction import matrix
from .data_processing import parse_csv,dataset_summary
from .synthetic_data import generate_benchmark, split_integrity
from .action_classifier import fit_classifier
from .evaluation_metrics import geometry_parameters,geometric_score,classification_metrics,command_metric,confidence_curve
from .policy_evaluation import policy_summaries

@dataclass
class Evaluator:
    classifier: object
    geometry: dict
    weight: float
    threshold: float
    confidence_threshold: float
    selection: dict

def fit_evaluator(episodes=None,algorithm='random_forest'):
    if episodes is None:
        episodes=generate_benchmark()
    split_integrity(episodes)
    parts={name:[e for e in episodes if e.split==name] for name in ['train','calibration','validation']}
    if set(e.observed_action for e in parts['validation'])!=set(LABELS):
        raise ValueError('Validation requires all five observed-action classes.')
    bundle=fit_classifier(parts['train'],parts['calibration'],algorithm)
    params=geometry_parameters(parts['train'])
    val=parts['validation'];prob=bundle.probabilities(matrix(val))
    truth=np.asarray([int(e.command==e.observed_action) for e in val])
    if len(set(truth))!=2:
        raise ValueError('Validation needs both correct and incorrect command/observed-action pairs.')
    learned=np.asarray([prob[i,LABELS.index(e.command)] for i,e in enumerate(val)])
    geometric=np.asarray([geometric_score(e.points,e.command,params)[0] for e in val])
    candidates=[]
    for w in [0.,.25,.5,.75,1.]:
        score=w*geometric+(1-w)*learned
        candidates.append(dict(weight=w,binary_brier=float(np.mean((score-truth)**2))))
    best=min(candidates,key=lambda r:(r['binary_brier'],r['weight']))
    scores=best['weight']*geometric+(1-best['weight'])*learned
    threshold=max(np.linspace(.05,.95,19),key=lambda t:(balanced_accuracy_score(truth,scores>=t),-abs(t-.5)))
    maxprob=prob.max(axis=1);pred=np.asarray(LABELS)[prob.argmax(axis=1)];actual=np.asarray([e.observed_action for e in val])
    confidence_threshold=1.0
    achieved=False
    for t in np.linspace(0,1,101):
        mask=maxprob>=t
        if mask.sum()>=30 and np.mean(pred[mask]==actual[mask])>=.90:
            confidence_threshold=float(t);achieved=True;break
    selection=dict(weight_candidates=candidates,criterion='Minimize binary Brier on validation command correctness',
                   threshold_criterion='Maximize validation balanced accuracy; ties closest to 0.5',
                   confidence_goal='At least 90% validation selective accuracy with >=30 retained episodes; exploratory target, not a guarantee',
                   confidence_goal_achieved=achieved,validation_metrics=classification_metrics(actual,prob),
                   training_seconds=bundle.training_seconds,temperature=bundle.temperature)
    return Evaluator(bundle,params,best['weight'],float(threshold),confidence_threshold,selection)

def evaluate_episodes(episodes,evaluator,include_points=True):
    start=time.perf_counter()
    features=matrix(episodes)
    probabilities=evaluator.classifier.probabilities(features)
    rows=[]
    for i,e in enumerate(episodes):
        q=probabilities[i];predicted=LABELS[int(q.argmax())]
        geometric,speed,cosine,temporal=geometric_score(e.points,e.command,evaluator.geometry)
        learned=float(q[LABELS.index(e.command)])
        combined=evaluator.weight*geometric+(1-evaluator.weight)*learned
        relative=e.points-e.points[0]
        ref=e.reference-e.reference[0] if e.reference is not None else None
        errors=np.linalg.norm(relative-ref,axis=1) if ref is not None else None
        row=dict(policy=e.policy,episode=e.episode,command=e.command,predicted=predicted,match=int(predicted==e.command),
                 observed_action=e.observed_action,learned_score=learned,geometric_score=geometric,combined_score=float(combined),
                 classifier_confidence=float(q.max()),abstained=bool(q.max()<evaluator.confidence_threshold),
                 predicted_consistent=bool(combined>=evaluator.threshold),net_speed=speed,direction_cosine=cosine,
                 temporal_violation_rate=temporal,ade=float(errors.mean()) if errors is not None else None,
                 fde=float(errors[-1]) if errors is not None else None,task_id=e.task_id,task_success=e.task_success,scenario=e.scenario)
        if include_points:
            row.update(points=relative.tolist(),reference_points=ref.tolist() if ref is not None else None,
                       prefix_errors=errors.tolist() if errors is not None else None,probabilities={a:float(q[j]) for j,a in enumerate(LABELS)})
        rows.append(row)
    labelled=[i for i,e in enumerate(episodes) if e.observed_action is not None]
    labelled_metrics=None;command_metrics=None
    if labelled:
        labelled_metrics=classification_metrics([episodes[i].observed_action for i in labelled],probabilities[labelled])
        command_truth=[int(episodes[i].command==episodes[i].observed_action) for i in labelled]
        command_metrics=command_metric(command_truth,[rows[i]['combined_score'] for i in labelled],evaluator.threshold)
    return dict(name='WorldEval-TTDS: Action-Grounded Trajectory Audit',scope='2D fixed-command trajectory diagnostic; synthetic training only.',
                dataset=dataset_summary(episodes),episodes=rows,policies=policy_summaries(rows),
                total=len(rows),match_rate=float(np.mean([r['match'] for r in rows])),coverage=float(np.mean([not r['abstained'] for r in rows])),
                model=evaluator.classifier.algorithm,temperature=evaluator.classifier.temperature,mixture_weight=evaluator.weight,
                consistency_threshold=evaluator.threshold,confidence_threshold=evaluator.confidence_threshold,
                classification_metrics=labelled_metrics,command_metrics=command_metrics,
                runtime_seconds=float(time.perf_counter()-start),
                caveat='Classifier confidence is not tracker confidence. The combined score is not a calibrated probability or task-success estimate.')

def evaluate_csv(text,evaluator):
    return evaluate_episodes(parse_csv(text),evaluator)
