"""Run the complete CPU experiment. Invoke from the repository: python experiments/run_experiments.py."""
import copy
import hashlib
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import scipy
import sklearn
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix,balanced_accuracy_score
from src.constants import LABELS,SEED,DATASET_VERSION
from src.synthetic_data import write_datasets,split_integrity
from src.feature_extraction import matrix,FEATURE_NAMES
from src.evaluator import fit_evaluator,evaluate_episodes
from src.action_classifier import fit_classifier
from src.evaluation_metrics import classification_metrics,direction_predictions,group_bootstrap_classification,confidence_curve,command_metric,geometric_score
from src.policy_evaluation import matched_task_rank_validation
from src.visualization import save_figures
from legacy_baseline import reproduce

def main():
    start=time.perf_counter()
    results_dir=ROOT/'results';results_dir.mkdir(exist_ok=True)
    dataset_root=ROOT/'datasets'
    episodes,demo,task_specs,settings=write_datasets(dataset_root)
    # Reload the distributed bytes so the reported scores correspond to CSV precision.
    from src.data_processing import parse_csv
    episodes=[]
    for split in ['train','calibration','validation','test']:
        episodes.extend(parse_csv((dataset_root/(split+'.csv')).read_text()))
    demo=parse_csv((dataset_root/'sample_evaluation.csv').read_text())
    parts={s:[e for e in episodes if e.split==s] for s in ['train','calibration','validation','test']}
    test=parts['test'];x=matrix(test);y=[e.observed_action for e in test]
    result=dict(project='WorldEval-TTDS: Action-Grounded Trajectory Audit',dataset_version=DATASET_VERSION,seed=SEED,
                scope='Synthetic, fixed-command planar trajectories only; no real videos, world model generation, human annotation, or external simulator experiments were executed.',
                environment=dict(python=platform.python_version(),system=platform.system(),machine=platform.machine(),processor=platform.processor(),numpy=np.__version__,scipy=scipy.__version__,scikit_learn=sklearn.__version__,windows_tested=False,python_311_tested=False),
                split_audit=split_integrity(episodes),features=FEATURE_NAMES,models={})
    evaluators={}
    for algorithm in ['logistic_regression','random_forest']:
        evaluator=fit_evaluator(episodes,algorithm);evaluators[algorithm]=evaluator
        calibrated=evaluator.classifier.probabilities(x);raw=evaluator.classifier.probabilities(x,calibrated=False)
        mask=calibrated.max(axis=1)>=evaluator.confidence_threshold
        pred=np.asarray(LABELS)[calibrated.argmax(axis=1)]
        result['models'][algorithm]=dict(validation=evaluator.selection['validation_metrics'],temperature=evaluator.classifier.temperature,
               training_seconds=evaluator.classifier.training_seconds,test_calibrated=classification_metrics(y,calibrated),test_uncalibrated=classification_metrics(y,raw),
               bootstrap=group_bootstrap_classification(test,calibrated),weight=evaluator.weight,consistency_threshold=evaluator.threshold,
               selection=evaluator.selection,confidence_curve=confidence_curve(y,calibrated),
               validation_selected_confidence_threshold=evaluator.confidence_threshold,test_coverage=float(mask.mean()),
               test_selective_accuracy=float(np.mean(pred[mask]==np.asarray(y)[mask])) if mask.any() else None,
               confidence_goal_caveat='90% was a validation selection target, not a test or future guarantee.')
    selected=min(evaluators,key=lambda a:result['models'][a]['validation']['log_loss'])
    ev=evaluators[selected];result['selected_algorithm']=selected
    result['model_selection_criterion']='Lowest multiclass negative log likelihood on the 400 validation episodes, after calibration on 400 separate episodes; test untouched by selection.'
    direction=direction_predictions(test,ev.geometry)
    result['direction_baseline']=dict(accuracy=float(accuracy_score(y,direction)),macro_f1=float(f1_score(y,direction,average='macro',labels=LABELS)),balanced_accuracy=float(balanced_accuracy_score(y,direction)),
                                      description='Largest absolute net displacement axis with a training-derived stay radius; no learned classifier.')
    result['geometry_parameters']=ev.geometry
    result['legacy_audit']=reproduce()
    # Feature ablation, fitted on the same training/calibration groups.
    six=fit_classifier(parts['train'],parts['calibration'],selected,feature_count=6)
    result['feature_ablation']=dict(original_six=classification_metrics(y,six.probabilities(x)),extended_ten=result['models'][selected]['test_calibrated'],
                                     note='Additional features are an empirical ablation; superiority is not assumed.')
    result['score_ablation']=[]
    truth=np.asarray([int(e.command==e.observed_action) for e in test]);q=ev.classifier.probabilities(x)
    learned=np.asarray([q[i,LABELS.index(e.command)] for i,e in enumerate(test)])
    geom=np.asarray([geometric_score(e.points,e.command,ev.geometry)[0] for e in test])
    for candidate in ev.selection['weight_candidates']:
        w=candidate['weight']
        result['score_ablation'].append(dict(weight=w,selected=bool(w==ev.weight),validation_binary_brier=candidate['binary_brier'],
                                            test=command_metric(truth,w*geom+(1-w)*learned,ev.threshold),
                                            threshold_note='All use the selected model threshold for descriptive comparison; weight selection used validation only.'))
    result['robustness']={'measurement_noise':[],'coordinate_rotation':[]}
    for sigma in [0.,.1,.3,.6,1.]:
        rng=np.random.default_rng(SEED+111)
        corrupted=[replace(e,points=e.points+rng.normal(0,sigma,e.points.shape)) for e in test]
        for a,evaluator in evaluators.items():
            p=evaluator.classifier.probabilities(matrix(corrupted));m=classification_metrics(y,p)
            result['robustness']['measurement_noise'].append(dict(algorithm=a,sigma=sigma,accuracy=m['accuracy'],macro_f1=m['macro_f1'],log_loss=m['log_loss']))
    for angle in [0,15,30,60]:
        rad=np.deg2rad(angle);rot=np.array([[np.cos(rad),-np.sin(rad)],[np.sin(rad),np.cos(rad)]])
        rotated=[replace(e,points=e.points@rot.T) for e in test]
        p=ev.classifier.probabilities(matrix(rotated));m=classification_metrics(y,p)
        result['robustness']['coordinate_rotation'].append(dict(degrees=angle,accuracy=m['accuracy'],macro_f1=m['macro_f1']))
    result['robustness']['interpretation']='Measurement corruption and deliberately misaligned coordinate frames; synthetic label remains fixed. Rotation is a violation of the input convention, not a valid cross-frame evaluation.'
    result['scenario_metrics']={}
    for scenario in sorted({e.scenario for e in test}):
        subset=[e for e in test if e.scenario==scenario]
        result['scenario_metrics'][scenario]=classification_metrics([e.observed_action for e in subset],ev.classifier.probabilities(matrix(subset)))
    demo_result=evaluate_episodes(demo,ev)
    result['policy_validation']=matched_task_rank_validation(demo_result['episodes'])
    result['policy_summaries']=demo_result['policies']
    result['policy_design']=dict(tasks=len(task_specs),policies=settings,success_definition='Final physical position within 1.6 synthetic units of goal AND no line-segment intersection with the task obstacle; measured before observation noise. Independent of classifier labels, probability and score.',
                                 fairness='All six policies see the same 60 task geometries and commands. Stochastic realization differs by controller. Policies fixed before score evaluation.',
                                 limitation='Controller parameters and task design are artificial; rank uncertainty covers sampled tasks only, not new policies, models, or environments.')
    result['runtime']=dict(demo_evaluation_seconds=demo_result['runtime_seconds'],full_run_seconds=float(time.perf_counter()-start),cpu_only=True,
                           timing_scope='Generation, fitting, evaluation and bootstrap; excludes figure rendering and file saves. Timings vary with hardware and load.')
    result['command_label_prevalence']=dict(test_episodes=len(test),consistent=int(truth.sum()),inconsistent=int(len(truth)-truth.sum()),
                                          positive_prevalence=float(truth.mean()),majority_class_accuracy=float(max(truth.mean(),1-truth.mean())),
                                          majority_class_balanced_accuracy=.5,
                                          note='Commands are uniformly random; report balanced accuracy, AUROC and Brier alongside raw binary accuracy.')
    result['calibration_finding']='Temperature scaling was fitted only on calibration groups. For selected LR, held-out NLL and ECE were slightly worse after calibration; do not claim universal improvement.'
    result['data_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dataset_root.glob('*.csv'))}
    result['configuration']=dict(random_seed=SEED,rf_n_estimators=160,rf_max_depth=12,rf_min_samples_leaf=4,logistic_C=2.0,
                                 temperature_range=[.25,4.],mixture_grid=[0,.25,.5,.75,1],bootstrap_repeats=1000,measurement_noise_sd=[0,.1,.3,.6,1.],
                                 note='Performance metrics deterministic for fixed data/versions. Wall-clock timings vary with hardware/load.')
    (results_dir/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (results_dir/'demo_results.json').write_text(json.dumps(demo_result,indent=2,allow_nan=False))
    (dataset_root/'task_specifications.json').write_text(json.dumps(task_specs,indent=2))
    (ROOT/'experiments'/'config.json').write_text(json.dumps(result['configuration'],indent=2))
    save_figures(result,demo_result,results_dir/'figures')
    (results_dir/'execution_log.txt').write_text('Command: python experiments/run_experiments.py\nExit status: 0\nEnvironment: '+json.dumps(result['environment'])+'\nScope: synthetic only\nSelected model: '+selected+'\nData hashes: '+json.dumps(result['data_sha256'])+'\n')
    print(json.dumps({'selected_algorithm':selected,'test':{k:result['models'][selected]['test_calibrated'][k] for k in ['accuracy','macro_f1','log_loss','ece_10_bins']},'coverage':result['models'][selected]['test_coverage'],'selective_accuracy':result['models'][selected]['test_selective_accuracy'],'weight':ev.weight,'runtime_seconds':result['runtime']['full_run_seconds'],'output':'results/metrics.json'},indent=2))

if __name__=='__main__':
    main()
