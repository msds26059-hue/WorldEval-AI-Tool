"""Policy summaries and shared-task resampling, only for matched synthetic experiments."""
import warnings
import numpy as np
from scipy.stats import spearmanr, kendalltau
from .constants import SEED

def safe_correlation(a,b,kind='spearman'):
    if len(a)<3 or len(set(a))<2 or len(set(b))<2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        val=(spearmanr(a,b) if kind=='spearman' else kendalltau(a,b)).statistic
    return float(val) if np.isfinite(val) else None

def policy_summaries(rows):
    summaries=[]
    for policy in sorted({r['policy'] for r in rows}):
        rr=[r for r in rows if r['policy']==policy]
        successes=[r['task_success'] for r in rr if r['task_success'] is not None]
        ref=[r for r in rr if r['ade'] is not None]
        summaries.append(dict(policy=policy,episodes=len(rr),aggregation='Episode-weighted descriptive mean; may compare different tasks unless matched explicitly.',match_rate=float(np.mean([r['match'] for r in rr])),
                              learned_score=float(np.mean([r['learned_score'] for r in rr])),geometric_score=float(np.mean([r['geometric_score'] for r in rr])),
                              combined_score=float(np.mean([r['combined_score'] for r in rr])),coverage=float(np.mean([not r['abstained'] for r in rr])),
                              mean_ade=float(np.mean([r['ade'] for r in ref])) if ref else None,
                              mean_fde=float(np.mean([r['fde'] for r in ref])) if ref else None,
                              task_success_rate=float(np.mean(successes)) if successes else None,outcome_episodes=len(successes)))
    return sorted(summaries,key=lambda x:(-x['combined_score'],x['policy']))

def matched_task_rank_validation(rows,repeats=1000):
    policies=sorted({r['policy'] for r in rows})
    if len(policies)<3:
        return dict(available=False,reason='Need at least three policies and shared task IDs with independent outcomes.')
    tasks=sorted({r['task_id'] for r in rows if r['task_id'] is not None})
    if len(tasks)<5:
        return dict(available=False,reason='Need at least five matched tasks; missing task_id is not inferred from row order.')
    lookup={}
    for row in rows:
        key=(row['task_id'],row['policy'])
        if key in lookup:
            return dict(available=False,reason='Each policy/task pair must have exactly one episode for paired bootstrap.')
        lookup[key]=row
    if any((t,p) not in lookup or lookup[(t,p)]['task_success'] is None for t in tasks for p in policies):
        return dict(available=False,reason='Every policy must have a nonmissing independent outcome on every shared task.')
    keys=['geometric_score','learned_score','combined_score','match']
    outcome=np.asarray([[lookup[(t,p)]['task_success'] for p in policies] for t in tasks],dtype=float)
    scores={k:np.asarray([[lookup[(t,p)][k] for p in policies] for t in tasks],dtype=float) for k in keys}
    rng=np.random.default_rng(SEED+77)
    draws=rng.integers(0,len(tasks),size=(repeats,len(tasks)))
    result={}
    for k,matrix in scores.items():
        point=safe_correlation(matrix.mean(axis=0),outcome.mean(axis=0))
        bootstrap=[]
        for draw in draws:
            val=safe_correlation(matrix[draw].mean(axis=0),outcome[draw].mean(axis=0))
            if val is not None:
                bootstrap.append(val)
        result[k]=dict(spearman=point,kendall_tau=safe_correlation(matrix.mean(axis=0),outcome.mean(axis=0),'kendall'),
                       spearman_95_ci=np.quantile(bootstrap,[.025,.975]).tolist() if bootstrap else None,valid_bootstrap_samples=len(bootstrap))
    return dict(available=True,scope='Finite set of synthetic controllers on matched synthetic tasks; not real policy validation.',
                policies=len(policies),shared_tasks=len(tasks),bootstrap_repeats=repeats,resampling_unit='Shared task ID, keeping all policies paired',metrics=result)
