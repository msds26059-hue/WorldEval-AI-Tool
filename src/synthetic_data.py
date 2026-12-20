"""Reproducible synthetic data. These are NOT generated world-model videos."""
import hashlib
from pathlib import Path
import numpy as np
from .constants import LABELS, VECTORS, SEED, DATASET_VERSION
from .data_processing import Episode, episodes_csv

SPLIT_GROUPS={'train':120,'calibration':40,'validation':40,'test':60}

def generate_benchmark(seed=SEED):
    rng=np.random.default_rng(seed)
    episodes=[]
    for split, n_groups in SPLIT_GROUPS.items():
        for g in range(n_groups):
            group=f'{split}-scene-{g:03d}'
            group_drift=rng.normal(0,.035,2)
            group_rotation=rng.normal(0,np.deg2rad(10))
            measurement_sigma=rng.uniform(.025,.23)
            for j in range(10):
                action=LABELS[j%5]
                command=str(rng.choice(LABELS))  # labels are intentionally not commands
                n=int(rng.integers(18,34))
                ambiguous=rng.random()<.20
                if action=='stay':
                    speed=rng.uniform(.015,.12) if not ambiguous else rng.uniform(.12,.22)
                    angle=rng.uniform(-np.pi,np.pi)
                else:
                    speed=rng.uniform(.22,.85) if not ambiguous else rng.uniform(.035,.17)
                    u=VECTORS[action]
                    angle=np.arctan2(u[1],u[0])+group_rotation+rng.normal(0,np.deg2rad(14 if not ambiguous else 38))
                mean=np.array([np.cos(angle),np.sin(angle)])*speed
                noise=np.zeros((n-1,2))
                sigma=rng.uniform(.055,.17)
                for t in range(1,n-1):
                    noise[t]=.62*noise[t-1]+rng.normal(0,sigma,2)
                variation=(1+.18*np.sin(np.linspace(0,2*np.pi,n-1)+rng.uniform(0,6.28)))[:,None]
                increments=mean*variation+noise+group_drift
                start=rng.uniform(-10,10,2)
                points=np.vstack([np.zeros(2),np.cumsum(increments,axis=0)])+start
                points+=rng.normal(0,measurement_sigma,points.shape)
                episodes.append(Episode('benchmark',f'{group}-e{j:02d}',command,points,observed_action=action,
                                        group=group,split=split,scenario='low_signal' if ambiguous else 'nominal'))
    return episodes

def _collides(points,center,radius):
    a=points[:-1];d=points[1:]-a
    t=np.clip(np.sum((center-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0,1)
    distances=np.linalg.norm(a+t[:,None]*d-center,axis=1)
    return bool(np.any(distances<=radius))

def generate_policy_tasks(seed=SEED+901, tasks=60):
    """Six fixed synthetic controllers on the same tasks. Outcome is independent geometry."""
    settings={
        'Careful':dict(obey=.95,speed=1.,noise=.09,detour=2.7),
        'Direct':dict(obey=.98,speed=1.,noise=.08,detour=0.),
        'Noisy':dict(obey=.90,speed=1.,noise=.32,detour=2.7),
        'Hesitant':dict(obey=.97,speed=.42,noise=.06,detour=2.),
        'Fast':dict(obey=.94,speed=1.65,noise=.10,detour=2.7),
        'Confused':dict(obey=.55,speed=1.,noise=.13,detour=0.),
    }
    base_rng=np.random.default_rng(seed)
    episodes=[]; task_specs=[]
    for t in range(tasks):
        task_id=f'task-{t:03d}'
        command=LABELS[t%5]
        n=25;u=VECTORS[command];perp=np.array([-u[1],u[0]])
        distance=float(base_rng.uniform(7.5,11.5)) if command!='stay' else 0.
        obstacle=bool(base_rng.random()<.40 and command!='stay')
        center=u*distance*.5 if obstacle else np.array([100.,100.])
        radius=1.15 if obstacle else 0.
        goal=u*distance
        progress=np.linspace(0,1,n)
        reference=progress[:,None]*goal+perp*np.sin(np.pi*progress)[:,None]*(2.7 if obstacle else 0.)
        task_specs.append(dict(task_id=task_id,command=command,goal=goal.tolist(),goal_radius=1.6,obstacle_center=center.tolist(),obstacle_radius=radius))
        for k,(policy,cfg) in enumerate(settings.items()):
            rng=np.random.default_rng(seed+10000+101*t+7919*k)
            executed=command if rng.random()<cfg['obey'] else str(rng.choice([a for a in LABELS if a!=command]))
            actual_u=VECTORS[executed]
            actual_distance=distance if executed!='stay' and command!='stay' else (8. if executed!='stay' else 0.)
            desired=progress[:,None]*actual_u*actual_distance*cfg['speed']
            if obstacle and executed==command:
                desired+=perp*np.sin(np.pi*progress)[:,None]*cfg['detour']
            increments=np.diff(desired,axis=0)+rng.normal(0,cfg['noise'],(n-1,2))
            physical=np.vstack([np.zeros(2),np.cumsum(increments,axis=0)])
            reached=bool(np.linalg.norm(physical[-1]-goal)<=1.6)
            collision=_collides(physical,center,radius) if obstacle else False
            success=int(reached and not collision)
            observed=physical+rng.normal(0,.06,physical.shape)
            scenario='obstacle' if obstacle else 'open'
            episodes.append(Episode(policy,f'{task_id}-{policy.lower()}',command,observed,reference,
                                    observed_action=executed,task_id=task_id,task_success=success,scenario=scenario))
    return episodes,task_specs,settings

def split_integrity(episodes):
    groups={s:set() for s in SPLIT_GROUPS}
    hashes={s:set() for s in SPLIT_GROUPS}
    for e in episodes:
        groups[e.split].add(e.group)
        # Relative coordinates remove arbitrary origin when looking for copies.
        digest=hashlib.sha256(np.round(e.points-e.points[0],7).tobytes()).hexdigest()
        hashes[e.split].add(digest)
    overlap=[]
    names=list(SPLIT_GROUPS)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            if groups[a]&groups[b] or hashes[a]&hashes[b]:
                overlap.append([a,b])
    if overlap:
        raise ValueError('Cross-split group or trajectory duplication detected.')
    return dict(group_counts={s:len(groups[s]) for s in groups},episode_counts={s:sum(e.split==s for e in episodes) for s in groups},
                cross_split_group_overlap=0,cross_split_trajectory_hash_overlap=0,version=DATASET_VERSION,
                identity_hash='SHA256 of rounded, origin-relative coordinates',seed=SEED)

def write_datasets(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    episodes=generate_benchmark()
    for split in SPLIT_GROUPS:
        (root/f'{split}.csv').write_text(episodes_csv([e for e in episodes if e.split==split],training=True),encoding='utf-8')
    demo,specs,settings=generate_policy_tasks()
    (root/'sample_evaluation.csv').write_text(episodes_csv(demo,evaluation=True),encoding='utf-8')
    return episodes,demo,specs,settings
