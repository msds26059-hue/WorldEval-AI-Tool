"""Motion-only features: no command, policy, label, split, or outcome is used."""
import numpy as np

FEATURE_NAMES=['mean_dx','mean_dy','std_dx','std_dy','mean_step_length','net_speed','path_efficiency','std_step_length','mean_acceleration','turn_variation']

def motion_features(points):
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<5 or not np.isfinite(points).all():
        raise ValueError('Motion features require at least five finite 2D points.')
    delta=np.diff(points,axis=0)
    lengths=np.linalg.norm(delta,axis=1)
    net=float(np.linalg.norm(points[-1]-points[0]))
    acceleration=np.linalg.norm(np.diff(delta,axis=0),axis=1).mean()
    unit=delta / np.maximum(lengths[:,None],1e-10)
    turns=float(np.mean(1-np.sum(unit[:-1]*unit[1:],axis=1)))
    return np.r_[delta.mean(axis=0),delta.std(axis=0),lengths.mean(),net/(len(points)-1),net/max(lengths.sum(),1e-10),lengths.std(),acceleration,turns]

def matrix(episodes):
    return np.stack([motion_features(e.points) for e in episodes])
