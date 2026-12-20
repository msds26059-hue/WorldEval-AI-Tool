"""Publication-friendly plots made from executed experiment results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEAL='#007f86';NAVY='#19384c';ORANGE='#ce782b';GREY='#63788a'

def save_figures(result, demo_result, destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','figure.dpi':130})
    def finish(fig,name):
        fig.savefig(destination/(name+'.pdf'))
        fig.savefig(destination/(name+'.png'),dpi=220)
        plt.close(fig)
    names=['Direction rule','Logistic regression','Random forest']
    metrics=[result['direction_baseline'],result['models']['logistic_regression']['test_calibrated'],result['models']['random_forest']['test_calibrated']]
    fig,ax=plt.subplots(figsize=(6.6,3.4));x=np.arange(3)
    ax.bar(x-.17,[m['accuracy'] for m in metrics],.32,label='Accuracy',color=TEAL)
    ax.bar(x+.17,[m['macro_f1'] for m in metrics],.32,label='Macro F1',color=NAVY)
    ax.set(xticks=x,xticklabels=names,ylim=(0,1),ylabel='Held-out synthetic performance',title='Action recognition on 600 unseen episodes')
    ax.legend(loc='lower right');ax.grid(axis='y',alpha=.15);finish(fig,'model_comparison')
    selected=result['selected_algorithm'];m=result['models'][selected]['test_calibrated']
    fig,ax=plt.subplots(figsize=(5,4));cm=np.asarray(m['confusion_matrix']);im=ax.imshow(cm,cmap='Blues')
    for i in range(5):
        for j in range(5):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()*.6 else NAVY)
    ax.set(xticks=range(5),yticks=range(5),xticklabels=m['class_order'],yticklabels=m['class_order'],xlabel='Predicted observed action',ylabel='Latent generating action',title='Selected classifier: confusion matrix')
    fig.colorbar(im,ax=ax,shrink=.8,label='Episodes');finish(fig,'confusion_matrix')
    fig,ax=plt.subplots(figsize=(6.2,3.4));r=result['robustness']['measurement_noise']
    for name,color in [('logistic_regression',TEAL),('random_forest',ORANGE)]:
        rr=[v for v in r if v['algorithm']==name]
        ax.plot([v['sigma'] for v in rr],[v['accuracy'] for v in rr],marker='o',label=name.replace('_',' ').title(),color=color)
    ax.set(xlabel='Additional coordinate noise SD (synthetic units)',ylabel='Accuracy',ylim=(0,1),title='Sensitivity to measurement corruption');ax.legend();ax.grid(alpha=.2);finish(fig,'robustness')
    fig,ax=plt.subplots(figsize=(5.4,3.7));ax.plot([0,1],[0,1],'--',color=GREY,label='Ideal')
    for cal,color in [('test_uncalibrated',ORANGE),('test_calibrated',TEAL)]:
        rows=result['models'][selected][cal]['calibration_bins']
        ax.plot([b['confidence'] for b in rows],[b['accuracy'] for b in rows],marker='o',label=cal.replace('test_','').title(),color=color)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean top-class probability (bin)',ylabel='Observed action accuracy (bin)',title='Reliability on held-out synthetic groups');ax.legend();ax.grid(alpha=.15);finish(fig,'calibration')
    pol=demo_result['policies'];fig,ax=plt.subplots(figsize=(6.8,3.6));x=np.arange(len(pol))
    ax.bar(x-.18,[p['combined_score'] for p in pol],.34,color=TEAL,label='Selected action score')
    ax.bar(x+.18,[p['task_success_rate'] for p in pol],.34,color=ORANGE,label='Independent task success')
    ax.set(xticks=x,xticklabels=[p['policy'] for p in pol],ylim=(0,1),ylabel='Mean over 60 matched tasks',title='Action consistency and task success can disagree')
    ax.legend(loc='upper right',fontsize=9);ax.grid(axis='y',alpha=.15);finish(fig,'policy_comparison')
    # A shared obstacle task shows why goal/outcome information must remain separate.
    candidates=[r['task_id'] for r in demo_result['episodes'] if r['policy']=='Careful' and r['scenario']=='obstacle' and r['task_success']==1]
    tid=candidates[0] if candidates else demo_result['episodes'][0]['task_id']
    spec_path=destination.parents[1]/'datasets'/'task_specifications.json'
    specifications=json.loads(spec_path.read_text()) if spec_path.exists() else []
    task_spec=next((s for s in specifications if s['task_id']==tid),None)
    fig,axes=plt.subplots(1,3,figsize=(9.0,3.0),sharex=True,sharey=True)
    chosen=[next(r for r in demo_result['episodes'] if r['policy']==p and r['task_id']==tid) for p in ['Careful','Direct','Fast']]
    all_points=np.concatenate([np.asarray(r['points']) for r in chosen]+[np.asarray(chosen[0]['reference_points'])])
    lo=all_points.min(axis=0);hi=all_points.max(axis=0);center=(lo+hi)/2;span=max(hi-lo)*1.15
    for ax,p in zip(axes,['Careful','Direct','Fast']):
        r=next(r for r in demo_result['episodes'] if r['policy']==p and r['task_id']==tid)
        pts=np.asarray(r['points']);ref=np.asarray(r['reference_points'])
        ax.plot(ref[:,0],ref[:,1],'--',color=GREY,label='Reference')
        ax.plot(pts[:,0],pts[:,1],color=TEAL,label='Observed')
        ax.scatter([pts[0,0]],[pts[0,1]],color=NAVY,s=20)
        ax.scatter([ref[-1,0]],[ref[-1,1]],color=ORANGE,marker='*',s=90)
        if task_spec and task_spec['obstacle_radius']>0:
            ax.add_patch(plt.Circle(task_spec['obstacle_center'],task_spec['obstacle_radius'],color=ORANGE,alpha=.22,label='Obstacle'))
        ax.set_title(f"{p}: success {r['task_success']}\nscore {r['combined_score']:.2f}",fontsize=10)
        ax.set_xlabel('x (relative units)');ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.15)
        ax.set_xlim(center[0]-span/2,center[0]+span/2);ax.set_ylim(center[1]-span/2,center[1]+span/2)
    axes[0].set_ylabel('y (relative units)');axes[0].legend(fontsize=8);finish(fig,'trajectory_examples')
    fig,ax=plt.subplots(figsize=(6,3.3));rows=result['score_ablation']
    ax.plot([v['weight'] for v in rows],[v['validation_binary_brier'] for v in rows],marker='o',color=TEAL,label='Validation')
    ax.plot([v['weight'] for v in rows],[v['test']['binary_brier'] for v in rows],marker='s',color=ORANGE,label='Test')
    ax.set(xlabel='Geometric weight w in A = wG + (1−w)L',ylabel='Binary Brier score (lower is better)',title='Transparent ablation: geometry did not improve this test')
    ax.legend();ax.grid(alpha=.2);finish(fig,'score_ablation')
