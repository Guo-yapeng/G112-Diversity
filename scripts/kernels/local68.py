# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from scipy.special import expit
from scipy.special import logit
from . import v2_metrics as met
import numpy as np
from .probe55 import ov as ov
from .core49 import sort as sort
RARE=(7, 11)
def summarize(q,i,j,z,route,tag,kind):
    ok,scene,cc,center,edge,err,tex,seen,shift,over,score,y,shuffle=z[:,:,:13].transpose(2,0,1);s=q[i,j,5];c=q[i,j,0].astype(int);geo=ok*ramp(over,.24,.65)*ramp(score,.035,.25)*ramp(scene,.56,.84)
    sim=.37*cc+.26*center+.37*edge;visual=ramp(sim,.29,.79)*ramp(center,.025,.52)*ramp(tex,3,14)*np.exp(-.44*err);w=geo*visual
    duplicate=np.zeros(len(i),bool)
    for k in np.unique(i):
        m=np.flatnonzero(i==k);idx=j[m];duplicate[m]=((ov(q[k,idx],q[k])>.55)&(np.arange(100)<idx[:,None])).any(1)
    prior=(~duplicate)*ramp(1.-s,.085,.50)*ramp(s,.008 if route else .05,.05 if route else .15);common=~np.isin(c,RARE)
    def combine(aff,target):
        def strength(sup):
            best=sup.max(1);return best+.20*(1-best)*np.minimum(1,sup.sum(1)-best)
        up=strength(aff*np.maximum(target,0));dn=strength(aff*np.maximum(-target,0));return (1.5*up-1.6*dn)*prior*(.53 if route else 1.)
    raw=combine(w,y);main=raw*common;teacher=ramp(score,.22,.78)-ramp(.27-score,.08,.25);wrong_role=combine(w,shuffle)*common
    zbad=z[:,:,13:];bad=ok*ramp(zbad[:,:,0],.24,.65)*ramp(zbad[:,:,1],.035,.25)*ramp(scene,.56,.84)*visual
    deltas=dict(neighbor=main,allclass=raw,confirm=main.clip(min=0),refute=main.clip(max=0),teacher=combine(w,teacher)*common,wrong=wrong_role,geometric=combine(geo,y)*common,wrong_reference=combine(bad,zbad[:,:,2])*common,weak=.50*main)
    # Coverage is conditioned on a predicted hypothesis, not ground truth, even on held-out folds.
    active=np.zeros(len(q),bool);active[np.unique(i)]=True;cov=[];flags=[]
    for name,flag in [('region',((ok>0)&(visual>=.42)).any(1)),('same',((over>=.40)&(score>=.10)&(ok>0)).any(1)),('stable',(w>=.16).any(1)),('foreground',((w>=.16)&(y>0)).any(1)),('background',((w>=.16)&(y<0)).any(1))]:
        mask=np.zeros(q.shape[:2],bool);mask[i,j]=flag;flags.append((name,mask))
    scale=np.sqrt((q[:,:,3]*1536)*(q[:,:,4]*864));masks=dict(all=np.ones(q.shape[:2],bool),small=scale<32,medium=(scale>=32)&(scale<96),large=scale>=96)
    for k,label in enumerate(met.CLASSES):masks[label]=q[:,:,0]==k
    for threshold in ([.12,.30] if route else [.25,.50]):
        for group,m in masks.items():
            mask=m&(q[:,:,5]>=threshold);n=int(mask.sum());cov.append(dict(split=tag,variant=kind,threshold=threshold,group=group,rows=n,images=int(mask.any(1).sum()),retrieved=int(mask[active].sum()),**{k:int((v&mask).sum()) for k,v in flags}))
    arms=dict(base=q)
    for name,d in deltas.items():
        r=q.copy();m=d!=0;r[i[m],j[m],5]=expit(logit(s[m].clip(1e-7,1-1.e-7))+d[m]);assert np.array_equal(r[:,:,:5],q[:,:,:5]);arms[name]=sort(r)
        if name!='allclass':assert np.array_equal(arms[name][np.isin(arms[name][:,:,0],RARE)],q[np.isin(q[:,:,0],RARE)])
    stat=dict(up=int((main>0).sum()),down=int((main<0).sum()),material=int((abs(main)>.1).sum()),with_templates=int((w>0).any(1).sum()));return arms,cov,stat

def ramp(x,low,high):return np.clip((x-low)/(high-low),0,1)

