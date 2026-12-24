"""Fit on four groups only. Raw detector features and v2 targets are separate from the final G02-D scores."""
from collections import Counter
import numpy as np
import torch
import g02_cpu as reg
from v2_entry import require
from v2_run import identity

PARAM=dict(ridge_choice=.10,choice_margin=.015,initial=.20,box_l2=.012,edge_l2=.018,
           steps=65,rate=.04,score_penalty=.004,extra_penalty=.008,extra_floor=.005,
           rank_alpha=.50,rare_rank_alpha=.12,shift_limit=1.35,seed=42)


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float64)


def normalize(x,w):
    flat=x.reshape(-1,x.shape[-1])
    wt=np.repeat(w,len(flat)//len(x))
    wt=wt/wt.sum()
    mu=wt@flat
    sd=np.sqrt(wt@np.square(flat-mu)).clip(1e-5)
    return dict(mu=mu.tolist(),sd=sd.tolist())


def transform(x,stats):
    return ((x-stats['mu'])/stats['sd']).clip(-4,4)


def fit_box(x,side,a,b,target,w):
    # A common weight and a tied predictor shared by all four edges, optimized directly for IoU.
    st=normalize(x,w)
    ss=normalize(side,w)
    q=tensor(transform(x,st));s=tensor(transform(side,ss))
    origin=tensor(reg.corners(a))
    scale=tensor(a[:,[3,4,3,4]])
    u=(tensor(reg.corners(b))-origin)/scale
    gt=(tensor(target)-origin)/scale
    base=tensor([0,0,1,1])
    gt=gt+base
    truth_area=(gt[:,2:]-gt[:,:2]).prod(1)
    start=np.log(PARAM['initial']/(1-PARAM['initial']))
    weights=tensor(w/w.sum())
    def risk(mix):
        pred=base+mix*u
        extent=torch.minimum(pred[:,2:],gt[:,2:])-torch.maximum(pred[:,:2],gt[:,:2])
        intersection=extent.clamp_min(0).prod(1)
        union=truth_area+(pred[:,2:]-pred[:,:2]).prod(1)-intersection
        return (weights*(1-intersection/union.clamp_min(1.e-9))).sum()
    k=torch.zeros(q.shape[1],dtype=q.dtype,requires_grad=True)
    intercept=torch.zeros(1,dtype=q.dtype,requires_grad=True)
    h=torch.zeros(s.shape[2],dtype=q.dtype,requires_grad=True)
    opt=torch.optim.Adam([k,intercept,h],lr=PARAM['rate'])
    for _ in range(PARAM['steps']):
        opt.zero_grad(set_to_none=True)
        common=(start+intercept+q@k)[:,None]
        risk1=risk(torch.sigmoid(common))
        risk2=risk(torch.sigmoid(common+s@h))
        loss=.40*risk1+.60*risk2+PARAM['box_l2']*(k.square().sum()+.05*intercept.square().sum())
        loss=loss+PARAM['edge_l2']*h.square().sum()
        loss.backward()
        opt.step()
    require(bool(torch.isfinite(loss)),'Diverged quality model')
    return dict(x=st,side=ss,coeff=k.detach().tolist(),bias=float(start+intercept.detach()[0]),
                edge_coeff=h.detach().tolist())


def learn(z,weight,fold,groups):
    pa,pp,pe=(groups[z['frame_'+tag]]!=fold for tag in ('a','pair','extra'))
    loc=pp&z['positive']
    a=z['a'][z['id_a'][loc]]
    b=z['other'][loc]
    w=weight[z['frame_pair'][loc]]*(.06+np.sqrt(a[:,5]))*(.40+.60*b[:,5])
    choice=reg.fit(z['common'][loc],z['gain'][loc],w,PARAM['ridge_choice'])
    mix=fit_box(z['common'][loc],z['side'][loc],a,b,z['gt'][loc],w)
    sa=z['a'][pa,5];se=z['unmatched'][pe,5]
    rank=reg.fit(z['za'][pa],z['quality'][pa],weight[z['frame_a'][pa]]*(.10+np.sqrt(sa)),
                 PARAM['score_penalty'],offset=reg.logit(sa))
    # The extra model estimates residual coverage after the complete anchor prediction list.
    new=reg.fit(z['zb'][pe],z['novel'][pe],weight[z['frame_extra'][pe]],
                PARAM['extra_penalty'],offset=reg.logit(se))
    return dict(mix=mix,choice=choice,rank=rank,new=new,matched=int(loc.sum()),
                extra_positives=int((z['novel'][pe]>0).sum()),samples=int(pa.sum()))


def infer(z,m,fold,groups):
    pa,pp,pe=(groups[z['frame_'+tag]]==fold for tag in ('a','pair','extra'))
    x=z['common'][pp]
    side=z['side'][pp]
    u=m['mix']
    common=transform(x,u['x'])@u['coeff']+u['bias']
    edge=common[:,None]+transform(side,u['side'])@u['edge_coeff']
    gain=reg.apply(m['choice'],x)
    shift=reg.apply(m['rank'],z['za'][pa])
    novel=reg.apply(m['new'],z['zb'][pe])
    raw=reg.logit(z['a'][pa,5])
    score=raw+shift
    odds=reg.logit(z['unmatched'][pe,5])+novel
    return dict(choose=(pp,(gain>PARAM['choice_margin']).astype(float)),
                blend=(pp,reg.sigmoid(common)),edge=(pp,reg.sigmoid(edge)),
                rank=(pa,score),extra=(pe,reg.sigmoid(odds)))


def crossfit(z,groups,scenes,verify=True):
    torch.set_num_threads(1)
    freq=Counter(scenes)
    weights=np.array([1/freq[g]**.5 for g in scenes])
    models=[];outputs={}
    for fold in range(5):
        hold=groups==fold
        held=set(np.asarray(scenes)[hold])
        fit=set(np.asarray(scenes)[~hold])
        require(held.isdisjoint(fit) and held and fit,'Scene leak')
        model=learn(z,weights,fold,groups)
        pred=infer(z,model,fold,groups)
        if verify and fold==0:
            altered=dict(z)
            for name,level in [('quality','a'),('novel','extra'),('gt','pair'),
                               ('gain','pair'),('positive','pair')]:
                xx=z[name].copy()
                mask=hold[z['frame_'+level]]
                xx[mask]=~xx[mask] if name=='positive' else -100.
                altered[name]=xx
            again=learn(altered,weights,fold,groups)
            fresh=infer(altered,again,fold,groups)
            require(identity(again)==identity(model) and
                    all(np.array_equal(fresh[k][1],r[1]) for k,r in pred.items()),
                    'Held-out targets affect model or outputs')
        for key,(mask,p) in pred.items():
            if key not in outputs:
                outputs[key]=np.full((len(mask),*p.shape[1:]),np.nan)
            require(np.isnan(outputs[key][mask]).all(),'Repeated held-out candidate')
            outputs[key][mask]=p
        models.append(dict(fold=fold,fit=sorted(fit),held=sorted(held),model=model))
    require(all(np.isfinite(x).all() for x in outputs.values()),'Missing or nonfinite outputs')
    return outputs,models
