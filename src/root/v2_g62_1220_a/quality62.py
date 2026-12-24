"""Fold-specific object verifier. Only a discrete training target enters the learned memory."""
from source58 import data,gt,sha,read,split,b,baseline,table,dump,atomic,iou,ov,met
import memory58 as m,rerank58 as r
import sys,os,numpy as np,hashlib,time
from pathlib import Path
from scipy.special import expit
from paired57 import compare
from mix61 import union
D=Path(os.environ['G62']);C=Path(os.environ['CACHE62']);RARE=[7,11]
def gallery(names,n,t,z):
    # Train a non-parametric classifier, never transfer teacher coordinates to query frames.
    prob=t['prob'][:n];use=(prob>=.045)&(np.arange(96)<48);idx,sl=np.nonzero(use);cls=t['label'][idx,sl];v=prob[idx,sl];a=t['box'][idx,sl];best=np.zeros(len(idx));other=best.copy();mix=best.copy();digest=hashlib.sha256()
    assert names[:n] and len(set(names))==len(names) and idx.max()<n
    for i,u in enumerate(names[:n]):
        y=gt(u,'v2');digest.update(u.encode());digest.update(y.tobytes());ii=np.flatnonzero(idx==i);q=np.column_stack([cls[ii],a[ii]])
        if len(y) and len(ii):
            v1=iou(q,y);same=cls[ii,None]==y[None,:,0];best[ii]=(v1*same).max(1);other[ii]=v1.max(1)
        if len(ii):mix[ii]=(ov(q,q)*np.tril(np.ones((len(q),len(q))),-1)).max(1)
    # Exclude weakly localized examples, plausible unlabeled objects, and duplicates from the negative key set.
    positive=(best>=.63)&(mix<.55);negative=(other<.12)&(mix<.35)&(v<.55);keep=positive|negative
    gi=idx[keep];gj=sl[keep];labels=cls[keep];yes=positive[keep];conf=v[keep];keys,mu=m.embed(z,gi,gj)
    assert gi.max()<n and np.all(yes|negative[keep]);counts=np.array([[np.sum((labels==k)&(yes==j)) for j in (1,0)] for k in range(12)])
    print('train targets TP / BG',counts.tolist(),'excluded',int((~keep).sum()),flush=True)
    return dict(s=gi,labels=labels,yes=yes,keys=keys),mu,dict(v2_training=digest.hexdigest(),counts=counts.tolist(),samples=len(gi))
def prepare(g,mu,t,n,z,p,route):
    a=m.match(p,t,None,n,route);i,j=a[:,2:4].astype(int).T;vec,_=m.embed(z,i,j,mu);assert i.min()>=n and g['s'].max()<n
    return dict(**g,query=vec,z=a)
def strength(a,p):
    return r.guarded(a,p)*np.clip((a[:,6]-.40)/.40,0,1)*np.clip(a[:,7]/.12,0,1)*np.clip((.87-a[:,5])/.46,0,1)
def verify(a,t,p,style=1):
    # Contrast top-1 with a smoother top-3 margin. Downweight distant matches.
    pos=t[:,1,style];neg=t[:,0,style];confidence=np.maximum(pos[:,0],neg[:,0]);support=np.clip((confidence-.35)/.38,0,1);margin=(pos-neg)[:,:2]@np.array([.75,.25]);return (margin*4).clip(-.95,.95)*strength(a,p)*support
def infer(p,route,t,n,z,g,mu,meta,controls=True):
    ds=prepare(g,mu,t,n,z,p,route);a,s=m.retrieve(ds);pred=m.prepare(z,t,n,p,route);a0,u=m.retrieve(pred);assert np.array_equal(a,a0)
    old=m.deltas(a,u)['roi']*r.guarded(a,p);c=a[:,4].astype(int);common=~np.isin(c,RARE);good=np.array(meta['counts']).min(1)[c]>=10;d=verify(a,s,p)*good
    residual=union(old,d);arms=dict(base=p,bank=m.shift(p,a,old),quality=m.shift(p,a,d),joint=m.shift(p,a,residual),common=m.shift(p,a,np.where(common,residual,old)))
    if controls:
        a1,bad=m.retrieve(r.shuffle(ds));assert np.array_equal(a,a1);noise=verify(a,bad,p)*good;f=verify(a,s,p,4)*good
        arms.update(wrong=m.shift(p,a,union(old,noise)),negative=m.shift(p,a,union(old,np.minimum(d,0))),positive=m.shift(p,a,union(old,np.maximum(d,0))),multimodal=m.shift(p,a,union(old,f)),strict=m.shift(p,a,np.where(old*d>0,old+.5*d,old)),blend=m.shift(p,a,.5*(d+old)))
    stat=dict(n_detections=len(a),eligible=int(np.sum(d!=0)),agree=int(np.sum(d*old>0)),disagree=int(np.sum(d*old<0)),high_conf_rejected=int(np.sum((d<-.25)&(a[:,5]>.5))))
    return arms,stat
def run(tag,dev,preview=False):
    assert tag in ('Hard','Distribution','Random');names,n,z,p,meta=data(tag,dev);t=m.token(z);ns=names[n:];assert set(names[:n])==set(split(tag)['train']) and ns==split(tag)['val']
    g,mu,gs=gallery(names,n,t,z);cases=[(tag,p,False)]
    if dev:cases=[('Route',baseline('val',ns)[1],True)]+cases
    for kind,q,route in cases:
        kind=kind+('_TF32' if dev else '');pred,stats=infer(q,route,t,n,z,g,mu,gs);print(kind,stats,flush=True)
        path=Path(os.environ['CACHE58'])/(kind+'.npz');assert sha(path)==read(Path(os.environ['G58'])/kind/'receipt.json')['arms']
        with np.load(path) as f:
            assert f['names'].tolist()==ns;np.testing.assert_array_equal(pred['bank'],f['roi_guard']);np.testing.assert_array_equal(pred['base'],f['base'])
        if preview:
            rows=[];cc=[]
            for k,v in pred.items():
                result=b.calc(ns,v);c=b.classes(result);rec=dict(arm=k,**b.summary(result),common=np.mean([x['ap'] for x in c if x['cls'] not in RARE]));rows.append(rec);cc.extend(dict(arm=k,**x) for x in c);print(kind,k,*[round(rec[a],4) for a in ['map','ap75','common']],flush=True)
            table(D/(kind+'_dev.csv'),rows);table(D/(kind+'_classes_dev.csv'),cc)
        else:compare(D,C,kind,tag,ns,pred,'joint',dict(**meta,**gs,**stats),['bank','quality','wrong','multimodal'])
if __name__=='__main__':run(sys.argv[1],'--dev' in sys.argv,'--preview' in sys.argv)
