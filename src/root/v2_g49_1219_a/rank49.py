"""G49. Group cross-fitted confidence calibration without moving any box."""
from core49 import *
from scipy.optimize import minimize
from collections import Counter
import time


def sources(split,with_sensor):
    names,p,ref=frozen(split)
    ns,_,mix,fine,proof=refit47.views('e04',split)
    assert ns==names
    with np.load(G45/f'{split}_views.npz') as f: old=f['pred']
    mode='fold' if split=='val' else 'full'
    with np.load(run(43)/f'{mode}_e5.npz') as f:
        assert f['names'].tolist()==names
        local=f['pred'].astype(float);roi=f['roi'];presence=expit(f['pres'].astype(float))
    # 10 full-frame observations (G45, G47, D-FINE) and eight local crop observations.
    whole=np.concatenate([old,mix[:,2:],fine],1)
    sensor=None
    if with_sensor:
        path=G48/'ablate48.npz' if split=='val' else D/'ablate49_test.npz'
        with np.load(path) as f:
            assert f['names'].tolist()==names
            sensor=f['pred']
        assert sensor.shape==(len(names),4,100,6)
    return whole,local,roi,presence,sensor


def support(a,v):
    # Trade off score and geometric proximity, one same-class vote per view.
    flat=v.reshape(-1,6); n=len(a);k=len(v)
    sim=iou(a,flat); same=a[:,None,0]==flat[None,:,0]
    match=(sim*same).reshape(n,k,-1)
    rival=(sim*~same*flat[None,:,5]).reshape(n,k,-1).max(2)
    pick=(match*np.sqrt(v[None,:,:,5])).argmax(2)
    sel=np.arange(k)[None,:],pick
    candidate=v[sel]
    mv=np.take_along_axis(match,pick[:,:,None],axis=2)[:,:,0]
    score=candidate[:,:,5]*(mv>=.35)
    residual=(corners(candidate)-corners(a)[:,None,:])/np.tile(a[:,None,3:5],2)
    spread=np.minimum(1.,abs(residual).sum(2))*(mv>=.35)
    votes=np.stack([score,mv,score*mv,score*(mv**4),np.sqrt(rival),spread],2)
    return votes


def summarize(v,s):
    prob=v[:,:,0];ov=v[:,:,1];good=(ov>.5)&(prob>.05)
    center=v.mean(1); av=good.sum(1).clip(min=1)
    mu=(ov*good).sum(1)/av
    return np.column_stack([center,v.std(1),v.max(1),v.min(1),good.mean(1),mu,
            mu**3,mu*s,center[:,0]-s,abs(center[:,0]-s),np.sqrt(center[:,2]),
            np.log1p(center[:,2]/s.clip(min=.005)).clip(max=4),np.sqrt(s)*mu])


def image(p,mask,full,local,roi,pres,sensor):
    a=p[mask];c=a[:,0].astype(int);s=a[:,5];u=np.eye(12)[c]
    loc=np.flatnonzero(mask);other=np.arange(100)[None,:]!=loc[:,None]
    same=c[:,None]==p[None,:,0]; above=np.arange(100)[None,:]<loc[:,None]
    ov=iou(a,p);same_ov=ov*same*other;different=ov*~same
    border=np.minimum(corners(a),1.-corners(a)).min(1)
    sc=p[None,:,5]; independent=(ov<.25)&other
    peer=np.column_stack([(same_ov*above).max(1),(same_ov*above*sc).max(1),
              (same_ov*sc).max(1),(different*sc).max(1),((same_ov>.6)*sc).max(1),
              (independent*same*sc).max(1),(independent*~same*sc).max(1),
              (same_ov*(sc>s[:,None]*1.4)).max(1),(same_ov*(sc>.08)).max(1)])
    count=np.column_stack([(independent*same*(sc>.1)).sum(1),(independent*(sc>.2)).sum(1),
             (same*above).sum(1),(same*independent*sc).sum(1),((same_ov>.6)*(sc>.005)).sum(1)])
    size=np.log(a[:,3:5].clip(min=.0005)/.05).clip(-4,4)
    log=logit(s).clip(-8,8)
    base=np.column_stack([s,np.sqrt(s),s**2,log/2,abs(log)/2,u,u*s[:,None],
            np.ones(len(a)),size,abs(size),size[:,0]-size[:,1],a[:,1:3],
            border<.002,border<.03,peer,np.sqrt(peer),peer*s[:,None],np.log1p(count)])
    v=support(a,full);crop=support(a,local)
    inside=((a[:,None,1:3]>=roi[None,:,:2])&(a[:,None,1:3]<=roi[None,:,:2]+roi[None,:,2:])).all(2)
    votes=pres[:,c].T*inside
    evidence=np.column_stack([summarize(v,s),summarize(crop,s),votes.max(1),votes.sum(1)/inside.sum(1).clip(min=1),
             *[v[:,lo:hi].mean(1) for lo,hi in [(0,2),(2,4),(4,6),(6,10)]],
             np.abs(v[:,:6].mean(1)-v[:,6:].mean(1)),np.abs(v[:,0::2]-v[:,1::2]).mean(1)])
    if sensor is None:return base,evidence,None
    z=support(a,sensor);delta=z[:,1:]-z[:,:1]
    extra=np.column_stack([summarize(z,s),delta.reshape(len(a),-1),np.abs(delta).mean(1),
                 z[:,0],z[:,3],np.abs(delta).max(1)])
    return base,evidence,extra

def active(p):
    return (p[:,:,5]>=.002)&~np.isin(p[:,:,0],(7,11))

def features(split,with_sensor):
    p=frozen(split)[1];keep=active(p)
    f,l,r,h,z=sources(split,with_sensor)
    frames=[image(a,k,f[i],l[i],r[i],h[i],z[i] if with_sensor else None)
            for i,(a,k) in enumerate(zip(p,keep)) if k.any()]
    groups=['context','views','sensors'][:2+int(with_sensor)]
    xs={g:np.vstack([x[j] for x in frames]) for j,g in enumerate(groups)}
    assert all(len(v)==keep.sum() and np.isfinite(v).all() for v in xs.values())
    print('features',split,[(g,x.shape) for g,x in xs.items()],flush=True)
    return xs

if __name__=='__main__':
    tag=sys.argv[1]
    assert tag in ('val','test')
    arrays=features(tag,'--sensors' in sys.argv)
    np.savez(D/f'{tag}_features.npz',**arrays)
