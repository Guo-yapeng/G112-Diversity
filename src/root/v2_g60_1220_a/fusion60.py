"""Multiscale spatial voting with separate ranking and localization; fixed-compute controls."""
from views60 import D,C,read,sha,fetch,atomic,dump
import rerank58 as mem
from source58 import np,os,sys,time,data,iou,ov,expit,logit,baseline,sort,split,table,met
from score50 import corners
import audit51 as b
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
RARE=(7,11)
def ramp(x,lo,hi):return np.clip((x-lo)/(hi-lo),0,1)
def vote(a,views,route=False):
    # match only eligible anchors, never create or duplicate detections
    rows=np.flatnonzero(a[:,5]>=(.008 if route else .045));q=a[rows];n=len(q);m=len(views);s=q[:,5];ret=np.zeros((len(a),9))
    if not n:return ret
    x=views.reshape(-1,6);sim=ov(q,x).reshape(n,m,100);val=views[None,:,:,5];idx=np.argmax(sim**1.6*(.15+val)**.55,axis=2);u=np.arange(n)[:,None];k=np.arange(m)[None,:];z=views[k,idx];o=sim[u,k,idx];v=z[:,:,5];slab=(o>=.40)&(v>.037)
    prior=ov(q,a);earlier=(np.arange(len(a))<rows[:,None]);busy=(prior*earlier).max(1);primary=busy<.58;active=primary[:,None]&slab
    delta=(corners(z)-corners(q)[:,None,:])/np.tile(q[:,None,3:5],2).clip(1.e-6);delta=np.where(active[:,:,None],delta,0.)
    prox=ramp(o,.32,.68)*active;trust=prox*(.25+.75*o)*ramp(v,.035,.30);scale=np.sqrt(np.prod(q[:,3:5]*[1536.,864.],axis=1));high=np.array([0,0,1,1])[-m:]
    scaleprior=(1.+(.35*ramp(80-scale,0,60)-.16*ramp(scale,130,330))[:,None]*high[None,:]);priority=trust*scaleprior*np.sqrt((v+.05)/(s[:,None]+.05)).clip(.45,1.75)
    # Per-side robust influence, cap the sum of weights at 1.40 from two correlated views of one scale.
    uni=slab&primary[:,None];fixed=delta.sum(1)/(uni.sum(1)+1.)[:,None];center=np.zeros((n,4));tolerance=.048+.05*ramp(64-scale,0,50)
    for _ in range(3):
        rw=priority[:,:,None]/np.sqrt(1+((delta-center[:,None,:])/tolerance[:,None,None])**2);w0=1./np.sqrt(1+(center/tolerance[:,None])**2)
        for flag in [0,1]:
            select=high==flag;sub=rw[:,select];total=sub.sum(1);rw[:,select]=sub*np.minimum(1.,1.40/np.maximum(1.e-6,total))[:,None]
        center=(rw*delta).sum(1)/(w0+rw.sum(1))
    # Per-view confidences and geometric consistency have separate paths. Ignore unmatched views for shifts, not for ranking.
    refscore=np.where(slab,v,np.minimum(s[:,None],.072));log=logit(np.clip(s,.02,.98));dl=np.clip(logit(np.clip(refscore,.02,.98))-log[:,None],-1.9,1.9)
    agg=(dl*(.54+.46*prox)).mean(1);stability=(ramp(o,.32,.84)*ramp(v,.045,.38)).mean(1);confidence=(ramp(s,.045,.38)*.77);trend=.5*agg+.47*(stability-confidence)
    if route:
        # Existing multi-model scores have a different scale. Use only high-vs-native disagreement, never an absolute DEIM probability.
        deim=logit(np.clip(np.where(slab,v,.055),.02,.98));trend=.17*np.clip(deim[:,2:].mean(1)-deim[:,:2].mean(1),-1.,1.)+.12*(stability-.55)
        center*=.32;fixed*=.32
    trend*=primary*ramp(s,.008 if route else .04,.045 if route else .095)*ramp(1.-s,.035,.23);trend=np.clip(trend,-.85,.85)
    ret[rows]=np.c_[fixed.clip(-.065,.065),center.clip(-.065,.065),trend];assert np.isfinite(ret).all();return ret
def adjust(p,shift=None,d=None):
    q=p.copy()
    if shift is not None:
        x=corners(p);e=np.clip(x+shift*np.tile(p[:,:,3:5],2),0,1);wh=e[:,:,2:]-e[:,:,:2];m=(shift!=0).any(2)&(wh>1.e-6).all(2);q[:,:,1:3][m]=e[:,:,:2][m]+.5*wh[m];q[:,:,3:5][m]=wh[m]
    if d is not None:
        m=d!=0;q[:,:,5][m]=expit(logit(p[:,:,5][m].clip(.000001,.999999))+d[m]);q=sort(q)
    return q
def proto(z,t,n,p,route):
    f=mem.prepare(z,t,n,p,route);a,s=mem.retrieve(f);g=mem.guarded(a,p);r=mem.deltas(a,s)['roi']*g;d=np.zeros(p.shape[:2]);i,j=a[:,:2].T.astype(int);d[i,j]=r
    assert np.array_equal(adjust(p,d=d),mem.shift(p,a,r));return d
def arms(p,v,z,t,n,route=False):
    assert len(v)==len(p) and v.shape==(len(p),4,100,6)
    if not route:assert np.array_equal(p,v[:,0]);v=v[:,1:]
    r=np.stack([vote(a,q,route) for a,q in zip(p,v,strict=True)]);uniform,spatial,d=r[:,:,:4],r[:,:,4:8],r[:,:,8];bank=proto(z,t,n,p,route)
    out={'base':p,'bank':adjust(p,d=bank),'uniform':adjust(p,uniform),'spatial':adjust(p,spatial),'ranking':adjust(p,d=d),'views':adjust(p,spatial,d),'unified':adjust(p,spatial,d+bank),'box_bank':adjust(p,spatial,bank),'uniform_bank':adjust(p,uniform,bank)}
    for k,x in out.items():
        assert np.isfinite(x).all() and np.array_equal(np.sort(x[:,:,0],1),np.sort(p[:,:,0],1)) and (x[:,:,3:5]>0).all() and (np.diff(x[:,:,5],axis=1)<=0).all()
        if k in ['spatial','uniform']:assert np.array_equal(x[:,:,[0,5]],p[:,:,[0,5]])
    return out
def calc(k):
    a=b.calc(ns,outputs[k]);cs=b.classes(a);return dict(arm=k,**b.summary(a),common=np.mean([i['ap'] for i in cs if i['cls'] not in RARE])),[dict(arm=k,**i) for i in cs]
def preview():
    global ns,outputs
    names,n,z,p,meta=data('Hard',True);ns=names[n:];v,key=fetch('Hard',ns,p,meta['ema']);t=mem.token(z)
    for kind,q in [('Hard',p),('Route',baseline('val',ns)[1])]:
        outputs=arms(q,v,z,t,n,kind=='Route');print('ready',kind,flush=True)
        with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:rows,cs=zip(*pool.map(calc,outputs))
        for row,h in zip(rows,cs):print(kind,row['arm'],*[round(row[k],4) for k in ['map','ap75','common']],flush=True)
        table(D/(kind+'_dev.csv'),rows);table(D/(kind+'_classes_dev.csv'),sum(cs,[]))
if __name__=='__main__':preview()
