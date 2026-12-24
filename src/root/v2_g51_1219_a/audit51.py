"""Endpoint paired scene bootstrap, training curves, held-out groups and image-weight sensitivity."""
from curve51 import *
from score50 import baseline
from compare49 import weighted,weights
from core49 import targets,frozen
from scipy.optimize import minimize
from scipy.special import logsumexp
from functools import lru_cache
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
@lru_cache(None)
def roster(tag):return read(D/(tag+'.json'))
@lru_cache(None)
def labels(n,lab):return gt(n,lab)
def active(tag,ns):return np.array([bool(roster(tag)['refs'][n]) for n in ns])
def scenes(ns):return np.array([a.info[n]['scene_group'] for n in ns])
def cached(ep,full=True):
    d={};rec,p=previous(ep)
    for k in (['train','extra'] if full else ['train']):
        with np.load(D/f'{k}_{ep:03d}.npz') as f:
            n=f['names'].tolist();z=f['pred'];assert len(z)==len(n) and f['ema'].item()==rec['dual']['ema_sha256']
            assert not set(n)&set(d) and z.shape==(len(n),100,6) and np.isfinite(z).all()
            d.update(zip(n,z))
    if full:assert set(d)==set(a.TR) and not set(d)&set(a.VAL)
    return list(sorted(d)),np.stack([d[n] for n in sorted(d)])
def calc(ns,p,lab='v2',mask=None):
    assert len(ns)==len(p)==len(set(ns))
    s=met.evaluate(dict(name=n,pred=pred,gt=labels(n,lab)) for i,(n,pred) in enumerate(zip(ns,p)) if mask is None or mask[i])
    assert not s['truncated_pred'] and not s['invalid_pred']
    return s
def summary(s):return dict(n=s['images'],boxes=s['gt'],classes=sum(t['gt']>0 for t in s['per_class']),map=100*s['map'],ap50=100*s['ap50'],ap75=100*s['ap75'])
def classes(s):return [dict(cls=u['id'],name=u['name'],gt=u['gt'],ap=100*u['ap'] if u['gt'] else '',ap50=100*u['ap50'] if u['gt'] else '',ap75=100*u['ap75'] if u['gt'] else '') for u in s['per_class']]
def stats(task):
    ep,full=task;rec,p=previous(ep);ts,train=cached(ep,False);item={'Panel':(ts,train),'Hard':(a.VAL,p)}
    if full:item['Train']=cached(ep)
    out=[];per=[]
    for name,(ns,pr) in item.items():
        for lab in (['v2','official'] if name!='Panel' else ['v2']):
            s=calc(ns,pr,lab);ctx=dict(epoch=ep,split=name,labels=lab)
            if name=='Hard':assert abs(s['map']-rec['dual'][lab])<1e-10
            out.append(dict(**ctx,loss=rec['loss'],**summary(s)))
            per.extend([dict(**ctx,**u) for u in classes(s)])
    print('curve',ep,[(t['split'],t['labels'],round(t['map'],4)) for t in out],flush=True)
    return out,per
def by_scene(ns,p,lab='v2'):
    y=[labels(n,lab) for n in ns];sk,w,total=weights(scenes(ns),{lab:y});h=targets(p,y)
    assert np.all(np.diff(p[...,5],axis=1)<=0)
    res=[]
    for c in range(12):
        idx=np.where(p[:,:,0]==c);score=p[idx][:,5];order=np.argsort(-score,kind='stable')
        res.append(weighted(score[order],h[idx][order],sk[idx[0]][order],w,total[lab][:,c]))
    result=np.stack(res,axis=1)*100
    np.testing.assert_allclose(result[0].mean(1),[100*t['ap'] for t in calc(ns,p,lab)['per_class']],rtol=0,atol=1e-10)
    return result
def endpoint(task):
    ep,split=task;ns,p=(a.VAL,previous(ep)[1]) if split=='Hard' else cached(ep)
    b=by_scene(ns,p);print('boot',ep,split,b.shape,flush=True);return b
def contrasts(k,arr,ref,keys=None):
    d=arr-ref;out=[]
    for metric,z in [('map',d.mean((1,2))),('ap50',d[:,:,0].mean(1)),('ap75',d[:,:,5].mean(1)),('map_no_ball_tricycle',np.delete(d,[7,11],axis=1).mean((1,2)))]:
        lo,hi=np.quantile(z[1:],[.025,.975]);out.append(dict(split=k,metric=metric,delta=z[0],lo=lo,hi=hi,positive=(z[1:]>0).mean(),valid=len(z)-1))
    return out
def curves(phase):
    full=phase=='full';jobs=[(e,full or e>=20) for e in EPOCHS]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        pairs=list(pool.map(stats,jobs))
        if not full:
            bk=[(e,s) for s in ['Hard','Train'] for e in (20,24)]
            r=dict(zip(bk,pool.map(endpoint,bk)));rows=[]
            for s in ('Hard','Train'):rows+=contrasts(s,r[24,s],r[20,s])
            tables('epoch24_minus20.csv',rows)
    tables('curve_'+phase+'.csv',[u for a1,b1 in pairs for u in a1]);tables('classes_'+phase+'.csv',[u for a1,b1 in pairs for u in b1])
def audit_rosters():
    out=[]
    for tag in ('Hard','Random','Distribution','TestFull','TestHard','TestRandom','TestDistribution'):
        t=roster(tag);tr,va=t['train'],t['val'];lib=set(tr)
        assert len(va)==len(set(va)) and len(lib)==len(tr) and not lib&set(va)
        assert set(t['refs'])==(set(va) if tag.startswith('Test') else set(a.ALL))
        for n,links in t['refs'].items():
            assert len(links)==len(set(u[0] for u in links))
            assert all(j!=n and j in lib and c>=.58 and k>=15 for j,c,k in links)
        assert active(tag,va).sum()==t['summary']['supported']
        if tag=='Hard':assert tr==a.TR and va==a.VAL and not set(scenes(tr))&set(scenes(va))
        if tag.startswith('Test'):
            assert va==a.TEST
            continue
        assert len(tr)==1333 and len(va)==667 and lib|set(va)==set(a.ALL)
        for role,ns in [('train',tr),('val',va)]:
            cnt=np.stack([np.bincount(labels(n,'v2')[:,0].astype(int),minlength=12) for n in ns]);ok=active(tag,ns)
            assert np.all(cnt.sum(0)>0)
            for c,name in enumerate(met.CLASSES):out.append(dict(split=tag,role=role,cls=c,name=name,gt=cnt[:,c].sum(),scenes=len(set(scenes(ns)[cnt[:,c]>0])),matched_gt=cnt[ok,c].sum()))
    tables('split_classes.csv',out)
    print('all rosters, masks, refs and 12-class coverage OK',flush=True)
def proxy_weights():
    # Continuous positive image weights; no labels or predictions in their construction.
    with np.load(D/'features.npz') as f:
        d=dict(zip(f['names'].tolist(),f['x']))
    x=np.stack([d[n] for n in a.VAL]);y=np.stack([d[n] for n in a.TEST]);ref=active('Hard',a.VAL)
    Wgt={'uniform':np.ones(len(x))}
    for k in ('TestHard','TestFull'):
        rate=active(k,a.TEST).mean();alpha=ref.mean()
        w=np.where(ref,rate/alpha,(1-rate)/(1-alpha));Wgt[k+'-support']=w
        if k=='TestFull':
            v=np.c_[ref,x];z=(v-np.r_[rate,y.mean(0)])/v.std(0)
            def loss(t):
                h=np.log(w)+z@t;log=logsumexp(h)
                return log,np.exp(h-log)@z
            fit=minimize(loss,np.zeros(6),jac=True,method='BFGS',tol=1e-9)
            h=np.log(w)+z@fit.x;u=np.exp(h-logsumexp(h))*len(v)
            assert np.max(abs(u@z/len(v)))<1e-5
            Wgt[k+'-moments']=u
    out=[]
    for k,w in Wgt.items():
        z=w/w.sum();sc,ids=np.unique(scenes(a.VAL),return_inverse=True)
        out.append(dict(method=k,ess=1/(z@z),scene_ess=1/np.square(np.bincount(ids,z)).sum(),max_weight=w.max(),supported=z@ref,**dict(zip(['jpg','gray','contrast','ir','depth'],z@x))))
    tables('proxy_design.csv',out)
    return Wgt
def sensitivity(p,lab,ws):
    # Recompute precision and recall after per-image weighting, retaining the original tie order.
    y=[labels(n,lab) for n in a.VAL];h=targets(p,y);w=np.stack(list(ws.values()));out=np.zeros((len(w),12,10))
    counts=np.stack([np.bincount(u[:,0].astype(int),minlength=12) for u in y]);total=w@counts
    for c in range(12):
        idx=np.where(p[:,:,0]==c);k=np.argsort(-p[idx][:,5],kind='stable');hh=h[idx][k];im=w[:,idx[0][k]]
        for i in range(len(w)):
            tp=(im[i,:,None]*hh).cumsum(0);pr=tp/im[i].cumsum()[:,None];env=np.maximum.accumulate(pr[::-1],axis=0)[::-1]
            env=np.vstack([env,np.zeros(10)])
            for j in range(10):out[i,c,j]=env[np.searchsorted(tp[:,j]/total[i,c],met.RECALL),j].mean()
    s=calc(a.VAL,p,lab);np.testing.assert_allclose(out[0].mean(1),[u['ap'] for u in s['per_class']],atol=1e-10,rtol=0)
    return out*100
def stratified(job):
    name,lab=job;p=arms[name];ns=a.VAL;val=sensitivity(p,lab,ws);rows=[];groups=[];per=[]
    for w,z in zip(ws,val):rows.append(dict(model=name,labels=lab,method=w,map=z.mean(),ap50=z[:,0].mean(),ap75=z[:,5].mean(),map_no_ball_tricycle=np.delete(z,[7,11],axis=0).mean()))
    for h,mask in [('strict',ref),('historic',old)]:
        for tag,keep in [('supported',mask),('unsupported',~mask)]:
            s=calc(ns,p,lab,keep);ctx=dict(model=name,labels=lab,policy=h,group=tag);groups.append(dict(**ctx,**summary(s)))
            per.extend([dict(**ctx,**u) for u in classes(s)])
    print(name,lab,[round(u['map'],4) for u in rows],flush=True);return rows,groups,per
def proxies():
    global arms,ref,old,ws
    ws=proxy_weights();ref=active('Hard',a.VAL);ns,_,old=frozen('val');assert ns==a.VAL
    rank,route=baseline('val',ns);arms={'G28-20':previous(20)[1],'G28-24':previous(24)[1],'G45-Rank':rank,'G49-Route':route}
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:res=list(pool.map(stratified,[(n,lab) for n in arms for lab in ('v2','official')]))
    for i,file in enumerate(('proxy_scores','group_scores','group_classes')):tables(file+'.csv',[u for row in res for u in row[i]])
if __name__=='__main__':
    met.self_test();audit_rosters()
    if sys.argv[1]=='proxy':proxies()
    else:curves(sys.argv[1])
