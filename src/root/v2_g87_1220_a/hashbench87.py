"""Common score-only engine; authoritative point estimates from the original evaluator."""
from pathlib import Path
import numpy as np,sys,os,hashlib,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from report54 import b,grouped,hit_table,met,gt
from core49 import assign
from flow55 import sha,read,dump,atomic
from probe55 import table
from data54 import PINS,split
from functools import lru_cache
@lru_cache(maxsize=10)
def ground(label):return [gt(n,label) for n in ns]
def measure(k):
    p=pred[k];v=b.calc(ns,p);raw=b.calc(ns,p,'official');cs=b.classes(v);m=b.summary(v);common=float(np.mean([u['ap'] for u in cs if u['cls'] not in [7,11]]));change=int((p!=pred['base']).any(axis=(1,2)).sum())
    row=dict(arm=k,**m,raw_map=100*raw['map'],raw75=100*raw['ap75'],map_excl_7_11=common,images_changed=change);print(dest.name,k,*[round(row[w],5) for w in ['map','raw_map','ap75','map_excl_7_11']],change,flush=True)
    return row,[dict(arm=k,**v) for v in cs]
def boot(t):return b.by_scene(ns,pred[t[0]],t[1])
def group(arm):return [dict(arm=arm,**u) for u in grouped(tag,ns,pred[arm])]
def ranks(arm):
    p=pred[arm];obs=[];y=ground('v2');cnt=np.bincount(np.vstack(y)[:,0].astype(int),minlength=12)
    for q,g in zip(p,y,strict=True):
        ids,used,o=assign(q,g,True);obs.append(np.c_[q[:,0],q[:,5],ids[:,0]>=0,ids[:,5]>=0,o.max(1,initial=0)])
    d=np.vstack(obs);result=[]
    for j,n in enumerate(cnt):
        v=d[d[:,0]==j];v=v[np.argsort(-v[:,1],kind='stable')];x=v[:n];result.append(dict(arm=arm,cls=j,label=met.CLASSES[j],gt=int(n),top50=int(x[:,2].sum()),top75=int(x[:,3].sum()),far_fp=int((x[:,4]<.1).sum()),total50=int(v[:,2].sum()),total75=int(v[:,3].sum())))
    return result
def compare(root,cache,kind,split_name,names,arms,key,extra,more=(),score_only=True):
    global pred,dest,ns,tag
    dest=root/kind;dest.mkdir(exist_ok=True);tag=split_name;ns=names;pred=arms;ground.cache_clear();assert ns==split(tag)['val'] and len(ns)==667 and len(set(ns))==667 and not set(ns)&set(split(tag)['train']);assert 'base' in arms and key!='base' and key in arms
    p=pred['base'];met.self_test();assert p.shape==(667,100,6)
    for k,v in pred.items():
        assert p.shape==v.shape and np.isfinite(v).all() and (np.diff(v[:,:,5],axis=1)<=0).all() and (v[:,:,3:5]>0).all()
        if score_only:assert all(sorted(map(tuple,a[:,:5]))==sorted(map(tuple,q[:,:5])) for a,q in zip(p,v))
    path=cache/(kind+'_digest.npz');plan=sha(root/'frozen.sha256')
    digests={k:hashpred(v) for k,v in arms.items()}
    if not path.is_file():atomic(path,lambda h:np.savez_compressed(h,names=ns,**digests))
    with np.load(path) as z:
        assert z['names'].tolist()==ns and set(z.files)==set(arms)|{'names'}
        for k,v in arms.items():assert z[k].item()==hashpred(v)
    if (dest/'receipt.json').exists():
        r=read(dest/'receipt.json');assert r['arms']==sha(path) and r['plan']==plan and all(sha(dest/f)==v for f,v in r['files'].items()) and r['source']==extra;print('already verified',kind);return
    labels=['base',key];pairs=[(k,'base') for k in arms if k!='base']+[(key,h) for h in more];tasks=[(k,'v2') for k in arms]+[(k,'official') for k in labels]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        results=list(pool.map(measure,arms.keys()));boots=dict(zip(tasks,pool.map(boot,tasks)));groups=sum(pool.map(group,labels),[]);rankrows=sum(pool.map(ranks,labels),[])
    vals={u['arm']:u for u,_ in results};rows=[]
    for lab,arr in [('v2',pairs),('official',[(key,'base')])]:
        for a0,k in arr:
            v=b.contrasts(tag,boots[a0,lab],boots[k,lab]);m='map' if lab=='v2' else 'raw_map';assert abs(v[0]['delta']-(vals[a0][m]-vals[k][m]))<1.e-9;rows.extend(dict(arm=a0,ref=k,labels=lab,**q) for q in v)
    def get(k='base',lab='v2',metric='map'):
        u,=[r for r in rows if (r['arm'],r['ref'],r['labels'],r['metric'])==(key,k,lab,metric)];return u
    for name,data in [('scores',list(vals.values())),('paired',rows),('categories',sum([z for _,z in results],[])),('groups',groups),('topn',rankrows),('hits',hit_table(tag,ns,p,arms[key]))]:table(dest/(name+'.csv'),data)
    rec=dict(name=kind,split=tag,key=key,roster=PINS[tag],source=extra,plan=plan,arms=sha(path),scorer=sha(Path(__file__).resolve()),base=vals['base'],primary_score=vals[key],primary=get(),ap75=get(metric='ap75'),raw=get(lab='official'),common=get(metric='map_no_ball_tricycle'),against={h:get(h) for h in more},files={k.name:sha(k) for k in dest.glob('*.csv')});dump(dest/'receipt.json',rec);print(kind,'PRIMARY',get(),flush=True)

def hashpred(v):
    assert v.ndim==3 and v.shape[1:]==(100,6);return hashlib.sha256(str((v.shape,v.dtype.str)).encode()+np.ascontiguousarray(v).tobytes()).hexdigest()
def confirm(root,cache,kind,ns,arms):
    d=root/kind;r=read(d/'receipt.json');f=cache/(kind+'_digest.npz');assert r['plan']==sha(root/'frozen.sha256') and r['arms']==sha(f) and r['scorer']==sha(Path(__file__).resolve()) and all(sha(d/k)==v for k,v in r['files'].items())
    with np.load(f) as z:
        assert z['names'].tolist()==ns
        for k,v in arms.items():assert z[k].item()==hashpred(v),k
    return r
