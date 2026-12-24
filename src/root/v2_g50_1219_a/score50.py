"""Dual-label measurements. Frozen downstream marginal transfer, no calibration fitting."""
from pathlib import Path
import os,sys,json,csv,hashlib,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
D=Path(__file__).resolve().parent
G49=Path('/root/v2_g49_1219_a')
sys.path.insert(0,str(G49))
import core49 as base
from core49 import assess,validation,frozen,iou,corners,sort,np,expit,logit,CATS,met,sha
ROUTE='G49-Route';RANK='G45-Rank'
MODES=['fixed','shared','split']

def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def zipread(path,names):
    with ZipFile(path) as z:
        ids=[Path(n).stem+'.txt' for n in names]
        assert z.testzip() is None and z.namelist()==ids and len(set(ids))==len(ids)
        p=np.stack([np.fromstring(z.read(f).decode(),sep=' ').reshape(100,6) for f in ids])
        assert np.all(np.diff(p[...,5])<=0) and np.isfinite(p).all()
        return p

def baseline(split,names):
    roster,rank,_=frozen(split)
    assert names==roster
    manifest=csv.DictReader((G49/'archives.csv').open(encoding='utf-8-sig'))
    item=next(t for t in manifest if t['tag']==ROUTE and t['split']==split)
    assert sha(Path(item['path']))==item['sha256']
    return rank,zipread(item['path'],roster)

def match(p,b):
    best=[];weights=[]
    for a,v in zip(p,b,strict=True):
        sim=iou(a,v)*(a[:,None,0]==v[None,:,0])
        j=sim.argmax(1);ov=sim[np.arange(len(a)),j]
        weights.append((ov>=.60)*.25*ov**2)
        best.append(j)
    return (np.arange(len(p))[:,None],np.stack(best)),np.stack(weights)

def transfer(p,change,align,cls=1.,loc=1.):
    pick,w=align;delta=change[pick];arr=p.copy()
    take=w>0
    if cls:
        score=p[...,5][take]
        arr[...,5][take]=expit(logit(score.clip(1e-12,1-1e-12))+cls*(delta[...,0]*w)[take])
    if loc:
        x=corners(p)+loc*delta[...,1:]*w[...,None]
        x=np.clip(x,0,1);a,b=x[...,:2],x[...,2:]
        valid=take&((b-a)>1e-9).all(2)
        arr[...,1:3][valid]=((a+b)*.5)[valid]
        arr[...,3:5][valid]=(b-a)[valid]
    assert np.array_equal(arr[~take],p[~take])
    return sort(arr)

def arms(z,split,modes=MODES):
    rank,p=baseline(split,z['names'].tolist())
    results={k:v for k,v in z.items() if v.shape==p.shape}
    results.update({RANK:rank,ROUTE:p})
    align=match(p,z['base'])
    print('transfer matches',int((align[1]>0).sum()),flush=True)
    for k in modes:
        for suffix,cls,loc in [('',1,1),('_b',0,1),('_c',1,0)]:
            results['joint_'+k+suffix]=transfer(p,z[k+'_change'],align,cls,loc)
    return results

def score(k):
    results=[];details=[]
    for lab,y in truth.items():
        m=assess(pred[k],y)
        row=dict(model=k,labels=lab,map=100*m['map'],ap50=100*m['ap50'],ap75=100*m['ap75'])
        results.append(row)
        for name,c in zip(CATS,m['per_class'],strict=True):
            details.append(dict(model=k,labels=lab,category=name,gt=c['gt'],ap=100*c['ap']))
    print(k,*[round(r['map'],5) for r in results],flush=True)
    return results,details

def run(folder,modes=MODES):
    global pred,truth
    met.self_test()
    truth,scenes,ids=validation()
    with np.load(folder/'val.npz') as f:z=dict(f)
    pred=arms(z,'val',modes)
    with ProcessPoolExecutor(7,mp_context=mp.get_context('fork')) as pool:rows=list(pool.map(score,pred))
    table=[row for both,_ in rows for row in both]
    by_id={(row['model'],row['labels']):row for row in table}
    assert abs(by_id[ROUTE,'v2']['map']-44.686334429537524)<1e-8
    for row in table:
        b='base' if row['model'] not in (RANK,ROUTE) and not row['model'].startswith('joint_') else ROUTE
        row.update(baseline=b,delta=row['map']-by_id[b,row['labels']]['map'])
    save(folder/'scores.csv',table)
    save(folder/'classes.csv',[row for _,classes in rows for row in classes])
    np.savez_compressed(folder/'joint.npz',names=z['names'],**{k:v for k,v in pred.items() if k.startswith('joint_')})
    print('done',len(table),flush=True)

if __name__=='__main__':run(D/(sys.argv[1] if len(sys.argv)>1 else 'primary'))
