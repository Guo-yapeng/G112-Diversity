"""G45-C additional cross-detector control. Never changes protected rows or any retained box."""
import gzip
from learn45 import *
def oldviews(tag,names):
    # Same four v2 D-FINE views used by G38 and G44.
    old=D.parent if (D.parent/'analysis_g31_1219').is_dir() else None
    def read(f):
        rows=json.loads(gzip.decompress(f.read_bytes()))
        pred={r['name']:r['pred'] for r in rows}
        assert len(rows)==len(pred)==len(names) and set(pred)==set(names)
        return np.asarray([pred[n] for n in names])
    if tag=='val':
        a1=old/'analysis_g31_1219/remote' if old else Path(os.environ['G31'])
        a2=old/'analysis_g32_1219/replay' if old else Path(os.environ['G32'])
        with np.load(a2/'views.npz') as z:
            assert z['names'].tolist()==names
            return np.stack([read(a1/'pair/control.json.gz'),*[z[k] for k in ('flip','small','large')]],1)
    a1=old/'analysis_g36_submit_1219/remote' if old else Path(os.environ['SUB36'])
    return np.stack([read(a1/f'x/prior_{k}.json.gz') for k in ('native','flip','small','large')],1)
def enrich(row,primary,other,flag):
    q,x=features(row,primary)
    keep=q[:,5]>=.060
    q=q[keep];x=x[keep]
    c=len(q)
    confidence=np.zeros((c,4))
    boxiou=np.zeros((c,4))
    u=np.arange(c)
    for j,view in enumerate(other):
        sim=overlap(q,view)
        ix=(sim*(.8+.2*view[None,:,5])).argmax(1)
        score=sim[u,ix]
        confidence[:,j]=view[ix,5]*(score>.45)
        boxiou[:,j]=score
    strong=(confidence>.15)&(boxiou>.55)
    count=strong.sum(1)
    avg=(boxiou*strong).sum(1)/np.maximum(count,1)
    nearest=boxiou.max(1)
    active=np.maximum(q[:,5],.01)
    ratio=confidence.max(1)/active
    overall=np.column_stack((confidence,boxiou,avg,count/4,nearest,nearest*q[:,5],
                  confidence.max(1),confidence.mean(1),np.log1p(ratio),
                  q[:,11]-nearest,(q[:,10]>.5)*nearest,
                  np.abs(q[:,5]-confidence.max(1)),q[:,6]/4*avg))
    # Auxiliary predictions in the returned part matrix do not enter selection columns 0-12.
    f=np.full(c,flag,dtype=float)
    return np.column_stack([q,f,count,avg]),np.column_stack([x,f,overall,f[:,None]*overall])
def both(b,new,old):
    parts=[];x=[]
    for a,t,r0 in zip(b,new,old,strict=True):
        p,z=enrich(a,t,r0,0)
        q,y=enrich(a,r0,t,1)
        parts.append(np.vstack((p,q)))
        x.append(np.vstack((z,y)))
    return parts,np.vstack(x)
def run_joint(tag):
    start=time.time()
    names,b,new=load(tag)
    old=oldviews(tag,names)
    log('joint',name=tag,code=sha(Path(__file__)),old=hashlib.sha256(old.tobytes()).hexdigest())
    p,x=both(b,new,old)
    ck=D/'joint_weights.npz'
    with threadpool_limits(limits=1):
        if tag=='val':
            model=learn(names,b,p,x)
            with ck.open('xb') as f:np.savez_compressed(f,**model)
            prob=model['oof']
        else:
            with np.load(ck) as f:prob=score(f,x)
    scores=(prob[:,0]+2*prob[:,1])/3
    vals=np.split(scores,np.cumsum(list(map(len,p)))[:-1])
    data=dict(prob=prob,lengths=list(map(len,p)))
    reports={}
    for key,mode,selector in [('joint','main','both'),('check','main','new'),('balanced','fixed','both')]:
        use=[u if selector=='both' else u*(q[:,13]==0) for u,q in zip(vals,p)]
        out,stats=dy.apply(b,p,use,mode)
        reports[key]=stats
        data[key]=out
        log('arm',name=tag,arm=key,added=stats['added'],images=stats['changed'],max_drop=stats['max_removed'])
    path=D/f'{tag}_joint.npz'
    with path.open('xb') as f:np.savez_compressed(f,**data)
    (D/f'{tag}_joint_stats.json').write_text(json.dumps(reports,indent=1))
    log('saved',name=tag,sha256=sha(path),seconds=round(time.time()-start,2))
if __name__=='__main__':
    for tag in sys.argv[1:] or ('val','test'):
        start=time.time()
        while not any('"event": "saved"' in s and f'"name": "{tag}"' in s for s in (D/'learn.log').read_text().splitlines()):
            if time.time()-start>1700 or 'Traceback' in (D/'learn.log').read_text():raise RuntimeError('missing scores')
            time.sleep(1)
        run_joint(tag)
