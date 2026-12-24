"""Detector-centric local visual memory. One learned foreground bit per reliable training proposal, no target coordinates at inference."""
from reverse59 import np,mp,cv,WH,S,GRID0,EDGES,SIDE,local,vis,warp,corr,agree,read,sha,dump,atomic,ov,iou,sort,b,met,split,gt,read_pair,f,tr,expit,logit,table,ProcessPoolExecutor,Path,os,sys,time,csv
from paired57 import compare
from score50 import zipread
import hashlib
D=Path(os.environ['G68']);C=Path(os.environ['CACHE68']);RARE=(7,11);KEY='neighbor'
def labels(names,p):
    # Fit a supervised exemplar memory from only the training split. IoU targets are discarded after this call.
    q=[]
    for n,a in zip(names,p,strict=True):
        g=gt(n,'v2');x=ov(a,g).max(1,initial=0);v=iou(a,g).max(1,initial=0);dup=np.tril(ov(a,a),-1).max(1)>.55
        q.append(np.where(dup,0.,np.where(x>=.52,1.,np.where(v<.13,-1.,0.))))
    q=np.stack(q);c=p[:,:,0].astype(int);bins=np.searchsorted([.045,.08,.15,.25,.4,.55,.7],p[:,:,5]);perm=q.copy();rng=np.random.default_rng(6807)
    for cl in range(12):
        for k in range(8):
            keep=(c==cl)&(bins==k);perm[keep]=rng.permutation(q[keep]);assert np.array_equal(np.sort(q[keep]),np.sort(perm[keep]))
    return np.stack([q,perm],2)
def init(s,p):
    global mem,bank
    assert p.shape==(len(s['train']),100,6) and not set(s['train'])&set(s['val'])
    if 'bank' not in globals():f.load();bank=f.bank();tr.fixture()
    assert set(s['train'])<=set(f.ns[:2000]);y=labels(s['train'],p);mem=dict(zip(s['train'],np.concatenate([p,y],axis=2)))
    return hashlib.sha256(y.tobytes()).hexdigest()
def prob(q,r):
    overlap=ov(q,r);s=r[:,5];score=(overlap**1.45)*(.12+s)**.56;j=score.argmax(1);k=np.arange(len(q));same=overlap[k,j]>0
    return np.c_[overlap[k,j],s[j]*same,r[j,6]*same,r[j,7]*same]

# Same coordinate transform and held-out reference checks as G59.
def evidence(q,k,r,wrong):
    # Low response is informative only if the target itself is visually consistent with the gallery region.
    H=f.project[k];Hi=np.linalg.inv(H);i,j=f.pair[k];assert f.ns[j]==r and f.ns[i]!=r;im=f.src[i];ref=f.src[j]
    b=q[:,1:5]*S;coords=b[:,None,:2]+b[:,None,2:]*GRID0;edges=b[:,None,:2]+b[:,None,2:]*EDGES;h=warp(edges,Hi)
    w0=h[:,1,0]-h[:,0,0];h0=h[:,3,1]-h[:,2,1];sx=(h[:,0,0]+h[:,1,0])*.5;sy=(h[:,2,1]+h[:,3,1])*.5;f0=np.c_[sx,sy,w0,h0]
    ok=np.all((f0[:,:2]>0)&(f0[:,:2]<WH)&(f0[:,2:]>1.)&(f0[:,2:]<WH*1.05),1);ok&=np.all((f0[:,2:]/b[:,2:]>.36)&(f0[:,2:]/b[:,2:]<2.75),1)
    tracks=bank[k//f.BS][k%f.BS];d=np.stack([local(x,k,tracks)[0] if use else np.zeros(2) for x,use in zip(f0,ok)])
    base=warp(coords,Hi);dest=warp(coords-d[:,None,:],Hi);x=vis(coords,im);y0=vis(base,ref);y=vis(dest,ref)
    cc0,g0,m0=agree(x,y0);cc,g,m=agree(x,y);prefer=(cc+.7*g-.15*m)>(cc0+.7*g0-.15*m0)
    d[~prefer]=0;dest[~prefer]=base[~prefer];y[~prefer]=y0[~prefer];cc,g,m=agree(x,y);center=np.abs(GRID0).max(1)<.335;cent=corr(x[:,center],y[:,center])
    enough=((dest>=0)&(dest<WH)).all(2).mean(1);ok&=enough>=.85;tex=np.sqrt(np.maximum(.0,x.std(1)*y.std(1)))
    new=warp(edges-d[:,None,:],Hi);cx=(new[:,0,0]+new[:,1,0])*.5;cy=(new[:,2,1]+new[:,3,1])*.5;size=np.c_[new[:,1,0]-new[:,0,0],new[:,3,1]-new[:,2,1]]
    geo=np.c_[cx,cy,size];ok&=np.all((geo[:,:2]>0)&(geo[:,:2]<WH)&(size>1),1);geo[~ok]=b[~ok]
    query=q.copy();query[:,1:5]=geo/S;pos=prob(query,mem[r]);neg=prob(query,mem[wrong]) if wrong else 0*pos
    row=np.c_[ok,np.full(len(q),f.geo['corr'][k]),cc,cent,g,m,tex,enough,np.linalg.norm(d/b[:,2:],axis=1),pos,neg];assert row.shape==(len(q),17) and np.isfinite(row).all();return row
def worker(job):
    n,q,refs,bad,th=job;idx=np.flatnonzero(q[:,5]>=th)
    if not refs or not len(idx):return idx[:0],np.empty((0,3,17))
    out=np.zeros((len(idx),3,17));assert n not in mem and all(r in mem and n!=r for r in refs)
    for j,r in enumerate(refs):
        if bad:assert bad[j] in mem and bad[j] not in refs
        out[:,j]=evidence(q[idx],f.lookup[n,r],r,bad[j] if bad else None)
    return idx,out
def get(tag,s,q,route):
    ns=s['val'];prior={}
    if tag!='TestFull':
        for u in csv.DictReader((Path(os.environ['G52'])/('links_'+tag+'.csv')).open(encoding='utf-8-sig')):
            n=u['image'];assert u['matched'].split('|')==[a[0] for a in s['refs'][n][:3]];prior[n]=u['random'].split('|')
        assert set(prior)=={n for n in ns if s['refs'][n]}
    jobs=[(n,x,[a[0] for a in s['refs'][n][:3]],prior.get(n),.010 if route else .055) for n,x in zip(ns,q,strict=True)];now=time.monotonic()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:out=list(pool.map(worker,jobs,chunksize=10))
    i=np.repeat(np.arange(len(ns)),[len(j) for j,v in out]);idx=np.concatenate([j for j,v in out]);z=np.vstack([v for j,v in out]);assert len(i)==len(z)==len(idx) and np.isfinite(z).all()
    print('evidence',tag,len(z),'pairs',int((z[:,:,0]>0).sum()),'sec',round(time.monotonic()-now,1),flush=True);return i,idx,z
def get_bank(tag):
    if tag!='TestFull':
        lib,p,ema,_=read_pair(tag,20);s=split(tag);return s,lib,p,ema
    import source58 as src
    names,n,z,p,info=src.data(tag,False);s=b.roster(tag);assert names[n:]==s['val'] and n==2000
    q=src.st.base(src.torch.from_numpy(z['l'][:n]),src.torch.from_numpy(z['b'][:n]));ix={k:i for i,k in enumerate(names[:n])};assert len(ix)==n and set(ix)==set(s['train']);lib=q[[ix[k] for k in s['train']]];return s,lib,p,info['ema']
def downstream(tag,ns):
    root=Path(os.environ['G62']);assert tag in ('Hard','TestFull')
    if tag=='Hard':
        path=Path(os.environ['CACHE62'])/'Route_TF32.npz';assert sha(path)==read(root/'Route_TF32/receipt.json')['arms']
        with np.load(path) as a:assert ns==a['names'].tolist();return a['expert'],sha(path)
    path,=[Path(row['path']) for row in csv.DictReader((root/'archives.csv').open(encoding='utf-8-sig')) if row['split']=='test'];key=sha(path);assert key==read(root/'exported.json')['paths'][str(path)];return zipread(path,ns),key
def ramp(x,low,high):return np.clip((x-low)/(high-low),0,1)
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
def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    for u in (D/'frozen.sha256').read_text().splitlines():
        h,p=u.split('  ');assert sha(D/p)==h,p
def run(tag):
    check();s,lib,p,ema=get_bank(tag);ns=s['val'];lab=init(s,lib);cases=[(tag,p,False,ema)]
    if tag in ['Hard','TestFull']:
        q,h=downstream(tag,ns);cases.append(('Route' if tag=='Hard' else 'TestRoute',q,True,h))
    for kind,q,route,key in cases:
        path=C/(kind+'_features.npz');note=D/(kind+'_features.json');source=dict(ema=ema,base=key,targets=lab,roster=hashlib.sha256(repr(s).encode()).hexdigest(),code=sha(D/'frozen.sha256'))
        if not note.exists():
            i,j,z=get(tag,s,q,route);atomic(path,lambda fd:np.savez_compressed(fd,names=ns,i=i,j=j,z=z));dump(note,dict(inputs=source,sha=sha(path)))
        rec=read(note);assert rec['inputs']==source and rec['sha']==sha(path)
        with np.load(path) as a:assert ns==a['names'].tolist();i,j,z=a['i'],a['j'],a['z']
        arms,coverage,stat=summarize(q,i,j,z,route,tag,kind);table(D/(kind+'_coverage.csv'),coverage);active=np.array([bool(s['refs'][n]) for n in ns]);assert active[i].all() and all(np.array_equal(v[~active],q[~active]) for v in arms.values());print(kind,stat,coverage[0],flush=True)
        if tag=='TestFull':
            dump(D/(kind+'_unlabeled.json'),dict(cache=rec,summary=stat,coverage=sha(D/(kind+'_coverage.csv')),test_labels=False));continue
        compare(D,C,kind,tag,ns,arms,KEY,dict(**source,cache=rec['sha'],**stat),['teacher','geometric','wrong','wrong_reference','confirm','refute'])
if __name__=='__main__':run(sys.argv[1])
