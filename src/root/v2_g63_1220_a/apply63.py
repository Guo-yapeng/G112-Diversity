from fit63 import *
from core49 import assign,sort
from scipy.special import expit,logit
from paired57 import compare
KEY='adapt'
def inputs(tag):
    tr,ns=roster(tag);_,p,ema,_=read_pair(tag,20);arms={tag:p};meta=dict(ema=ema);flags=[False]
    if tag=='Hard':
        path=Path(os.environ['CACHE62'])/'Route_TF32.npz';r=read(Path(os.environ['G62'])/'Route_TF32/receipt.json');assert r['arms']==sha(path)
        with np.load(path) as z:
            assert z['names'].tolist()==ns and np.array_equal(baseline('val',ns)[1],z['plain']);arms['Route']=z['expert'];meta['route']=r['arms'];flags.append(True)
    return ns,arms,flags,meta
def predict(tag,ns,arms,flags,meta,full=False):
    net,rec=load(tag);items=evaljobs(arms,flags);modes=['all'] if full else ['all','rgb','no_ir','no_d'];out={};path=C/(tag+'_residuals.npz');note=D/tag/'residuals.json'
    info=dict(plan=pinned('frozen.sha256'),weight=rec['sha'],original={k:hashlib.sha256(np.ascontiguousarray(v)).hexdigest() for k,v in arms.items()},source=meta,modes=modes)
    if note.exists():
        state=read(note);assert state['inputs']==info and state['sha']==sha(path)
    else:
        x,z,idx,h=stream(ns,items,'test' if full else 'val',workers=3);start=time.monotonic();assert np.array_equal(idx,np.vstack([t for q,t in items]))
        for mode in modes:
            out[mode]=infer(net,x,z,mode);print(tag,mode,len(x),'sec',round(time.monotonic()-start,1),'mean delta',round(float(np.abs(out[mode][:,:4]).mean()),5),'sigma',round(float(out[mode][:,4:8].mean()),5),flush=True)
        assert all(np.array_equal(out[k][:128],infer(net,x[:160],z[:160],k)[:128]) for k in modes)
        atomic(path,lambda f:np.savez_compressed(f,idx=idx,names=ns,**out));dump(note,dict(inputs=info,raw=h,n=len(x),sha=sha(path)))
    with np.load(path) as z:
        assert z['names'].tolist()==ns;idx=z['idx'];assert np.array_equal(idx,np.vstack([t for q,t in items]));out={k:z[k] for k in modes}
    return idx,out,sha(path)
def move(q,i,j,d):
    # Do not clip a coordinate to a different image, move a class, or alter a score.
    y=q.copy();x=q[i,j];a=corners(x);scale=np.tile(x[:,3:5],(1,2));w=(a+scale*d).clip(0,1);size=w[:,2:]-w[:,:2];ok=(size>1.e-6).all(1)&(np.abs(d).max(1)>1e-9);new=np.c_[(w[:,:2]+w[:,2:])*.5,size];y[i[ok],j[ok],1:5]=new[ok];assert np.array_equal(y[:,:,[0,5]],q[:,:,[0,5]]) and np.isfinite(y).all() and np.all(y[:,:,3:5]>0);return y
def offsets(v,q,route):
    dv,sig,asym,single=np.split(v.astype('d'),4,axis=1);score=q[:,5:6];rel=np.clip((.115-sig)/.064,.08,1)*np.exp(-asym*9.);mass=np.clip((1.15-score)/.62,.58,1.);fac=(.27 if route else .46);return (fac*dv*rel*mass).clip(-.043,.043)
def variants(p,idx,out,k,route):
    keep=idx[:,0]==k;i,j=idx[keep,1:].T;z={a:u[keep] for a,u in out.items()};v=z['all'];m=p[i,j];d=offsets(v,m,route);s=m[:,5];w=.27 if route else .46;arms=dict(base=p,adapt=move(p,i,j,d));
    if 'rgb' in z:
        for code in ('rgb','no_ir','no_d'):arms[code]=move(p,i,j,offsets(z[code],m,route))
        for name,u in [('reverse',-d),('half',d*.5),('direct',w*v[:,:4]),('single',w*v[:,12:16]),('large',d*1.8)]:arms[name]=move(p,i,j,u.clip(-.075,.075))
        def rank(q):
            a=q.copy();u=(.074-v[:,4:8].mean(1)-.40*v[:,8:12].mean(1));adj=(u*10.).clip(-.50,.50)*np.clip((.87-s)/.45,0,1)*(~np.isin(m[:,0],[7,11]));where=adj!=0;a[i[where],j[where],5]=expit(logit(s[where].clip(1.e-7,1.-1.e-7))+adj[where]);return sort(a)
        arms['rank']=rank(p);arms['both']=rank(arms['adapt'])
    info=dict(chips=len(i),eligible=int((np.abs(d).max(1)>1.e-9).sum()),mean_shift=float(np.abs(d).mean()),peak_shift=float(np.abs(d).max()))
    return arms,info
def run(tag):
    pinned('frozen.sha256');ns,queries,flags,meta=inputs(tag);idx,out,file=predict(tag,ns,queries,flags,meta);print('predict complete',tag,file,flush=True)
    for k,(name,p) in enumerate(queries.items()):
        arms,info=variants(p,idx,out,k,flags[k]);print(name,info,flush=True);compare(D,C,name,tag,ns,arms,KEY,dict(**meta,**info,cache=file),['rgb','no_ir','no_d','direct','reverse','half','both'],False)
if __name__=='__main__':run(sys.argv[1])
