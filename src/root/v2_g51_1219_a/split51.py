"""Fixed gallery and image-only matching. No labels, detector weights or outputs imported."""
from graph51 import *
import graph51 as g
with np.load(D/'features.npz') as f:
    assert f['names'].tolist()==names
    X=f['x']
data=json.loads((D/'geometry.json').read_bytes());assert data['names']==names
rows=data['rows'];assert [u['i'] for u in rows]==list(range(3000))
ALL=np.arange(2000);TEST=np.arange(2000,3000);YES=np.ones(2000,bool)
HARD=np.where(~train)[0];RANDOM=np.sort(np.random.default_rng(5102).choice(2000,667,False))
def gallery(v):return ~np.isin(ALL,v)
def table(file,rs):
    with (D/file).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
def design():
    # Approximate gallery during design only; final masks rechecked with exact reranking.
    sim=np.full((3000,20),2000,int);near=np.full((3000,14),2000,int);co=np.zeros((3000,2001),np.float32)
    for i,row in enumerate(rows):
        a,b=orders(i);sim[i,:len(a[:20])]=a[:20];near[i,:len(b[:14])]=b[:14]
        for j,c,k in row['refs']:co[i,j]=c
    ids=np.arange(3000)[:,None];cs=co[ids,sim];cn=co[ids,near]
    bas=X[:,1:];target=bas[TEST];z=(bas-target.mean(0))/target.std(0)
    moments=np.column_stack([z,(z*z-1)*.4,*[(bas<=np.quantile(target,f,axis=0)).astype(float)*.5 for f in (.25,.5,.75)]])
    def desc(v,mask):
        lib=np.r_[mask,False];a,b=sim[v],near[v];ma=lib[a];mb=lib[b]
        ma&=np.cumsum(ma,1)<=10;mb&=np.cumsum(mb,1)<=7
        peak=np.maximum((cs[v]*ma).max(1),(cn[v]*mb).max(1))
        # Density proxy: appearance count, plus nearest-frame support if appearance is absent.
        many=np.maximum(((cs[v]>0)&ma).sum(1),((cn[v]>0)&mb).sum(1))
        return np.r_[(peak>0).mean()*8, (peak>.80).mean()*1.5, (peak>.95).mean(),(many>=3).mean(),(many>=7).mean(),moments[v].mean(0)]
    goal=desc(TEST,YES);rng=np.random.default_rng(5103)
    png,jpg=[np.where(X[:2000,0]==t)[0] for t in (0,1)];n=round(667*X[TEST,0].mean())
    v=np.r_[rng.choice(jpg,n,False),rng.choice(png,667-n,False)];mask=gallery(v)
    def obj():return float(np.square(desc(v,mask)-goal).sum())
    best=score=obj();keep=v.copy();print('initial',score,flush=True)
    for i in range(7200):
        pos=rng.integers(len(v));pool=jpg if pos<n else png
        new=rng.choice(pool[mask[pool]]);old=v[pos];v[pos]=new;mask[old]=True;mask[new]=False
        val=obj();temp=.0003*(1-i/7200)**3
        if val<score or rng.random()<np.exp((score-val)/temp):
            score=val
            if val<best:best=val;keep=v.copy()
        else:v[pos]=old;mask[new]=True;mask[old]=False
    print('best',best,'supported',desc(keep,gallery(keep))[0]/8,flush=True)
    return np.sort(keep)
def main():
    v=design();splits={'Hard':HARD,'Random':RANDOM,'Distribution':v}
    specs={k:(s,gallery(s)) for k,s in splits.items()}
    specs['TestFull']=(TEST,YES)
    for k,s in splits.items():specs['Test'+k]=(TEST,gallery(s))
    # Cover both validation and leave-self-out training galleries for future feature-only experiments.
    wanted=[set() for _ in names];cached=[{j:(c,k) for j,c,k in r['refs']} for r in rows]
    for tag,(which,lib) in specs.items():
        for i in (ALL if tag in splits else which):wanted[i].update(candidates(i,lib))
    missing=[(i,j) for i,r in enumerate(rows) for j in sorted(wanted[i]-set(r['checked']))]
    need=sorted({i for pair in missing for i in pair});print('extra geometry',len(missing),len(need),flush=True)
    if missing:
        with Pool(9) as pool:
            g.points=dict(zip(need,pool.map(sift,need)))
            for (i,j),u in zip(missing,pool.map(lambda ij:transform(*ij),missing)):
                if u is not None:cached[i][j]=tuple(u[1:])
    out=[];strata=[]
    for tag,(which,lib) in specs.items():
        ti=ALL[lib];tn=[names[i] for i in ti];vn=[names[i] for i in which]
        assert not set(tn)&set(vn);assert len(set(tn))==len(tn) and len(set(vn))==len(vn)
        groups={meta[n][0] for n in tn};vs={meta[n][0] for n in vn if n in meta}
        if tag in splits:assert (len(tn),len(vn))==(1333,667)
        if tag=='Hard':
            roster=json.loads((D.parent/'v2_g28_1219_a/B/roster.json').read_bytes());assert roster['train']==tn and roster['val']==vn and not groups&vs
        refs={};cov=[];cor=[];valid=set(vn);libset=set(tn)
        for i in (ALL if tag in splits else which):
            hit=[[names[j],float(c),int(k)] for j,(c,k) in sorted(cached[i].items()) if j in candidates_cached(i,lib,tag)]
            hit.sort(key=lambda u:(-u[1],-u[2],u[0]));n=names[i]
            assert all(u[0] in libset and u[0]!=n and u[1]>=.58 and u[2]>=15 for u in hit)
            refs[n]=hit
            if n not in valid:continue
            cov.append(len(hit));cor.append(hit[0][1] if hit else 0)
            strata.append(dict(split=tag,image=n,scene=meta.get(n,('',))[0],shared=meta[n][0] in groups if n in meta else '',nref=len(hit),best=hit[0][0] if hit else '',corr=cor[-1],**dict(zip(['jpg','brightness','contrast','ir','depth'],X[i]))))
        cov=np.array(cov);cor=np.array(cor)
        s=dict(split=tag,train=len(tn),val=len(vn),scenes=len(vs) if vs else '',shared_scenes=len(groups&vs) if vs else '',shared_images=sum(meta[n][0] in groups for n in vn) if vs else '',supported=int((cov>0).sum()),rate=float((cov>0).mean()),edges=int(cov.sum()),many3=float((cov>=3).mean()),many7=float((cov>=7).mean()),corr80=float((cor>.8).mean()),corr95=float((cor>.95).mean()),train_jpg=int(X[ti,0].sum()),**dict(zip(['jpg','brightness','contrast','ir','depth'],X[which].mean(0))))
        out.append(s);print(tag,str(s),flush=True)
        if tag=='TestFull':assert (s['supported'],s['edges'])==(803,4377)
        dump(tag+'.json',dict(summary=s,train=tn,val=vn,refs=refs))
    table('split_summary.csv',out);table('strata.csv',strata)
_cache={}
def candidates_cached(i,lib,tag):
    if (i,tag) not in _cache:_cache[i,tag]=candidates(i,lib)
    return _cache[i,tag]
if __name__=='__main__':main()
