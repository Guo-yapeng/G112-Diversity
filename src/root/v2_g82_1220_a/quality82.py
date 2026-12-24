"""Train-split quality tiers for independent query template detections. Never transfer annotation geometry."""
import combine81 as c
import local68 as l
from chips80 import os,sys,np,sha,read,dump,table,Path,RARE,corners,sig,gt,validation,atomic
from paired57 import compare
from risk80 import sizes
D=Path(os.environ['G82']);C=Path(os.environ['CACHE82']);ARMS=['tier','no_quality','low_tier','shuffle','flow','peak','reverse','center','shape','bold','all']
def check():
    c.check('frozen.sha256');c.check()
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,name=row.split('  ');assert sha(D/name)==h,name
    return sha(D/'frozen.sha256')
def learn(names,lib):
    # Only a discrete training target code survives, with no x/y/width/height offsets, IDs or GT coordinates.
    ov=np.vstack([l.ov(p,gt(n,'v2')).max(1,initial=0) for p,n in zip(lib,names,strict=True)]);tier=np.digitize(ov,[.52,.70,.80,.89]);return tier.astype('i1')
def attach(tag,ns):
    tracks,r=c.load(tag,ns);s,lib,_,ema=l.get_bank(tag);tr=s['train'];assert s['val']==ns and not set(ns)&set(tr) and sig(lib)==r['meta']['proposals'] and ema==r['meta']['ema'];tier=learn(tr,lib);ix={n:i for i,n in enumerate(tr)};extra=[];ties=0;total=0
    for n,a in zip(ns,tracks,strict=True):
        z=np.zeros(len(a),dtype='i1')
        for k,(ref,*_) in enumerate(s['refs'][n][:3]):
            assert ref in ix and ref!=n;ii=ix[ref];m=np.flatnonzero(a[:,1]==k);b=a[m];h=(b[:,2:3]==lib[ii,:,0])&(b[:,7:8]==lib[ii,:,5]);assert (h.sum(1)>0).all();ids=h.argmax(1);ok=h.sum(1)==1;ties+=int((~ok).sum());z[m[ok]]=tier[ii,ids[ok]];total+=len(m)
        assert np.all((z!=0)|(a[:,8]!=1)) or ties>0;z[a[:,8]!=1]=0;extra.append(z)
    assert total==sum(map(len,tracks)) and ties<max(5,.005*total);z=np.concatenate(extra);p=z.copy();v=np.vstack(tracks);rng=np.random.default_rng(82031);bins=np.digitize(v[:,7],[.35,.5,.65,.80]);
    for j in range(12):
        for k in range(5):
            m=(v[:,2]==j)&(bins==k)&(z>0);p[m]=rng.permutation(z[m]);assert np.array_equal(np.sort(p[m]),np.sort(z[m]))
    seq=np.split(p,np.cumsum(list(map(len,tracks)))[:-1]);return [np.c_[a,u,w] for a,u,w in zip(tracks,extra,seq,strict=True)],dict(source=r['sha'],tiers=sig(tier),tier_counts=np.bincount(z,minlength=5).tolist(),ties=ties,ema=ema,query_labels=False)
def updates(p,a,mode):
    b=a[:,2:8].copy();b[:,1:5]=a[:,3:7]*.72+a[:,20:24]*.28
    if mode=='peak':b[:,1:5]=a[:,3:7]
    if mode=='flow':b[:,1:5]=a[:,20:24]
    t=b[:,5];q=p[:,5];O=l.ov(p,b);pick=(O*(.20+np.sqrt(q))[:,None]).argmax(0);over=O[pick,np.arange(len(a))];vis=c.confidence(a);tier=a[:,25 if mode=='shuffle' else 24].astype(int)
    strength=np.array([0.,.00,.18,.68,1.])[tier]
    if mode=='no_quality':strength=(tier>0)*(.26+.56*l.ramp(t,.25,.78))
    if mode=='low_tier':strength=np.array([0.,1.,.72,.20,0.])[tier]
    w=strength*l.ramp(over,.33,.67)*l.ramp(vis,.15,.79)*(.76+.24*l.ramp(t,.20,.64))
    # More than one teacher may support a peak, without allowing the same teacher twice.
    sel=np.zeros((len(p),3));j=a[:,1].astype(int);np.maximum.at(sel,(pick,j),w);w*=w==sel[pick,j];d=np.zeros((100,4));tot=np.zeros(100);np.add.at(tot,pick,w);np.add.at(d,pick,(b[:,1:5]-p[pick,1:5])*w[:,None]);d/=tot.clip(min=1.)[:,None]
    valid=(np.tril(l.ov(p,p),-1).max(1)<.55)&(q>.006)
    if mode!='all':valid&=~np.isin(p[:,0],RARE)
    w=valid*l.ramp(q,.006,.05)*(.68-.22*l.ramp(q,.35,.92));limit=np.tile(p[:,3:5],2)*[.13,.13,.21,.21];return np.clip(d,-limit,limit)*w[:,None]
def apply(p,d):
    x=p.copy();m=np.any(d!=0,1);x[m,1:5]+=d[m];z=corners(x[m]).clip(0,1);x[m,1:5]=np.c_[(z[:,:2]+z[:,2:])*.5,z[:,2:]-z[:,:2]];return x
def compose(p,bank,arms=ARMS):
    out={'base':p,**{k:p.copy() for k in arms}}
    for i,a in enumerate(bank):
        if not len(a):continue
        d=updates(p[i],a,'tier');variants=dict(tier=d,reverse=-d,center=d*[1,1,0,0],shape=d*[0,0,1,1],bold=1.45*d)
        for key in arms:out[key][i]=apply(p[i],variants[key] if key in variants else updates(p[i],a,key))
    m=np.isin(p[:,:,0],RARE);stats={}
    for key,x in out.items():
        assert np.array_equal(p[:,:,[0,5]],x[:,:,[0,5]]) and np.isfinite(x).all() and (x[:,:,3:5]>0).all() and corners(x).min()>-1e-9 and corners(x).max()<1+1e-9
        if key!='all':assert np.array_equal(p[m],x[m]);
        change=(p!=x).any(2);stats[key]=dict(rows=int(change.sum()),images=int(change.any(1).sum()),by_class=np.bincount(p[change,0].astype(int),minlength=12).tolist())
    return out,stats
def run(tag):
    check();ns,cases,meta=validation(tag);bank,r=attach(tag,ns);print('track quality',tag,r,flush=True)
    for name,p in cases.items():
        dest=D/name;dest.mkdir(exist_ok=True);v,s=compose(p,bank);print(name,s['tier'],flush=True);table(dest/'sizes.csv',sizes(ns,v));compare(D,C,name,tag,ns,v,'tier',dict(track=r,base=meta[name],changes=s),['no_quality','flow','peak','shuffle','bold','reverse'],False)
if __name__=='__main__':run(sys.argv[1])
