"""Frozen G58. Single-view and Route do not share scores, only a detector token bank."""
from memory58 import *
from paired57 import compare
KEY='roi_guard'
def guarded(a,p):
    i,j=a[:,:2].T.astype(int);mask=(a[:,8]>0)&(a[:,6]>.68)
    for k in range(len(p)):
        r=np.flatnonzero(i==k);idx=j[r];v=ov(p[k,idx],p[k]);mask[r]&=~((v>.52)&(np.arange(100)<idx[:,None])).any(1)
    return mask
def shuffle(info):
    q=info.copy();yes=q['yes'].copy();c=q['labels'];rng=np.random.default_rng(5858)
    for k in range(12):yes[c==k]=rng.permutation(yes[c==k])
    for k in range(12):assert yes[c==k].sum()==q['yes'][c==k].sum()
    q['yes']=yes;return q
def infer(z,t,n,p,route=False,controls=True):
    info=prepare(z,t,n,p,route);assert info['s'].max()<n and info['z'][:,2].min()>=n
    a,s=retrieve(info);mask=guarded(a,p);c=a[:,4].astype(int);raw=deltas(a,s);d=raw['roi']*mask;out={'base':p,KEY:shift(p,a,d),'common':shift(p,a,d*(~np.isin(c,RARE)))}
    if controls:
        w,u=retrieve(shuffle(info));assert np.array_equal(a,w);out.update(wrong=shift(p,a,deltas(a,u)['roi']*mask),query=shift(p,a,raw['query']*mask),joint=shift(p,a,raw['joint']*mask),unguarded=shift(p,a,raw['roi']))
        strength=np.clip((a[:,6]-.40)/.40,0,1)*np.clip(a[:,7]/.12,0,1)*np.clip((.87-a[:,5])/.46,0,1)*mask;out['pos']=shift(p,a,np.clip((s[:,1,1,0]-.6)*2.,0,1)*strength);out['amb']=shift(p,a,-np.clip((s[:,0,1,0]-.6)*2.,0,1)*strength)
    diag=dict(token_rows=int(len(a)),eligible=int(mask.sum()),positive=int((d>0).sum()),negative=int((d<0).sum()),classes=np.bincount(c[d!=0],minlength=12).tolist(),gal_pos=int(info['yes'].sum()),gal_amb=int((~info['yes']).sum()))
    return out,diag
def check():
    for line in (D/'frozen.sha256').read_text().splitlines():
        h,p=line.split('  ');assert sha(D/p)==h,p
def main(tag,dev):
    check();names,n,z,p,meta=data(tag,dev);ns=names[n:];t=token(z);exp=[(tag,p,False)]
    if tag=='Hard':exp.append(('Route',baseline('val',ns)[1],True))
    for label,base,route in exp:
        kind=label+('_TF32' if dev else '');arms,diag=infer(z,t,n,base,route);print(kind,diag,flush=True)
        if dev:
            with np.load(C/(label+'_dev.npz')) as f:
                a=f['a'];s=f['s'];np.testing.assert_array_equal(arms[KEY],shift(f['p'],a,deltas(a,s)['roi']*guarded(a,f['p'])))
        compare(D,C,kind,tag,ns,arms,KEY,dict(**meta,**diag),['wrong','unguarded','query','pos'])
if __name__=='__main__':main(sys.argv[1],'--dev' in sys.argv)
