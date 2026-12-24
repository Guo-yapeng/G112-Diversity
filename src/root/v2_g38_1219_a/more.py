"""Expanded automatic retrieval. Frame indices only nominate pairs. All pairs must pass the same SIFT and geometry checks."""
import support as s
from support import names,fold,sc,D,sift,transform,Pool,np,time,json
import re
def key(n):
    if n.split('.')[0].isdigit():return n[-3:]+str(len(n)),int(n.split('.')[0])
    if n.startswith('shuming_'):return 'shuming',int(n.split('_')[1])
    m=re.search(r'(\d{6}_\d{3})(?:_suppl)?_(\d{8})\.png$',n)
    if m:return m[1],int(m[2])
    return n,0
keys=[key(n) for n in names]
train=np.array([fold[n]!=0 for n in names[:2000]])
def get(i):
    test=i>=2000
    eligible=(np.arange(2000)!=i)
    first,d=keys[i]
    near=[(abs(b-d),j) for j,(a,b) in enumerate(keys[:2000]) if a==first and i!=j]
    limit=120 if '_' in first else 14
    ordered=np.argsort(-sc[i])
    initial=[int(j) for j in ordered if eligible[j] and sc[i,j]>.185][:6]
    top={int(j) for v,j in sorted(near)[:7] if v<=limit}
    top.update([int(j) for j in ordered if eligible[j] and sc[i,j]>.165][:10])
    if not test:
        top.update([int(j) for j in ordered if train[j] and sc[i,j]>.165][:10])
    top=sorted(top-set(initial))
    support=[t for j in top if (t:=transform(i,j)) is not None]
    return dict(name=names[i],support=support)
if __name__=='__main__':
    t=time.time()
    with Pool(12) as pool:
        s.points=list(pool.map(sift,range(len(names))))
        for typ,idx in [('test',range(2000,3000)),('val',[i for i,n in enumerate(names[:2000]) if fold[n]==0])]:
            ans=list(pool.map(get,idx))
            old=json.loads((D/(typ+'_support.json')).read_bytes())
            assert [r['name'] for r in ans]==[r['name'] for r in old]
            f=lambda r:any(s['corr']>.58 for s in r['support'])
            print(typ,len(ans),sum(f(r) for r in ans),sum(f(r) and not f(b) for r,b in zip(ans,old)),time.time()-t,flush=True)
            (D/(typ+'_more.json')).write_text(json.dumps(ans,separators=(',',':'),allow_nan=False))
