"""Hard OOF: compare downstream predictions on the identical image roster."""
from run62 import *
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def boot(job):
    key,y=job;return b.by_scene(ns,pred[key],y)
def group(job):
    k,mask=job;v=b.calc(ns,pred[k],mask=groups[mask]);r=b.calc(ns,pred[k],'official',mask=groups[mask]);return dict(model=k,group=mask,**b.summary(v),raw=100*r['map'])
def stress(dest,alt,name,source):
    global ns,pred,groups
    ns=split('Hard')['val'];rank,route=baseline('val',ns);p=Path(os.environ['CACHE58'])/'Route_TF32.npz';assert sha(p)==read(Path(os.environ['G58'])/'Route_TF32/receipt.json')['arms']
    with np.load(p) as z:
        assert z['names'].tolist()==ns and np.array_equal(z['base'],route);bank=z['roi_guard']
    pred={'G45':rank,'G49':route,'G58':bank,name:alt};scenes=b.scenes(ns);active=b.active('Hard',ns);freq=Counter(scenes);jpg=np.array([s.endswith('jpg') for s in ns]);groups=dict(all=np.ones(len(ns),bool),known=active,unknown=~active,jpg=jpg,png=~jpg)
    for k,count in freq.most_common(6):groups['drop_'+k]=scenes!=k
    jobs=[(k,y) for y in ('official','v2') for k in pred];assert len(ns)==667 and all(a.shape==(667,100,6) for a in pred.values())
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        blocks=dict(zip(jobs,pool.map(boot,jobs)));rows=list(pool.map(group,[(k,u) for u in groups for k in pred]))
    paired=[];cats=[]
    for other in ('G45','G49','G58'):
        for lab in ('official','v2'):
            a,ref=blocks[name,lab],blocks[other,lab];d=b.contrasts('Hard',a,ref);paired.extend(dict(arm=name,ref=other,labels=lab,**x) for x in d);print(name,other,lab,d[0],flush=True)
            for j in range(12):
                v=(a-ref)[:,j].mean(1);low,hi=np.quantile(v[1:],[.025,.975]);cats.append(dict(arm=name,ref=other,labels=lab,cls=j,label=met.CLASSES[j],delta=v[0],contribution=v[0]/12,lo=low,hi=hi))
    out={}
    for k,z in [('groups',rows),('paired',paired),('classes',cats)]:
        p=dest/('bridge_'+k+'.csv');table(p,z);out[p.name]=sha(p)
    dump(dest/'bridge.json',dict(code=sha(Path(__file__).resolve()),source=source,files=out,kind='Hard development only; G45/G49 previously trained OOF rerankers, no independent new test'))
if __name__=='__main__':
    check();p=C/'Route_TF32.npz';rec=read(D/'Route_TF32/receipt.json');assert rec['arms']==sha(p) and rec['plan']==sha(D/'frozen.sha256')
    with np.load(p) as z:
        assert z['names'].tolist()==split('Hard')['val'];stress(D,z[KEY],'G62',sha(p))
