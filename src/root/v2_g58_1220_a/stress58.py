"""Frozen transfer to the historical best Rank and current Route (development Hard only)."""
from rerank58 import *
import audit51 as b
import csv
from probe55 import table
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def calc(item):
    model,lab=item;return b.by_scene(ns,allpred[model],lab)
def sub(item):
    model,key=item;s=b.calc(ns,allpred[model],mask=groups[key]);return dict(model=model,subset=key,**b.summary(s))
def main():
    global allpred,ns,groups
    check();names,n,z,p,meta=data('Hard',True);ns=names[n:];t=token(z);rank,route=baseline('val',ns);ar,_=infer(z,t,n,rank,True,False);at,_=infer(z,t,n,route,True,False);receipt=read(D/'Route_TF32/receipt.json');file=C/'Route_TF32.npz';assert sha(file)==receipt['arms']
    with np.load(file) as r:
        assert ns==r['names'].tolist()
        for arm,a in at.items():np.testing.assert_array_equal(r[arm],a)
    allpred={'G45':rank,'G49':route,'G45memory':ar[KEY],'G58':at[KEY],'G58common':at['common']};pairs=[('G45memory','G45'),('G58','G45'),('G58','G49'),('G58common','G49')]
    scenes=b.scenes(ns);freq=Counter(scenes);has=b.active('Hard',ns);isjpg=np.array([n.endswith('jpg') for n in ns]);groups=dict(all=np.ones(len(ns),bool),known=has,unknown=~has,jpg=isjpg,png=~isjpg)
    for k,_ in freq.most_common(6):groups['drop_'+k]=scenes!=k
    labs=['official','v2'];tasks=[(name,lab) for lab in labs for name in allpred]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        blocks=dict(zip(tasks,pool.map(calc,tasks)));subsets=list(pool.map(sub,[(model,key) for key in groups for model in allpred]))
    rows=[];classrows=[]
    for tag,h in pairs:
        for label in labs:
            a,c=blocks[tag,label],blocks[h,label];delta=b.contrasts('Hard',a,c);rows.extend(dict(arm=tag,ref=h,labels=label,**d) for d in delta);print(tag,h,label,delta[0],flush=True)
            for k in range(12):
                diff=(a-c)[:,k,:].mean(1);lo,hi=np.quantile(diff[1:],[.025,.975]);classrows.append(dict(arm=tag,ref=h,labels=label,cls=k,category=met.CLASSES[k],delta=diff[0],contribution=diff[0]/12,lo=lo,hi=hi))
    for name,v in [('paired',rows),('groups',subsets),('classes',classrows)]:table(D/('transfer_'+name+'.csv'),v)
    assert abs(next(q['delta'] for q in rows if q['arm']=='G58' and q['ref']=='G49' and q['metric']=='map' and q['labels']=='v2')-receipt['primary']['delta'])<1.e-10
    dump(D/'transfer.json',dict(origin=sha(file),plan=sha(D/'frozen.sha256'),stats={p.name:sha(p) for p in D.glob('transfer_*.csv')},source=sha(Path(__file__).resolve()),note='Held-out images from Hard, not an estimate of test performance.'))
if __name__=='__main__':main()
