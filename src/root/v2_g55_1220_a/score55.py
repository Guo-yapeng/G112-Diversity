"""G55 held-out evaluation. Freeze predictions before any label-based comparison."""
import os,sys,time,csv,hashlib,json,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from gate55 import loader,diagnostic,split,read_pair,D,sha,dump,read,atomic
from flow55 import C
from probe55 import table
from fuse55 import ARMS,infer
from report54 import b,grouped,hit_table,met
from score50 import baseline
PAIRS=[(a,'base') for a in ARMS[1:]]+[('fusion',a) for a in ['global','wrong','fixed','rank','loc']]+[('combined','fusion')]
def measure(k):
    p=pred[k];v=b.calc(ns,p);raw=b.calc(ns,p,'official');cs=b.classes(v);changed=int(np.any(p!=pred['base'],axis=(1,2)).sum());common=float(np.mean([u['ap'] for u in cs if u['cls'] not in [7,11]]))
    row=dict(arm=k,**b.summary(v),raw_map=100*raw['map'],raw75=100*raw['ap75'],map_excl_7_11=common,changed=changed)
    print(dest.name,k,*[round(row[m],5) for m in ['map','raw_map','ap75','map_excl_7_11']],changed,flush=True)
    return row,[dict(arm=k,**q) for q in cs]
def boot(pair):return b.by_scene(ns,pred[pair[0]],pair[1])
def hit(arm):return [dict(arm=arm,**q) for q in hit_table(tag,ns,pred['base'],pred[arm])]
def group(arm):return [dict(arm=arm,**q) for q in grouped(tag,ns,pred[arm])]
def stage(name,p,models,lib,neg,ema):
    global dest,pred
    dest=D/name;dest.mkdir(exist_ok=True);out=C/(name+'_arms.npz');act=b.active(tag,ns)
    assert len(ns)==667 and len(set(ns))==667 and not set(ns)&set(split(tag)['train'])
    pred=infer(ns,p,models,lib,neg);assert list(pred)==ARMS and np.array_equal(pred['base'],p)
    for k,q in pred.items():assert np.array_equal(q[~act],p[~act])
    if not out.is_file():atomic(out,lambda h:np.savez_compressed(h,names=ns,**pred))
    with np.load(out) as z:
        assert z['names'].tolist()==ns
        for k,q in pred.items():assert np.array_equal(q,z[k])
    if (dest/'receipt.json').is_file():
        old=read(dest/'receipt.json');assert old['arms']==sha(out) and old['plan']==sha(D/'frozen.sha256') and old['ema']==ema and all(sha(dest/k)==v for k,v in old['files'].items());print(name,'already verified');return
    table(dest/'held_quality.csv',diagnostic(ns,models,lib));tasks=[(k,'v2') for k in pred]+[('base','official'),('fusion','official')]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        vals=list(pool.map(measure,pred.keys()));boots=dict(zip(tasks,pool.map(boot,tasks)));hits=sum(pool.map(hit,['fusion','loc','rank','recover','combined','fixed']),[]);groups=sum(pool.map(group,['base','fusion','global','fixed']),[])
    results={q['arm']:q for q,_ in vals};table(dest/'scores.csv',list(results.values()));table(dest/'categories.csv',sum([cs for _,cs in vals],[]));table(dest/'hits.csv',hits);table(dest/'groups.csv',groups)
    rows=[]
    for label,pairs in [('v2',PAIRS),('official',[('fusion','base')])]:
        for a,h in pairs:
            vals=b.contrasts(tag,boots[a,label],boots[h,label]);m='map' if label=='v2' else 'raw_map'
            assert abs(results[a][m]-results[h][m]-vals[0]['delta'])<1e-8
            rows.extend(dict(arm=a,ref=h,labels=label,**r) for r in vals)
    table(dest/'paired.csv',rows);rec=dict(name=name,split=tag,plan=sha(D/'frozen.sha256'),ema=ema,arms=sha(out),gate=sha(D/tag/'gate.npz'),files={f.name:sha(f) for f in dest.glob('*.csv')},primary=rows[0],official=rows[-4],base=results['base'],fusion=results['fusion']);dump(dest/'receipt.json',rec);print(name,'primary',rows[0],flush=True)
def check_plan():
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,p=row.split('  ');assert sha(D/p)==h,p
def main(phase):
    global ns,tag
    tag=phase;check_plan();met.self_test();s,p,ema,models,lib,neg=loader(tag);ns=s['val'];stage(tag,p,models,lib,neg,ema)
    if tag=='Hard':stage('Route',baseline('val',ns)[1],models,lib,neg,ema)
if __name__=='__main__':main(sys.argv[1])
