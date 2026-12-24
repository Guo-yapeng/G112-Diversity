"""Read frozen outputs only. All effect sizes are paired, in percentage points."""
import sys,multiprocessing as mp,csv
from concurrent.futures import ProcessPoolExecutor
from report54 import b,grouped,hit_table,table,met,read_pair
from data54 import *
from memory54 import provenance,SEEDS,t

ARMS=['base','direct_loc','random_loc','prior_loc','direct_class','direct_both','paired_loc','local','joint','with_loc','with_class']+['direct_loc_'+str(k) for k in SEEDS]
PAIRS=[('direct_loc','base'),('direct_loc','random_loc'),('direct_loc','prior_loc'),('prior_loc','base'),('random_loc','base'),('direct_class','base'),('direct_both','base'),('paired_loc','base'),('local','base'),('joint','local'),('joint','base'),('with_loc','local'),('with_class','local')]

def readout(tag,smoke):
    ns=split(tag)['val'];act=b.active(tag,ns)
    if smoke:
        path=t.D/'outputs/G28.npz';check(tag=='Hard' and digest(path)=='3be85fdedbd79ba2c3c40464444504cf32eeda19adb8a9fd9cd9e96e486a2681','legacy control')
        with np.load(path) as f:
            check(f['names'].tolist()==ns,'control order');p={'base':f['base'],'legacy_cross_loc':f['cross_loc']}
    else:
        path=C/tag/'memory.npz';q=r.read(D/tag/'memory_eval.json');check(q['plan']==provenance(tag) and q['sha256']==digest(path),'unverified memory')
        with np.load(path) as f:
            check(f['names'].tolist()==ns and set(f.files)==set(ARMS+['names']),'incomplete arms');p={a:f[a] for a in ARMS}
        np.testing.assert_allclose(p['base'],read_pair(tag,20)[1],atol=1.3e-7,rtol=0)
        check(q['support']['retrieved']==int(act.sum()),'wrong support')
    for k,x in p.items():
        check(x.shape==(667,100,6) and np.isfinite(x).all() and (np.diff(x[...,5],axis=1)<=0).all(),'invalid '+k)
        other='local' if k in ('local','joint','with_loc','with_class') else 'base'
        check(np.array_equal(x[~act],p[other][~act]),'changed unsupported frames: '+k)
        if k in ['direct_loc','random_loc','prior_loc','paired_loc'] or k.startswith('direct_loc_'):
            check(np.array_equal(x[:,:,[0,5]],p['base'][:,:,[0,5]]),'rank drift '+k)
    return ns,p,digest(path)

def score(k):
    x=pred[k];m=b.calc(names,x);raw=b.calc(names,x,'official');cs=b.classes(m);z=np.array([u['ap'] for u in cs]);check(len(z)==12 and np.isfinite(z).all(),'missing class')
    row=dict(arm=k,**b.summary(m),raw_map=100*raw['map'],raw75=100*raw['ap75'],map_excl_7_11=float(np.delete(z,[7,11]).mean()),changed=int((abs(x-pred['base']).max((1,2))>1.e-7).sum()))
    group=grouped(split_name,names,x) if k in ('base','direct_loc','legacy_cross_loc','prior_loc','random_loc','joint') else []
    print(split_name,k,'mAP',round(row['map'],5),'AP75',round(row['ap75'],5),flush=True)
    return row,[dict(arm=k,**c) for c in cs],[dict(arm=k,**c) for c in group]

def boot(job):
    arm,lab=job;return b.by_scene(names,pred[arm],lab)

def main(tag,smoke=False):
    global names,pred,split_name
    split_name=tag;names,pred,sha=readout(tag,smoke);met.self_test()
    pairs=[('legacy_cross_loc','base')] if smoke else PAIRS;primary=pairs[0][0];dest=(D/'control' if smoke else D/tag)/'P1';dest.mkdir(exist_ok=True)
    tasks=[(a,'v2') for a in sorted(set(x for pair in pairs for x in pair))]+[(primary,'official'),('base','official')]
    with ProcessPoolExecutor(3 if smoke else 6,mp_context=mp.get_context('fork')) as pool:
        outs=list(pool.map(score,list(pred)));boots=dict(zip(tasks,pool.map(boot,tasks)))
    table(dest/'scores.csv',[x for x,_,_ in outs]);table(dest/'categories.csv',[c for _,cs,_ in outs for c in cs]);table(dest/'groups.csv',[c for _,_,g in outs for c in g])
    results={q['arm']:q for q,_,_ in outs};rows=[]
    for lab,ab in [('v2',pairs),('official',pairs[:1])]:
        for arm,ref in ab:
            d=b.contrasts(tag,boots[arm,lab],boots[ref,lab]);field='map' if lab=='v2' else 'raw_map'
            check(abs(d[0]['delta']-(results[arm][field]-results[ref][field]))<1.e-9,'bootstrap point estimate')
            rows.extend(dict(arm=arm,ref=ref,labels=lab,**q) for q in d)
    table(dest/'paired.csv',rows);table(dest/'hits.csv',hit_table(tag,names,pred['base'],pred[primary]))
    if smoke:
        with (t.D/'paired.csv').open(encoding='utf-8-sig') as f:hist=[q for q in csv.DictReader(f) if (q['model'],q['model_arm'],q['ref'])==('G28','cross_loc','base')]
        check(len(hist)==4,'legacy contrasts');check(all(abs(float(u[key])-v[key])<1e-8 for u,v in zip(hist,rows[:4]) for key in ('lo','hi','delta','valid')),'legacy replay')
    def extract(ref,metric='map',lab='v2'):
        z=next(x for x in rows if x['arm']==primary and x['ref']==ref and x['metric']==metric and x['labels']==lab)
        return {k:float(z[k]) for k in ['delta','lo','hi','valid']}
    receipt=dict(smoke=smoke,tag=tag,source=sha,code=digest(Path(__file__).resolve()),primary=primary,base=results['base']['map'],loc=results[primary]['map'],map=extract('base'),ap75=extract('base','ap75'),raw=extract('base','map','official'),common=extract('base','map_no_ball_tricycle'))
    if not smoke:
        receipt.update(prior=extract('prior_loc'),negative=extract('random_loc'),seeds=[results['direct_loc_'+str(k)]['map']-results['base']['map'] for k in SEEDS])
    receipt['outputs']={p.name:digest(p) for p in dest.glob('*.csv')};r.dump(dest/'receipt.json',receipt);print('paired complete',tag,primary,receipt['map'],flush=True)

if __name__=='__main__':main(sys.argv[1],'--smoke' in sys.argv)
