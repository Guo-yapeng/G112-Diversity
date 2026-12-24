"""Offline evaluation only. Query labels used by the metric after all model predictions are frozen."""
from store53 import D,G52,sys,np,roster,active,sha,csv,event,json,time
from audit51 import calc,summary,classes,by_scene,contrasts,scenes,met
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
PRED=D/'outputs';MODELS=['G28','Distribution','Random','Hard']
PAIRS=[('matched','local'),('matched','random'),('matched','prior'),('matched','base'),('local','base'),('cross','base'),('cross','fixed52'),('cross_class','base'),('cross_loc','base'),('class','local'),('loc','local')]
EXTRA=[('route_matched','route'),('route_matched','route_local'),('route_cross','route'),('route_cross_class','route'),('route_cross_loc','route'),('route_cross','route_fixed52')]
def table(file,rows):
    with (D/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def readout(name):
    t='Hard' if name=='G28' else name;ns=roster(t)['val']
    with np.load(PRED/f'{name}.npz') as f:
        assert f['names'].tolist()==ns;res={k:f[k] for k in f.files if k!='names'}
    with np.load(G52/('G28_Hard.npz' if name=='G28' else f'Probe_{name}.npz')) as f:
        assert f['names'].tolist()==ns;res['fixed52']=f['matched'];np.testing.assert_allclose(res['base'],f['none'],atol=1.3e-7,rtol=0)
    if name=='G28':
        with np.load(G52/'G49_Hard.npz') as f:
            assert f['names'].tolist()==ns;res['route_fixed52']=f['matched'];assert np.array_equal(res['route'],f['none'])
    mask=active(t,ns);assert np.array_equal(res['matched'][~mask],res['local'][~mask]);assert np.array_equal(res['cross'][~mask],res['base'][~mask])
    return ns,res,mask
def measure(task):
    m,k=task;ns,res,mask=resources[m];p=res[k];counts=int((np.abs(p-res['base']).max((1,2))>1e-6).sum())
    if k.startswith('route'):counts=int((np.abs(p-res['route']).max((1,2))>1e-6).sum())
    v=calc(ns,p);orig=calc(ns,p,'official');u=classes(v);z=np.array([t['ap'] for t in u]);assert len(z)==12 and np.isfinite(z).all()
    row=dict(model=m,arm=k,**summary(v),raw=orig['map']*100,raw75=orig['ap75']*100,no_rare=np.delete(z,[7,11]).mean(),changed=counts)
    extra=[dict(model=m,arm=k,**v1) for v1 in u];groups=[]
    if k in ('base','fixed52','random','local','matched','cross','route','route_cross','route_matched'):
        for tag,where in [('supported',mask),('unmatched',~mask)]:
            stats=calc(ns,p,mask=where);groups.append(dict(model=m,arm=k,group=tag,**summary(stats)))
    print(m,k,round(row['map'],5),round(row['ap75'],4),flush=True)
    return row,extra,groups
def boot(job):
    m,k=job;ns,p,_=resources[m];b=by_scene(ns,p[k]);print('paired',m,k,len(b)-1,flush=True);return b
def main():
    global resources
    met.self_test();resources={n:readout(n) for n in MODELS};pairs={n:PAIRS+(EXTRA if n=='G28' else []) for n in MODELS}
    jobs=[(n,k) for n,(_,p,_) in resources.items() for k in p]
    tasks=[(n,k) for n in MODELS for k in sorted({z for pair in pairs[n] for z in pair})]
    with ProcessPoolExecutor(10,mp_context=mp.get_context('fork')) as pool:
        r=list(pool.map(measure,jobs));table('scores.csv',[a for a,b,c in r]);table('categories.csv',[u for a,b,c in r for u in b]);table('groups.csv',[u for a,b,c in r for u in c]);event('scored',arms=len(jobs))
        bs=dict(zip(tasks,pool.map(boot,tasks)))
    rows=[];pc=[]
    for m in MODELS:
        for k,r in pairs[m]:
            rows.extend(dict(model=m,model_arm=k,ref=r,**u) for u in contrasts(m,bs[m,k],bs[m,r]))
            for c,n in enumerate(met.CLASSES):pc.append(dict(model=m,arm=k,ref=r,cls=c,name=n,delta=(bs[m,k][0,c]-bs[m,r][0,c]).mean()))
    table('paired.csv',rows);table('effects.csv',pc);event('done',bootstrap_arms=len(tasks))
if __name__=='__main__':main()
