"""CPU preflight on immutable inputs; no loaded detector weights."""
import csv,io
from data54 import *
from measure54 import gt
import train53 as t

def table(path,rows):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows);r.write_atomic(path,lambda out:out.write(f.getvalue().encode('utf-8-sig')))

def audit():
    rows=[];classes=[];proof={};old=r.read(O/'B/plan.json')
    check(all(digest(v.HERE/n)==h for n,h in old['code'].items()),'G28 code drift')
    check(t.PIN==digest(t.D/'warps.npz') and digest(t.GRAY)=='88f81f0dbb309f8abc7c73831a7b02518ca9995900854e8a917faa85900780cc','image cache changed')
    for tag in PINS:
        tr,va=datasets(tag);ns=tr.names+va.names;s=split(tag);check(t.roster(tag)==s,'reference inputs')
        check(len({Path(n).stem for n in ns})==2000,'duplicate label ID')
        graph=t.nominees(tag,ns,va.names);rnd=t.nominees(tag,ns,va.names,True);tg=t.nominees(tag,ns,tr.names)
        for links in (graph,rnd,tg):
            check((links['ref']<len(tr)).all() and not (links['ref']==links['src'][:,None]).any(),'non-training or self reference')
        check(np.array_equal(graph['mask'],rnd['mask']),'negative-control coverage')
        order=g.ViewOrder(tr,g.SEED,True);walk={}
        for e in range(1,25):
            walk[str(e)]=order.reset(e);check(walk[str(e)]['samples']==1344 and all(tr.names[i] in tr.info for i,_,_ in order.keys),'sampler')
        if tag=='Hard':check(walk==old['sampling'],'Hard order changed')
        if (D/tag/'plan.json').exists():check(r.read(D/tag/'plan.json')['sampling']==walk,'active plan drift')
        proof[tag]=dict(sampling=r.identity(walk),split=PINS[tag],train_links=int(tg['mask'].sum()),val_links=int(graph['mask'].sum()),negative_links=int(rnd['mask'].sum()))
        for role,x in [('train',tr),('val',va)]:
            y=[gt(n,'v2') for n in x.names];z=np.vstack(y);cnt=np.bincount(z[:,0].astype(int),minlength=12);check((cnt>0).all() and len(z)==COUNTS[tag][int(role=='val')],'class counts')
            scene=lambda n:x.info[n]['scene_group'];ref=np.asarray([bool(s['refs'][n]) for n in x.names]);d=np.sqrt(z[:,3]*1536*z[:,4]*864)
            rows.append(dict(split=tag,role=role,n=len(x),scenes=len(set(map(scene,x.names))),shared_scenes=s['summary']['shared_scenes'],supported=int(ref.sum()),pct=100*ref.mean(),v2=len(z),raw=sum(len(gt(n,'official')) for n in x.names),small_pct=100*(d<32).mean(),medium_pct=100*((d>=32)&(d<96)).mean(),large_pct=100*(d>=96).mean(),median_size=float(np.median(d))))
            for i,c in enumerate(cnt):
                pos=[n for n,tar in zip(x.names,y) if i in tar[:,0]];classes.append(dict(split=tag,role=role,cls=i,images=len(pos),gt=c,scenes=len(set(map(scene,pos)))))
        print(tag,rows[-1],proof[tag],flush=True)
    table(D/'split_audit.csv',rows);table(D/'split_classes.csv',classes);r.dump(D/'preflight.json',proof)

if __name__=='__main__':audit()
