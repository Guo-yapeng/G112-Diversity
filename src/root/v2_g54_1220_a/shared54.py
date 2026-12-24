"""Secondary diagnostic: exact SAME frames held out by both detectors. No model selection."""
from data54 import *
from report54 import b,assign,gt,table,read_pair
from measure54 import read_hard
import sys

def load(tag,ep):
    ns=split(tag)['val'];p=read_hard(ep,True) if tag=='Hard' else read_pair(tag,ep)[1]
    check(p.shape==(667,100,6) and len(set(ns))==667,'held-out coverage');return dict(zip(ns,p))

def shared(ref,alt,e):
    a=load(ref,e);c=load(alt,e);ns=sorted(set(a)&set(c));check(not set(ns)&(set(split(ref)['train'])|set(split(alt)['train'])),'training image')
    ra=b.active(ref,ns);rc=b.active(alt,ns);pa=np.array([a[n] for n in ns]);pc=np.array([c[n] for n in ns]);scenes=b.scenes(ns)
    labels=[gt(n,'v2') for n in ns];counts=np.array(list(map(len,labels)))
    def hits(p):return np.stack([assign(x,y,True)[1].sum(0) for x,y in zip(p,labels,strict=True)])
    ta,tc=hits(pa),hits(pc);rows=[]
    groups={'common':np.ones(len(ns),bool),'gain_support':(~ra)&rc,'neither':(~ra)&(~rc),'both':ra&rc,'lose_support':ra&(~rc)}
    for group,w in groups.items():
        if w.sum()==0:continue
        sa=b.calc(ns,pa,mask=w);sb=b.calc(ns,pc,mask=w);check(sa['gt']==sb['gt']==int(counts[w].sum()),'different labels')
        unique,inv=np.unique(scenes[w],return_inverse=True);n=len(unique);gt_scene=np.bincount(inv,weights=counts[w]);z=np.bincount(inv,weights=tc[w,5]-ta[w,5]);delta=100*z.sum()/gt_scene.sum()
        lo=hi=''
        if n>=10:
            ix=np.random.default_rng(5410).integers(0,n,(1000,n));d=100*z[ix].sum(1)/gt_scene[ix].sum(1);lo,hi=np.quantile(d,[.025,.975])
        rows.append(dict(ref=ref,alt=alt,epoch=e,group=group,n=int(w.sum()),scenes=n,classes=sum(u['gt']>0 for u in sa['per_class']),gt=sa['gt'],ref_map=100*sa['map'],alt_map=100*sb['map'],delta_map=100*(sb['map']-sa['map']),delta_ap75=100*(sb['ap75']-sa['ap75']),ref_hits75=int(ta[w,5].sum()),alt_hits75=int(tc[w,5].sum()),recall75_delta=delta,recall75_lo=lo,recall75_hi=hi))
    check(sum(x['n'] for x in rows[1:])==rows[0]['n'],'partition');return rows
def main(preview):
    if preview:
        pairs=[('Hard','Distribution')];epochs=(4,);dest=D/'control'/'common_epoch04.csv'
    else:
        pairs=[('Hard','Distribution'),('Hard','Random'),('Random','Distribution')];epochs=EPOCHS;dest=D/'P0'/'common_held_out.csv'
    rows=[]
    for a,b1 in pairs:
        for e in epochs:
            block=shared(a,b1,e);rows.extend(block);print(a,b1,e,[(q['group'],q['n'],round(q['delta_map'],4),round(q['recall75_delta'],3)) for q in block],flush=True)
    table(dest,rows)

if __name__=='__main__':main('--preview' in sys.argv)
