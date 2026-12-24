"""Frozen G49 downstream test. Use existing .25 IoU^2 rule, transfer scores only on identical G28 candidates."""
from memory52 import *
from score50 import baseline,match,transfer,logit
with np.load(HERE/'G28_Hard.npz') as f:
    ns=f['names'].tolist();assert ns==a.VAL
    base=f['none'];_,route=baseline('val',ns);align=match(route,base);arms={'none':route};support=active('Hard',ns)
    for mode in ('random','matched'):
        change=np.zeros((len(ns),100,5))
        for i,(u,v) in enumerate(zip(base,f[mode])):
            if not support[i]:continue
            d={tuple(r[:5]):r[-1] for r in v}
            for j,r in enumerate(u):
                p=d.get(tuple(r[:5]),r[-1]);change[i,j,0]=logit(np.clip(p,1e-8,1-1e-8))-logit(np.clip(r[-1],1e-8,1-1e-8))
        updated=transfer(route,change,align,cls=1.,loc=0.);updated[~support]=route[~support]
        assert all(sorted(map(tuple,u[:,:5]))==sorted(map(tuple,v[:,:5])) for u,v in zip(route,updated))
        arms[mode]=updated
res=score('G49','Hard',arms);assert abs(res[0]['map']-44.68633442954)<.0001
with ThreadPoolExecutor(3) as pool:bs=dict(zip(arms,pool.map(lambda x:by_scene(a.VAL,x),arms.values())))
table('G49_contrasts.csv',sum([contrasts('matched-'+k,bs['matched'],bs[k]) for k in ('none','random')],[]));event('done')
