"""Frozen G112 parent and single-policy recombination; independent of G91 training."""
from parent104 import *
import mixture112 as g, modes111 as md
from export49 import make,readback
D=Path(os.environ['G113']);C=Path(os.environ['CACHE113']);P=g.D/'G112-Diversity.json'
PIN='b16fa91b177dd3e63a7e802d41c59ed77b2dbcc6488f7e0c9241064cacb8175b'

def verify112():
    g.check();assert sha(P)==PIN and (D/'parent.sha256').read_text().strip()==sha(D/'champion113.py')+'  champion113.py'
    for row in (g.D/'release.sha256').read_text().splitlines():
        a,n=row.split('  ');assert sha(g.D/n)==a
    a=read(P);assert not a['test_labels'] and a['policy']=='priors' and a['plan']==sha(g.D/'release.sha256')
    return a

def validate(a,q):
    assert a.shape==q.shape and np.isfinite(q).all() and (np.diff(q[:,:,5],axis=1)<=0).all() and (q[:,:,3:5]>0).all() and (q[:,:,5]>=0).all() and (q[:,:,5]<=1).all() and corners(q).min()>=-1.e-9 and corners(q).max()<=1.+1.e-9
    ia,iq=(np.isin(v[:,:,0],RARE) for v in (a,q));np.testing.assert_array_equal(ia.sum(1),iq.sum(1));np.testing.assert_array_equal(a[ia],q[iq])

def diverse(k,p,v,r):
    route=k in ('TestFull','Route');seq=[md.insert(a,md.detect(a,b,c,route),route,'single') for a,b,c in zip(p,v,r,strict=True)];pairs=np.stack([t[0] for t in seq]);bal=g.h.evidence(pairs,route)['balance'];q=g.apply(pairs,bal);validate(p,q)
    return q,pairs,dict(n=int(sum(t[1] for t in seq)),maxn=int(max(t[1] for t in seq)),score=int((bal!=0).sum()))

def replay(tag):
    a=verify112();examples=list(g.experiment(tag));ns=examples[0][0];v,r,data=f.load(tag,ns);cases={}
    for names,k,arms,m in examples:
        assert names==ns and not m['query_labels'] and not m['mode']['query_labels'] and m['mode']['views']==data['sha'];x=arms['base'];y=arms['priors'];z,t,cnt=diverse(k,x,v,r);np.testing.assert_array_equal(z,y);np.testing.assert_array_equal(t,arms['paired']);assert cnt['n']==m['mode']['counts']['single'] and cnt['maxn']<=5
        if k!='TestFull':
            assert a['receipts'][k]==sha(g.D/k/'receipt.json') and confirm(g.D,g.C,k,ns,arms)['source']==m
        if k in ('TestFull','Route'):
            b=a['arms']['Hard' if k=='Route' else k];assert b['inputs']==m and b['sha256']==sha(Path(b['path']))==hashlib.sha256(make(ns,y)).hexdigest() and b['exact']==hashpred(y);readback(Path(b['path']),ns,y)
        cases[k]=x,y,dict(parent=hashpred(y),original=hashpred(x),views=data['sha'],manifest=PIN,query_labels=False)
    return ns,cases,v,r
