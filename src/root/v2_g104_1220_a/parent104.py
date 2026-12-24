"""Immutable G95 parent for the sprint. Digest-validated on all splits, ZIP-validated on Route/TestFull."""
import local95 as g
from local95 import os,sys,Path,sha,sig,f,read,dump,atomic,np,table,size,sizes,RARE,compare,confirm,ramp,corners,logit,expit,sort
from export49 import make,readback
from hashbench87 import hashpred
import hashlib,shutil
D=Path(os.environ['G104']);C=Path(os.environ['CACHE104']);P=g.D/'G95-Rescue.json';BASE='a971b4b2bdc1ad470817089b07ef9a4924a970a74636bf393eb7959d8ac316a1'
def verify_parent():
    g.check();h,name=(D/'parent.sha256').read_text().strip().split('  ');assert name=='parent104.py' and sha(D/name)==h
    parent=read(P);assert not parent['test_labels'] and parent['policy']=='rescue' and parent['arms']['TestFull']['sha256']==BASE and sha(g.g.D/'TestFull/calibrator.npz')==parent['calibration'];return parent

def check_array(kind,ns,pre,q):
    meta=verify_parent();test=kind=='TestFull';assert len(set(ns))==len(ns)==(1000 if test else 667) and q.shape==pre.shape==(len(ns),100,6);assert np.isfinite(q).all() and (np.diff(q[:,:,5],axis=1)<=0.).all();assert (q[:,:,3:5]>0).all() and corners(q).min()>=-1.e-9 and corners(q).max()<=1.+1.e-9
    np.testing.assert_array_equal(pre[np.isin(pre[:,:,0],RARE)],q[np.isin(q[:,:,0],RARE)])
    if not test:confirm(g.D,g.C,kind,ns,{'base':pre,'rescue':q})
    if kind in ('Route','TestFull'):
        a=meta['arms']['TestFull' if test else 'Hard'];z=Path(a['path']);assert sha(z)==a['sha256']==hashlib.sha256(make(ns,q)).hexdigest();readback(z,ns,q)
    return dict(parent=sha(P),code=sha(D/'parent.sha256'),kind=kind,control=hashpred(pre),rescue=hashpred(q),test_labels=False)

def path(kind):return C/(kind+'_rescue.npz'),D/(kind+'_rescue.json')
def load(kind,ns,pre):
    f1,f2=path(kind);meta=read(f2);assert sha(f1)==meta['sha']
    with np.load(f1,allow_pickle=False) as a:
        assert a['names'].tolist()==ns;q=a['rescue']
    assert check_array(kind,ns,pre,q)==meta['lineage'];return q

def prepare(tag):
    verify_parent();assert tag in ('Distribution','Hard','Random','TestFull') and min(shutil.disk_usage(d).free for d in (D,C))>1.4*2**30
    for ns,kind,arms,meta in g.experiment(tag):
        if kind!='TestFull':assert confirm(g.D,g.C,kind,ns,arms)['source']==meta
        p,q=arms['base'],arms['rescue'];line=check_array(kind,ns,p,q);f1,f2=path(kind)
        if not f2.exists():
            assert not f1.exists();atomic(f1,lambda fd:np.savez_compressed(fd,names=ns,rescue=q));dump(f2,dict(lineage=line,sha=sha(f1)))
        np.testing.assert_array_equal(q,load(kind,ns,p));print(kind,line['rescue'],f1.stat().st_size,'parent verified',flush=True)
if __name__=='__main__':prepare(sys.argv[1])
