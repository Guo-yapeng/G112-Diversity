from reverse59 import *
from paired57 import compare
def check():
    for u in (D/'frozen.sha256').read_text().splitlines():
        h,p=u.split('  ');assert sha(D/p)==h
def main(tag):
    check();s=split(tag);lib,p,ema,_=read_pair(tag,20);init(s,lib);ns=s['val'];active=b.active(tag,ns);tests=[(tag,p,False)]
    if tag=='Hard':tests.append(('Route',baseline('val',ns)[1],True))
    for kind,q,route in tests:
        i,j,z=get(tag,s,q,route);pred,diag=policy(q,i,j,z,route);print(kind,diag['consistent'],flush=True)
        assert active[i].all() and all(np.array_equal(r[~active],q[~active]) for r in pred.values())
        compare(D,C,kind,tag,ns,pred,'consistent',dict(ema=ema,flow=sha(f.D/'motion.json'),actions=diag),['pos','absent','wrong','scene'])
if __name__=='__main__':main(sys.argv[1])
