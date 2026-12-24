"""Historic 2-view control. Same resolution and branch, not learned on validation."""
from score50 import *
from t12_fusion import fuse,self_test

def classic(split,names):
    with np.load(base.G45/f'{split}_views.npz') as f:
        assert names==f['names'].tolist()
        views=f['pred'][:,:2]
    return np.stack([fuse(v) for v in views])

if __name__=='__main__':
    self_test();gt,_,_=validation();names=frozen('val')[0]
    p=classic('val',names)
    with (D/'classic.npz').open('xb') as f:np.savez_compressed(f,names=names,classic=p)
    for lab,y in gt.items():
        m=assess(p,y);print(lab,*[m[k]*100 for k in ('map','ap50','ap75')])
