"""Prespecified alternate ways to use the same G24 four views."""
import numpy as np
from g02_cpu import iou
from v2_entry import require

VIEWS=('native','flip','small','large')
ARMS=('Replace','Blend','Large')
POLICY=dict(primary='Replace',epoch=8,views=list(VIEWS),other_arms=['Blend','Large'],
            blend=dict(match='same class mutual best',min_iou=.60,share=.4),
            large='replace only 2048px',fixed='T08 tiles / G03 12,8 / Curve125',
            ranking='Curve125',labels=['official','v2'],training='v2')


def mixed(a,b):
    paired=[]
    for left,right in zip(a,b,strict=True):
        require(left['name']==right['name'] and len(left['pred'])==len(right['pred'])==100,'view roster')
        x=np.array(left['pred'],dtype=np.float64)
        y=np.array(right['pred'],dtype=np.float64)
        overlap=iou(x,y)*(x[:,0,None]==y[None,:,0])
        indices=overlap.argmax(axis=1)
        rows=np.arange(len(x))
        use=(overlap[rows,indices]>=.60)&(overlap.argmax(axis=0)[indices]==rows)
        x[use,1:]+=.4*(y[indices[use],1:]-x[use,1:])
        paired.append(dict(name=left['name'],pred=x[np.argsort(-x[:,5],kind='stable')].tolist()))
    return paired


def combine(arm,old,fresh):
    require(tuple(old)==tuple(fresh)==VIEWS and arm in ARMS,'wrong arm')
    if arm=='Replace':
        return fresh
    if arm=='Large':
        return {**old,'large':fresh['large']}
    return {k:mixed(old[k],fresh[k]) for k in VIEWS}
