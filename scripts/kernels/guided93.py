# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
import numpy as np
from .local68 import ramp as ramp
RARE=[7, 11]
def negative(p,idx,e,route):
    i,j=idx.T;s=p[i,j,5];fg,quality,fpd,qd,pr,pq,pf,pos,neg,pi,ni,po,no,con,teacher=e.T;best=np.maximum(pos,neg);margin=pos-neg;rel=ramp(best,.48,.88)*(.56+.44*ramp(con,.035,.54));strength=rel*(.53*np.tanh(6.*margin)+.47*(2.*fg-1.));prior=rel*(fpd*1.65+qd*.76);gate=ramp(s,.003 if route else .032,.018 if route else .072)*(1.-.64*ramp(s,.40,.92));normal=~np.isin(p[i,j,0],RARE);r=(.64*strength+.36*prior).clip(max=0.)*gate*normal;y=np.zeros(p.shape[:2]);y[i,j]=r;return y

def ranking(p,idx,off,route):
    y=np.zeros(p.shape[:2]);i,j=idx.T;s=p[i,j,5];gate=ramp(s,.0021 if route else .028,.014 if route else .08)*(1.-.55*ramp(s,.48,.92));y[i,j]=.71*gate*off.clip(-1.55,1.55);return y

