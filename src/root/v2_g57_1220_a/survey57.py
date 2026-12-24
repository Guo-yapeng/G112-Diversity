"""Training class shape priors and held-out proposal coverage; no test-label access."""
import os,sys,time
from pathlib import Path
import numpy as np
import score50
from core49 import assign,met,frozen
from measure54 import gt,split,read_pair
from score50 import baseline,iou,corners
from probe55 import table,ov
from flow55 import read,dump,sha,atomic
import audit51 as b
D=Path(os.environ['G57']);C=Path(os.environ['CACHE57']);W=Path(os.environ['W']);H=Path(os.environ['G51']);LIB=W/'analysis_g51_1219/coco.npz'
def coco():
    proof=read(H/'coco.json');assert sha(LIB)==proof['sha']=='cebed54ff7ae725ca7bb16785c050e02c9d5b43c987dc72a73867e0b95ee1e17'
    with np.load(LIB) as f:
        ns=f['names'].tolist();z=f['z'];p=f['b'];assert f['official'].item()==proof['source'] and f['images'].item()==proof['images']
    assert z.shape==(2000,300,564);assert p.shape==(2000,300,4) and set(ns)==set(b.a.ALL)
    return {n:(y,x) for n,x,y in zip(ns,z,p)}
def survey(lib):
    s=split('Hard');ns=s['train'];rows=[];items=[]
    for n in ns:
        y=gt(n,'v2');boxes,z=lib[n];q=np.c_[np.zeros(300),boxes];o=iou(y,q);ii=o.argmax(1);co=z[ii,448:528].astype('f');cl=co.argmax(1);prob=1/(1+np.exp(-co.max(1)));scale=np.sqrt(np.prod(y[:,3:5]*[1536.,864.],1));asp=y[:,3]*16/(y[:,4]*9)
        items.append(np.c_[y[:,0],scale,asp,o.max(1),cl,prob,y[:,2],np.full(len(y),n.endswith('.jpg'))])
    data=np.vstack(items)
    for i,cls in enumerate(met.CLASSES):
        a=data[data[:,0]==i];m=a[(a[:,3]>=.45)&(a[:,5]>.12)];cnt=np.bincount(m[:,4].astype(int),minlength=80);names=np.argsort(-cnt)[:4];row=dict(cls=cls,n=len(a),median=np.median(a[:,1]),small=(a[:,1]<32).mean(),p10ar=np.quantile(a[:,2],.1),p50ar=np.median(a[:,2]),p90ar=np.quantile(a[:,2],.9),coco50=(a[:,3]>.5).mean(),coco75=(a[:,3]>.75).mean(),co_strong=len(m),classes=' '.join('%d:%d'%(k,cnt[k]) for k in names if cnt[k]>0),jpg=int(a[:,7].sum()));rows.append(row);print(cls,'n',len(a),'size/ar',round(row['median']),[round(row[v],2) for v in ['p10ar','p50ar','p90ar']],'coco',round(row['coco50'],2),len(m),row['classes'],flush=True)
    table(D/'Hard_train_priors.csv',rows)
def evaluate(ns,p,name):
    a=[];objs=[]
    for idx,(n,q) in enumerate(zip(ns,p)):
        y=gt(n,'v2');mid,h,o=assign(q,y,True);best=ov(q,y);ar=q[:,3]/q[:,4]*16/9;xy=np.sqrt(q[:,3]*q[:,4]*1536*864);active=q[:,5]>=.001
        v=np.c_[q[:,0],q[:,5],mid[:,0]>=0,mid[:,5]>=0,mid[:,8]>=0,best.max(1),o.max(1),ar,xy,np.full(len(q),idx)];a.append(v[active]);objs.append(np.c_[y[:,0],h[:,0],h[:,5],h[:,8],np.max(q[:,None,5]*(best>=.5),0)])
    points=[];obs=np.vstack(a);targets=np.vstack(objs)
    for i,cls in enumerate(met.CLASSES):
        x=obs[obs[:,0]==i];x=x[np.argsort(-x[:,1],kind='stable')];y=targets[targets[:,0]==i];n=len(y);u=x[:n];fp=u[u[:,2]==0];r=dict(detector=name,cls=cls,n=n,all50=int(y[:,1].sum()),all75=int(y[:,2].sum()),topTP50=int(u[:,2].sum()),topTP75=int(u[:,3].sum()),fp_bg=int((fp[:,6]<.1).sum()),fp_cls=int(((fp[:,6]>=.5)&(fp[:,5]<.25)).sum()),fp_loc=int(((fp[:,5]>=.25)&(fp[:,5]<.5)).sum()),fp_dup=int((fp[:,5]>=.5).sum()),scoreN=u[-1,1],pos_med=np.median(y[:,4]));points.append(r)
    table(D/(name+'_weakness.csv'),points)
def main():
    s=split('Hard');lib=coco();survey(lib);p=read_pair('Hard',20)[1];route=baseline('val',s['val'])[1];evaluate(s['val'],p,'Hard');evaluate(s['val'],route,'Route')
if __name__=='__main__':main()
