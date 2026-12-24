"""Measure only aggregate coverage of existing proposals; per-object labels never exported."""
from pathlib import Path
from collections import Counter
import os,sys,hashlib,csv,time,numpy as np
from score50 import iou,baseline,corners
import audit51 as b
from measure54 import gt,split,met
from core49 import sort,assign,frozen
from flow55 import read,sha,atomic,dump
from probe55 import ov,table
from paired57 import compare
import rank49
D=Path(os.environ['G66']);C=Path(os.environ['CACHE66']);R=Path(os.environ['G62']);V=Path(os.environ['CACHE62']);RARE=(7,11)
def source(mode):
    assert mode in ('val','test');ns=frozen(mode)[0];assert ns==(split('Hard')['val'] if mode=='val' else b.roster('TestFull')['val'])
    if mode=='val':
        path=V/'Route_TF32.npz';assert sha(path)==read(R/'Route_TF32/receipt.json')['arms']
        with np.load(path) as z:assert z['names'].tolist()==ns;p=z['expert']
    else:
        from export58 import readback
        from score50 import zipread
        path,=[Path(t['path']) for t in csv.DictReader((R/'archives.csv').open(encoding='utf-8-sig')) if t['split']=='test'];assert sha(path)==read(R/'exported.json')['paths'][str(path)];p=zipread(path,ns);readback(path,ns,p)
    full,local,*_=rank49.sources(mode,False);assert full.shape==(len(ns),10,100,6) and local.shape[0]==len(ns)
    sig=dict(base=sha(path),full=hashlib.sha256(np.ascontiguousarray(full)).hexdigest(),local=hashlib.sha256(np.ascontiguousarray(local)).hexdigest());print('loaded',mode,p.shape,full.shape,local.shape,flush=True);return ns,p,full,local,sig
def main():
    ns,p,v,local,sig=source('val');scores={};ext=[];out=[];stats=[];ground=[gt(n,'v2') for n in ns];y=np.vstack(ground);ids=y[:,0].astype(int)
    for name,data in [('G62',p),('DEIM',v[:,0]),('DEIM2048',v[:,2]),('G47',v[:,4]),('fine',v[:,6]),('fine2',v[:,8])]:
        if not np.all(np.diff(data[:,:,5],axis=1)<=0):data=sort(data)
        t=b.calc(ns,data);scores[name]=[x['ap'] for x in b.classes(t)];print(name,b.summary(t)['map'],flush=True)
    good=np.vstack([assign(q,g,True)[1] for q,g in zip(p,ground)]);masks={'native4':v[:,:4],'other2':v[:,4:6],'fine4':v[:,6:],'chips':local,'full':v,'all':np.concatenate([v.reshape(len(v),-1,6),local.reshape(len(v),-1,6)],axis=1)}
    for k,name in enumerate(met.CLASSES):
        m=ids==k;out.append(dict(cls=k,label=name,gt=int(m.sum()),scenes=len(set(b.scenes([n for n,g in zip(ns,ground) if k in g[:,0]]))),**{a:s[k] for a,s in scores.items()}))
    for branch,x in masks.items():
        flat=x.reshape(len(ns),-1,6);extra=np.vstack([(ov(a,g).T[:,:,None]>=np.asarray(met.IOU)).astype('f').__mul__(a[None,:,5,None]).max(1) for a,g in zip(flat,ground)])
        for j in (0,5,8):
            for k,name in enumerate(met.CLASSES):
                m=ids==k;miss=m&~good[:,j];v0=extra[miss,j];ext.append(dict(views=branch,iou=round(.5+.05*j,2),cls=k,label=name,gt=int(m.sum()),miss=int(miss.sum()),any=int((v0>0).sum()),low=int((v0>=.05).sum()),medium=int((v0>=.15).sum()),strong=int((v0>=.35).sum())))
    for rank in [10,20,40,60,80,90,95]:
        v0=np.vstack([assign(q[:rank],g)[1] for q,g in zip(p,ground)]);stats.append(dict(n=rank,lost50=int((good[:,0]&~v0[:,0]).sum()),lost75=int((good[:,5]&~v0[:,5]).sum()),lost90=int((good[:,8]&~v0[:,8]).sum()),lost_all=int((good&~v0).sum()),median=float(np.median(p[:,rank-1,5]))))
    table(D/'channels.csv',out);table(D/'recover.csv',ext);table(D/'tail.csv',stats);dump(D/'source.json',sig)
if __name__=='__main__':main()
