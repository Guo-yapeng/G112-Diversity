"""Read-only diagnostics. Oracle counts cannot be taken as an AP estimate."""
import track55 as t, numpy as np,sys,csv
from measure54 import read_pair,split,gt
from score50 import baseline,iou
from core49 import assign,met
from flow55 import D
def ov(p,q):return iou(p,q)*(p[:,None,0]==q[:,0])
def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def diagnostic(ns,p,library,role):
    boxes=[];preds=[];objs=[];rows=[]
    for n,a in zip(ns,p,strict=True):
        q=library[n];y=gt(n,'v2');ids,used,_=assign(a,y,True)
        h=q[:,2:8];b=q[:,8:14];f=q[:,14:];hio,bio=ov(h,y),ov(b,y);ao=ov(a,y);ab=ov(b,a);use=(b[:,5]>=.4)
        if len(q):
            boxes.extend(np.c_[b[:,0],b[:,5],hio.max(1,initial=0),bio.max(1,initial=0),f,ab.max(1,initial=0),ab[:,a[:,5]>=.3].max(1,initial=0)])
        objs.extend(np.c_[y[:,0],used[:,0],used[:,5],used[:,8],ao[a[:,5]>=.3].max(0,initial=0),hio[use].max(0,initial=0),bio[use].max(0,initial=0),bio.max(0,initial=0),np.full(len(y),len(q)>0)])
        preds.extend(np.c_[a[:,0],a[:,5],ids[:,0]>=0,ids[:,5]>=0,ao.max(1,initial=0),ab[use].max(0,initial=0),np.full(len(a),len(q)>0)])
    B,P,Y=map(np.array,(boxes,preds,objs));assert len(Y)==sum(len(gt(n,'v2')) for n in ns)
    c,s,h,b=B[:,:4].T;F=dict(zip(t.NAMES,B[:,4:-2].T));isgood=(s>=.4);high=F['gcor']>.45
    for k,mask in [('active',np.ones(len(B),bool)),('strong',isgood),('weak',~isgood),('move',isgood&(F['shift']>.05)),('static',isgood&(F['shift']<=.05)),('edge',isgood&high),('corr',isgood&(F['corr']>=.95)),('unseen',isgood&(B[:,-2]<.35)),('missed',isgood&(B[:,-1]<.35)&high)]+[(str(i),isgood&(c==i)) for i in range(12)]:
        if not mask.any():continue
        hh=h[mask];bb=b[mask];rows.append(dict(role=role,group=k,n=len(hh),H50=int((hh>=.5).sum()),L50=int((bb>=.5).sum()),H75=int((hh>=.75).sum()),L75=int((bb>=.75).sum()),H90=int((hh>=.9).sum()),L90=int((bb>=.9).sum()),better=int((bb>hh+.05).sum()),worse=int((bb<hh-.05).sum()),d_iou=(bb-hh).mean(),d_ncc=(F['ncc']-F['ncc0'])[mask].mean()))
    obj=[]
    for cat in [-1,-2]+list(range(12)):
        y=Y if cat==-1 else Y[Y[:,8]==1] if cat==-2 else Y[Y[:,0]==cat];a=P if cat==-1 else P[P[:,6]==1] if cat==-2 else P[P[:,0]==cat];ix=(a[:,1]>=.3)
        row=dict(role=role,cat='all' if cat==-1 else 'active' if cat==-2 else met.CLASSES[cat],n=len(y),miss50=int((y[:,1]==0).sum()),miss75_hit50=int(((y[:,1]==1)&(y[:,2]==0)).sum()),miss90_hit75=int(((y[:,2]==1)&(y[:,3]==0)).sum()),fp30=int((ix&(a[:,2]==0)).sum()),fp30_supported=int((ix&(a[:,2]==0)&(a[:,5]>=.5)).sum()),tp30=int((ix&(a[:,2]==1)).sum()),tp30_supported=int((ix&(a[:,2]==1)&(a[:,5]>=.5)).sum()))
        for name,j in [('H',5),('L',6),('Llo',7)]:
            row.update({name+'_new50':int(((y[:,1]==0)&(y[:,j]>=.5)).sum()),name+'_new75':int(((y[:,2]==0)&(y[:,j]>=.75)).sum()),name+'_new90':int(((y[:,3]==0)&(y[:,j]>=.9)).sum()),name+'_weak50':int(((y[:,4]<.5)&(y[:,j]>=.5)).sum())})
        obj.append(row)
    print(role,'N,H50,L50,H75,L75',[(o['group'],o['n'],o['H50'],o['L50'],o['H75'],o['L75']) for o in rows[:9]],flush=True);print('rescue',obj[1],flush=True)
    return rows,obj
def main(tag):
    s=split(tag);p,a,h,_=read_pair(tag,20);z=t.tracks(tag,s,p,h);w=t.tracks(tag,s,p,h,True);info=[(s['train'],p,z,'train'),(s['val'],a,z,'held'),(s['val'],a,w,'wrong')]
    if tag=='Hard':info.append((s['val'],baseline('val',s['val'])[1],z,'Route'))
    rows=[];objs=[]
    for args in info:
        r,j=diagnostic(*args);rows+=r;objs+=j
    table(D/(tag+'_proposal_diagnostic.csv'),rows);table(D/(tag+'_errors.csv'),objs)
if __name__=='__main__':main(sys.argv[1])
