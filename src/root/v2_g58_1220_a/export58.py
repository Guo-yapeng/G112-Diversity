"""Produce a research-only comparison, no uploads. G29 full imagery never enters validation."""
from rerank58 import *
from export49 import make,readback,archive,exporter
from io import BytesIO
from collections import Counter
import audit51 as b
SUB=st.W.parent/'submissions/v2_g58_1220'
SEL={'G58-RouteBank':KEY,'G58-CommonBank':'common'}
def make_result(name,arm,root,which,ns,p,q,tab):
    assert len(ns)==len(set(ns))==(1000 if which=='test' else 667)
    changed=int((q!=p).any((1,2)).sum());nchanged=0;counts=np.zeros(12,int)
    for a,c in zip(q,p,strict=True):
        assert Counter(map(tuple,a[:,:5]))==Counter(map(tuple,c[:,:5]));diff=Counter(map(tuple,a))-Counter(map(tuple,c))
        for row,k in diff.items():counts[int(row[0])]+=k;nchanged+=k
        if arm=='common':assert np.array_equal(a[np.isin(a[:,0],RARE)],c[np.isin(c[:,0],RARE)])
    assert changed>0 and nchanged>=changed
    path=root/name/'results.zip';blob=make(ns,q);readback(BytesIO(blob),ns,q);archive(path,blob);out=readback(path,ns,q)
    assert np.array_equal(out[:,:,0],q[:,:,0]);row=dict(split=which,tag=name,arm=arm,path=str(path),images=len(ns),rows=len(ns)*100,changed_images=changed,changed_scores=nchanged,by_class='|'.join(map(str,counts)),sha256=sha(path),v2='',raw='',ap75='')
    if which=='val':
        v=b.calc(ns,out);raw=b.calc(ns,out,'official');row.update(v2=v['map']*100,raw=raw['map']*100,ap75=v['ap75']*100)
        for lab,key in [('v2','map'),('raw','raw_map'),('ap75','ap75')]:assert abs(row[lab]-float(tab[arm][key]))<1.e-8
    print(name,which,changed,nchanged,row['v2'],row['raw'],row['sha256'][:14],flush=True);return row
def main():
    import csv
    check();rec=read(D/'Route_TF32/receipt.json');cross=read(D/'transfer.json');path=C/'Route_TF32.npz';assert sha(path)==rec['arms']==cross['origin'] and all(sha(D/k)==v for k,v in cross['stats'].items())
    assert sha(D/'Route_TF32/scores.csv')==rec['files']['scores.csv'];tab={q['arm']:q for q in csv.DictReader((D/'Route_TF32/scores.csv').open(encoding='utf-8-sig'))}
    rows=[]
    with np.load(path) as u:
        ns=u['names'].tolist();assert ns==split('Hard')['val'];p=baseline('val',ns)[1];assert np.array_equal(u['base'],p)
        for name,arm in SEL.items():rows.append(make_result(name,arm,D/'validation','val',ns,p,u[arm],tab))
    names,n,z,_,info=data('TestFull',False);ns=names[n:];assert ns==exporter.test_names(st.W.parent/'datasets/test');route=baseline('test',ns)[1];pred,diag=infer(z,token(z),n,route,True,False)
    for name,arm in SEL.items():rows.append(make_result(name,arm,SUB,'test',ns,route,pred[arm],None))
    assert len({r['sha256'] for r in rows})==len(rows);table(D/'archives.csv',rows)
    manifest=dict(test=info,actions=diag,validation=rec['source'],code=sha(Path(__file__).resolve()),frozen=sha(D/'frozen.sha256'),archives=sha(D/'archives.csv'),route=sha(D/'Route_TF32/receipt.json'),paths={r['path']:r['sha256'] for r in rows},inference='G29 2000 train gallery, 1000 unlabeled frames, Route + G58 TF32; experimental offline comparison',uploaded=False,test_labels=False);dump(D/'exported.json',manifest)
    print('verified',len(rows),'archives',sum(r['rows'] for r in rows),'rows',flush=True)
if __name__=='__main__':main()
