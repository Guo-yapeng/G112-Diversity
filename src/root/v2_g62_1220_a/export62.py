"""Offline results only. The test set contributes neither training targets nor parameters."""
from run62 import *
from export58 import make_result,readback,exporter
import csv
SUB=Path(os.environ['W']).parent/'submissions/v2_g62_1220';NAME='G62-Foreground';H=Path(os.environ['G58'])
def previous(which,names,q):
    item,=[a for a in csv.DictReader((H/'archives.csv').open(encoding='utf-8-sig')) if a['tag']=='G58-RouteBank' and a['split']==which];file=Path(item['path']);assert sha(file)==item['sha256'];readback(file,names,q);return item['sha256']
def main():
    check();receipt=read(D/'Route_TF32/receipt.json');stress=read(D/'bridge.json');path=C/'Route_TF32.npz';assert sha(path)==receipt['arms']==stress['source'] and all(sha(D/k)==v for k,v in stress['files'].items())
    assert receipt['key']==KEY and receipt['raw']['delta']>0 and receipt['primary']['delta']>0 and receipt['common']['delta']>0
    assert sha(D/'Route_TF32/scores.csv')==receipt['files']['scores.csv'];tab={q['arm']:q for q in csv.DictReader((D/'Route_TF32/scores.csv').open(encoding='utf-8-sig'))};rows=[];old={}
    with np.load(path) as f:
        ns=f['names'].tolist();assert ns==split('Hard')['val'];old['val']=previous('val',ns,f['base']);rows.append(make_result(NAME,KEY,D/'validation','val',ns,f['base'],f[KEY],tab))
    names,n,z,p,meta=data('TestFull',False);ns=names[n:];assert n==2000 and len(ns)==1000 and ns==exporter.test_names(Path(os.environ['W']).parent/'datasets/test');t=m.token(z);g,mu,gs=gallery(names,n,t,z);route=baseline('test',ns)[1]
    pred,stats=infer(route,True,t,n,z,g,mu,gs,False);arms=selected(pred,True,False);old['test']=previous('test',ns,arms['base']);rows.append(make_result(NAME,KEY,SUB,'test',ns,arms['base'],arms[KEY],None))
    assert len({r['sha256'] for r in rows})==2
    for u in rows:
        labelcounts=list(map(int,u['by_class'].split('|')));assert labelcounts[7]==labelcounts[11]==0 and sum(labelcounts)==u['changed_scores'] and sha(Path(u['path']))==u['sha256']
    table(D/'archives.csv',rows);dump(D/'exported.json',dict(base='G58-RouteBank',old_hashes=old,test=meta,actions=stats,gallery=gs,validation=receipt['source'],code=sha(Path(__file__).resolve()),frozen=sha(D/'frozen.sha256'),archives=sha(D/'archives.csv'),route=sha(D/'Route_TF32/receipt.json'),paths={r['path']:r['sha256'] for r in rows},uploaded=False,test_labels=False));print('verified',len(rows),sum(u['rows'] for u in rows),flush=True)
if __name__=='__main__':main()
