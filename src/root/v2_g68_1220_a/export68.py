"""Audited separate scene candidate. Never reads a test label."""
from local68 import *
from bridge62 import stress
from export58 import make_result,readback,exporter
SUB=Path(os.environ['W']).parent/'submissions/v2_g68_1220';NAME='G68-Neighbor';ROOT=Path(os.environ['G62'])
def replay(tag):
    kind='Route' if tag=='Hard' else 'TestRoute';s=split(tag) if tag=='Hard' else b.roster(tag);ns=s['val'];p,key=downstream(tag,ns);rec=read(D/(kind+'_features.json'));path=C/(kind+'_features.npz');assert rec['inputs']['code']==sha(D/'frozen.sha256') and rec['inputs']['base']==key and rec['sha']==sha(path) and rec['inputs']['roster']==hashlib.sha256(repr(s).encode()).hexdigest()
    with np.load(path) as q:
        assert q['names'].tolist()==ns;arms,cov,stat=summarize(p,q['i'],q['j'],q['z'],True,tag,kind)
    merged=arms[KEY];inactive=np.array([not s['refs'][n] for n in ns]);assert np.array_equal(merged[inactive],p[inactive]);assert np.array_equal(merged[np.isin(merged[:,:,0],RARE)],p[np.isin(p[:,:,0],RARE)])
    if tag=='Hard':
        src=C/'Route.npz';r=read(D/'Route/receipt.json');assert r['plan']==sha(D/'frozen.sha256') and r['arms']==sha(src) and r['source']['cache']==rec['sha'];assert min(r[k]['delta'] for k in ['raw','primary','common'])>0
        with np.load(src) as z:assert ns==z['names'].tolist();np.testing.assert_array_equal(z[KEY],merged);np.testing.assert_array_equal(z['base'],p)
    else:
        control=read(D/'TestRoute_unlabeled.json');assert control['cache']==rec and control['summary']==stat and control['test_labels']==False;assert ns==exporter.test_names(Path(os.environ['W']).parent/'datasets/test')
    return ns,p,merged,rec,stat
def main():
    check();rows=[];parents={};sources={}
    for kind,tag,root in [('val','Hard',D/'validation'),('test','TestFull',SUB)]:
        ns,p,q,rec,stat=replay(tag);z,=[a for a in csv.DictReader((ROOT/'archives.csv').open(encoding='utf-8-sig')) if a['split']==kind];path=Path(z['path']);parents[kind]=sha(path);assert z['sha256']==parents[kind];readback(path,ns,p);tab=None;sources[kind]=dict(record=rec,counts=stat)
        if kind=='val':
            assert sha(D/'Route/scores.csv')==read(D/'Route/receipt.json')['files']['scores.csv'];tab={a['arm']:a for a in csv.DictReader((D/'Route/scores.csv').open(encoding='utf-8-sig'))};stress(D,q,'G68',sha(C/'Route.npz'))
            if min(read(D/'Distribution/receipt.json')[a]['delta'] for a in ('raw','primary','common'))<=0:raise RuntimeError('source mismatch')
        item=make_result(NAME,KEY,root,kind,ns,p,q,tab);counts=list(map(int,item['by_class'].split('|')));assert counts[7]==counts[11]==0 and sum(counts)==item['changed_scores'] and sha(Path(item['path']))==item['sha256'];rows.append(item)
    table(D/'archives.csv',rows);dump(D/'exported.json',dict(base='G62-Foreground',old_hashes=parents,inputs=sources,code=sha(Path(__file__).resolve()),frozen=sha(D/'frozen.sha256'),archives=sha(D/'archives.csv'),source=sha(D/'Route/receipt.json'),bridge=sha(D/'bridge.json'),paths={r['path']:r['sha256'] for r in rows},uploaded=False,test_labels=False));print('verified',len(rows),sum(r['rows'] for r in rows),flush=True)
if __name__=='__main__':main()
