"""Offline only. Separate verification packages, no uploading."""
from score53 import *
from store53 import W,a
from io import BytesIO
from export49 import make,readback,archive,exporter
from score50 import baseline
from pathlib import Path
SELECT={'G53-Paired':'matched','G53-Memory':'cross','G53-Loc':'cross_loc','G53-RouteMemory':'route_cross','G53-RouteLoc':'route_cross_loc'}
SUB=W.parent/'submissions/v2_g53_1219'
def run(which):
    test=which=='test';model='G29' if test else 'G28';folder=SUB if test else D/'validation';tag='TestFull' if test else 'Hard';mask=active(tag,roster(tag)['val'])
    score={u['arm']:u for u in csv.DictReader((D/'scores.csv').open(encoding='utf-8-sig')) if u['model']=='G28'}
    rows=[];f=PRED/(model+'.npz');pins=[json.loads(r) for r in (D/'run.log').read_text().splitlines() if r.startswith('{')]
    assert sha(f)==next(u['sha'] for u in pins if u['event']=='saved' and u['path']==f.name)
    with np.load(f) as data:
        ns=data['names'].tolist();assert ns==roster(tag)['val']
        if test:assert ns==exporter.test_names(W.parent/'datasets/test') and len(ns)==1000
        else:assert ns==a.VAL and len(ns)==667
        assert np.array_equal(baseline(which,ns)[1],data['route'])
        for name,k in SELECT.items():
            pred=data[k];reference=data['route' if k.startswith('route') else 'base'];changed=(np.abs(pred-reference).max((1,2))>1e-6)
            if k!='matched':assert not changed[~mask].any() and np.array_equal(pred[~mask],reference[~mask])
            dest=folder/name/'results.zip';blob=make(ns,pred);readback(BytesIO(blob),ns,pred);archive(dest,blob);rebuilt=readback(dest,ns,pred)
            row=dict(split=which,tag=name,arm=k,path=str(dest),sha256=sha(dest),images=len(ns),rows=len(ns)*100,changed=int(changed.sum()),v2='',raw='')
            if not test:
                for metric,lab in [('v2','v2'),('raw','official')]:
                    v=100*calc(ns,rebuilt,lab)['map'];row[metric]=v;assert abs(v-float(score[k]['map' if metric=='v2' else 'raw']))<1e-7,(name,v)
            print(which,name,row['changed'],row['v2'],row['sha256'][:10],flush=True);rows.append(row)
    assert len({v['sha256'] for v in rows})==len(rows);return rows
if __name__=='__main__':
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as pool:rows=list(pool.map(run,['val','test']))
    table('archives.csv',sum(rows,[]));event('done',files=sum(map(len,rows)))
