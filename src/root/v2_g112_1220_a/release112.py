"""Exact validation replays, signed in-memory input lineage, full ZIP readback, and preservation of every primary box."""
from mixture112 import *
from export49 import make,archive,readback
from io import BytesIO
from collections import Counter
import csv
NAMES={'priors':'G112-Diversity'};ROOT=Path(os.environ['W']).parent/'submissions/v2_g112_1220'
def validate_plan():
    check()
    for row in (D/'release.sha256').read_text().splitlines():
        h1,n=row.split('  ');assert sha(D/n)==h1
    return sha(D/'release.sha256')

def report(k,arm):
    d=D/k;receipt=read(d/'receipt.json');assert receipt['key']==arm and receipt['primary']['lo']>0.;src=d/'scores.csv';assert sha(src)==receipt['files'][src.name];scores={r['arm']:r for r in csv.DictReader(src.open(encoding='utf-8-sig'))};vals={z:{m:float(scores[arm][m])-float(scores[z][m]) for m in ('map','raw_map','map_excl_7_11','ap50','ap75')} for z in ('base','balance','paired','integrated')};assert min(vals['base'].values())>0. and min(vals[ctrl]['map'] for ctrl in ('balance','paired'))>0.;assert vals['base']['map']>(.095 if k in ('Route','Hard') else .135);print('validated',k,vals['base'],flush=True);return vals

def preserved(before,after,limit):
    changed=(before!=after).any((1,2));assert changed.any();stats=Counter();stats['changed_images']=int(changed.sum());cls=[0]*12
    for a,b in zip(before,after,strict=True):
        keep=np.isin(a[:,0],RARE);np.testing.assert_array_equal(a[keep],b[np.isin(b[:,0],RARE)]);assert any(np.array_equal(t,a[0]) for t in b);old=Counter(map(tuple,a[:,:5]));new=Counter(map(tuple,b[:,:5]));high=Counter(map(tuple,a[a[:,5]>=limit,:5]));assert not (high-new);delta=new-old;cnt=sum(delta.values());assert cnt<=5 and cnt==sum((old-new).values());stats['new_boxes']+=cnt;stats['with_new']+=int(cnt>0);stats['new_max']=max(stats['new_max'],cnt)
        for row,n in delta.items():cls[int(row[0])]+=n
    assert cls[7]==cls[11]==0 and sum(cls)>0;return dict(**stats,classes=cls)

def emit(ns,k,arms,meta,key):
    test=k=='TestFull';assert k in ('Route','TestFull') and len(set(ns))==len(ns)==(1000 if test else 667) and not meta['query_labels'] and not meta['mode']['query_labels'];p=arms['base'];q=arms[key];a=verify_parent()['arms']['TestFull' if test else 'Hard'];assert a['sha256']==sha(Path(a['path']))==hashlib.sha256(make(ns,p)).hexdigest();before=readback(Path(a['path']),ns,p);raw=make(ns,q);after=readback(BytesIO(raw),ns,q);info=preserved(before,after,.005);assert info['new_boxes']<=meta['mode']['counts']['single'];path=(ROOT if test else D/'validation')/NAMES[key]/'results.zip';archive(path,raw);assert sha(path)==hashlib.sha256(raw).hexdigest();np.testing.assert_array_equal(readback(path,ns,q),after);print('verified',k,sha(path),info,flush=True);return dict(images=len(ns),rows=len(ns)*100,images_changed=info['changed_images'],sha256=sha(path),path=str(path),parent=a['sha256'],diagnostics=info,exact=hashpred(q),inputs=meta)

def run(key):
    filename=D/(NAMES[key]+'.json');assert not filename.exists();plan=validate_plan();reports={};receipts={};archives={}
    for k in ('Distribution','Random','Route','Hard'):reports[k]=report(k,key)
    for tag in ('Distribution','Random','Hard'):
        for ns,k,arms,meta in experiment(tag):
            assert confirm(D,C,k,ns,arms)['source']==meta;receipts[k]=sha(D/k/'receipt.json');print('exact',k,flush=True)
            if k=='Route':archives['Hard']=emit(ns,k,arms,meta,key)
    assert len(receipts)==4 and plan==validate_plan();sample,=list(experiment('TestFull'));archives['TestFull']=emit(*sample,key);assert validate_plan()==plan;dump(filename,dict(arms=archives,policy=key,validation=reports,receipts=receipts,plan=plan,test_labels=False))
if __name__=='__main__':run(sys.argv[1])
