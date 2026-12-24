"""Full-route export only after replay of the independently certified input streams."""
from guided93 import *
from export49 import readback,make,archive
import csv
NAMES={'guided':'G93-Guided','coupled':'G93-Coupled','full':'G93-Stack','original':'G93-Zoom','geometry':'G93-Precision','independent':'G93-Guard','gentle':'G93-Gentle','plus':'G93-Recall','recover':'G93-Recover','small':'G93-Small','unfamiliar':'G93-Novel'}
ROOT=Path(os.environ['W']).parent/'submissions/v2_g93_1220'

def evaluate(arm):
    stats={}
    for kind in ['Distribution','Random','Route','Hard']:
        d=D/kind;v={a['arm']:a for a in csv.DictReader((d/'scores.csv').open(encoding='utf-8-sig'))};stat={k:float(v[arm][k])-float(v['base'][k]) for k in ('map','raw_map','map_excl_7_11','ap75')};stats[kind]=stat;score=min(stat[k] for k in ('map','raw_map','map_excl_7_11'));print(kind,stat,flush=True)
        if kind in ('Distribution','Random'):assert score>0
        if kind=='Route':assert score>-.05
    return stats

def validate(tag):
    for ns,kind,arms,meta in experiment(tag):
        rec=confirm(D,C,kind,ns,arms);assert rec['source']==meta;print('digest validated',kind,flush=True)
        if kind=='Route':yield ns,arms,meta

def emit(arm,tag,ns,vv,meta):
    test=tag=='TestFull';name=NAMES[arm];path=(ROOT if test else D/'validation')/name/'results.zip';p=vv['base'];q=vv[arm];old=read(Path(os.environ['G81'])/'release.json')['arms']['test' if test else 'val'];src=Path(old['path']);assert sha(src)==old['sha256'];base=readback(src,ns,p);assert len(ns)==(1000 if test else 667) and len(set(ns))==len(ns) and not meta['query_labels'];archive(path,make(ns,q));final=readback(path,ns,q);np.testing.assert_array_equal(base[np.isin(base[:,:,0],RARE)],final[np.isin(final[:,:,0],RARE)]);m=(base!=final).any(2);assert m.any()
    if arm not in ('plus','recover'):np.testing.assert_array_equal(np.sort(base[:,:,0],1),np.sort(final[:,:,0],1))
    if arm in ('geometry','original'):np.testing.assert_array_equal(base[:,:,[0,5]],final[:,:,[0,5]])
    result=dict(path=str(path),sha256=sha(path),parent=old['sha256'],images=len(ns),rows=len(ns)*100,images_changed=int(m.any(1).sum()),ordered_lines_changed=int(m.sum()),inputs=meta);print(tag,name,result['sha256'],result['images_changed'],flush=True);return result

def run(arm):
    check();assert not (D/(NAMES[arm]+'.json')).exists();stats=evaluate(arm);out={}
    for tag in ['Distribution','Random','Hard']:
        for ns,arms,meta in validate(tag):out['Hard']=emit(arm,tag,ns,arms,meta)
    assert 'Hard' in out
    for ns,kind,arms,meta in experiment('TestFull'):
        assert kind=='TestFull';out[kind]=emit(arm,kind,ns,arms,meta)
    assert 'TestFull' in out;dump(D/(NAMES[arm]+'.json'),dict(arms=out,validation=stats,plan=check(),policy=arm,code=sha(D/'release93.py'),calibration=sha(D/'TestFull/calibrator.npz'),test_labels=False))
if __name__=='__main__':run(sys.argv[1])
