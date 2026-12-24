from combine81 import *
from export49 import archive,make,readback
from export68 import replay
import csv
SUB=Path(os.environ['W']).parent/'submissions/v2_g81_1220/G81-Peak/results.zip'
def verify():
    check('frozen.sha256');stats={}
    for k in ('Route','Hard','Distribution','Random'):
        dest=D/k;r=read(dest/'receipt.json');assert all(sha(dest/f)==h for f,h in r['files'].items());assert sha(C/(k+'.npz'))==r['arms'] and r['plan']==sha(D/'frozen.sha256')
        scores={v['arm']:v for v in csv.DictReader((dest/'scores.csv').open(encoding='utf-8-sig'))};d={j:float(scores['loc'][j])-float(scores['base'][j]) for j in ('map','raw_map','map_excl_7_11')};stats[k]=d
        if k in ('Distribution','Random'):assert min(d.values())>0
        if k=='Route':assert min(d.values())>-.05
    return stats
def run():
    stats=verify();out={};
    for tag in ['Hard','TestFull']:
        ns,_,p,_,_=replay(tag);tracks,rec=load(tag,ns);v,_=compose(p,tracks,tag in ['Hard','TestFull'],['loc']);q=v['loc'];kind='val' if tag=='Hard' else 'test';src=Path(os.environ['G68']);file,=[Path(u['path']) for u in csv.DictReader((src/'archives.csv').open(encoding='utf-8-sig')) if u['split']==kind];assert sha(file)==read(src/'exported.json')['paths'][str(file)];parent=readback(file,ns,p)
        if tag=='Hard':
            with np.load(C/'Route.npz') as a:np.testing.assert_array_equal(a['loc'],q);np.testing.assert_array_equal(a['base'],p)
        path=D/'validation/G81-Peak/results.zip' if tag=='Hard' else SUB;archive(path,make(ns,q));final=readback(path,ns,q);np.testing.assert_array_equal(final[:,:,[0,5]],parent[:,:,[0,5]]);keep=np.isin(parent[:,:,0],RARE);np.testing.assert_array_equal(parent[keep],final[keep]);m=(parent!=final).any(2)
        out[kind]=dict(path=str(path),sha256=sha(path),parent=sha(file),tracks=rec['sha'],images=len(ns),lines=100*len(ns),changed_images=int(m.any(1).sum()),changed_boxes=int(m.sum()),classes=np.bincount(parent[m,0].astype(int),minlength=12).tolist());print(kind,out[kind],flush=True)
    dump(D/'release.json',dict(arms=out,code=sha(D/'release81.py'),plan=check('frozen.sha256'),metrics=stats,policy='loc_only',test_labels=False))
if __name__=='__main__':run()
