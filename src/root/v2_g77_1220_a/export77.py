from refit77 import D,C,os,Path,sha,read,dump,check,table,np
from export58 import make_result,readback,exporter
from mix61 import restore,split
import csv
SUB=Path(os.environ['W']).parent/'submissions/v2_g77_1220'
LAB=Path(os.environ['LAB']);TAGS={'views':'G77-Views','blend':'G77-Blend'}
def data(tag):
    rec=read(D/(tag+'_replay.json'));path=C/(tag+'_replay.npz');assert rec['sha']==sha(path) and rec['code']==sha(D/'replay77.py') and rec['plan']==sha(D/'replay.sha256') and rec['test']==(tag=='TestFull') and not rec['test_labels']
    with np.load(path) as a:ns=a['names'].tolist();p={k:a[k] for k in ['spatial','views','appearance','neighbor','blend']}
    assert ns==(exporter.test_names(SUB.parent.parent/'datasets/test') if tag=='TestFull' else split(tag)['val']);assert rec['images']==len(ns)
    for k in p:restore(p['views'],p[k]);assert np.all(np.isfinite(p[k])) and np.all((p[k][:,:,5]>=0)&(p[k][:,:,5]<=1))
    return ns,p,rec
def tab(tag):
    out={}
    for k,arm in [(60,'views'),(72,'blend')]:
        path=Path(os.environ['G'+str(k)])/tag;rec=read(path/'receipt.json');assert sha(path/'scores.csv')==rec['files']['scores.csv'];u,=[r for r in csv.DictReader((path/'scores.csv').open(encoding='utf-8-sig')) if r['arm']==arm];out[arm]=u
    return out
def run():
    check();records={};out=[];comparisons=[];counts={}
    for tag in ['Hard','Distribution','Random','TestFull']:
        ns,p,r=data(tag);records[tag]=sha(D/(tag+'_replay.json'));baseline=p['views'];aligned=restore(baseline,p['blend']);diff=baseline[:,:,5]!=aligned[:,:,5];counts[tag]=dict(images=int(diff.any(1).sum()),scores=int(diff.sum()),positive=int((aligned[:,:,5]>baseline[:,:,5]).sum()),negative=int((aligned[:,:,5]<baseline[:,:,5]).sum()),same_coordinates=True)
        if tag!='TestFull':
            w=LAB/'four'/(tag+'.csv');assert sha(w)==read(w.with_suffix('.json'))['paired'];rows=list(csv.DictReader(w.open(encoding='utf-8-sig')));scores=tab(tag)
            for lab,field in [('v2','map'),('official','raw_map')]:
                u,=[a for a in rows if (a['arm'],a['ref'],a['labels'],a['metric'])==('blend','views',lab,'map')];assert float(u['lo'])>0 and abs(float(u['delta'])-(float(scores['blend'][field])-float(scores['views'][field])))<1e-8;comparisons.append(u)
        if tag not in ('Hard','TestFull'):continue
        which='test' if tag=='TestFull' else 'val';directory=SUB if which=='test' else D/'validation';result={}
        for name,pack in TAGS.items():
            parent=p['spatial'] if name=='views' else p['views'];item=make_result(pack,name,directory,which,ns,parent,p[name],None if which=='test' else scores);out.append(item);result[name]=readback(Path(item['path']),ns,p[name])
            if name=='blend':assert item['changed_scores']==counts[tag]['scores'] and item['changed_images']==counts[tag]['images']
        assert all(sorted(map(tuple,x[:,:5]))==sorted(map(tuple,y[:,:5])) for x,y in zip(result['views'],result['blend'],strict=True))
    assert len(out)==4 and len({v['sha256'] for v in out})==4;table(D/'archives.csv',out);table(D/'paired.csv',comparisons);dump(D/'exported.json',dict(archives=sha(D/'archives.csv'),paired=sha(D/'paired.csv'),code=sha(D/'export77.py'),frozen=sha(D/'frozen.sha256'),replay=records,paths={v['path']:v['sha256'] for v in out},counts=counts,uploaded=False,test_labels=False,primary_replaced=False));print('EXPORTED',counts,flush=True)
if __name__=='__main__':run()
