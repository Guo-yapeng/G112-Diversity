"""Check predictions, weights, timing profiles and immutability of earlier anchor packages."""
from train53 import *
from zipfile import ZipFile
from collections import Counter
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def verify():
    records=[json.loads(r) for r in (D/'run.log').read_text().splitlines() if r.startswith('{')];assert records[-1]['event']=='done'
    assert all(t['max_abs']==0 for t in records if t['event']=='baseline_replay')
    assert sum(t['event']=='baseline_replay' for t in records)==5
    for t in records:
        if t['event']=='saved':assert sha(PRED/t['path'])==t['sha']
        if t['event']=='restored':
            p=RUN/(t['model']+'_'+str(t['seed'])+'.pt');assert sha(p)==t['sha'];z=torch.load(p,map_location='cpu',weights_only=True)
            assert z['code']==SRC and z['geometry']==PIN and z['roster']==sha(G51/(split(t['model'])+'.json'))
            assert all(u['mode']=='graph' and u['stats']['steps']==u['epochs']*math.ceil(u['n']/32) for u in z['metrics'])
    assert len(list(RUN.glob('*.pt')))==6
    assert all(v['max_trace']==0 and v['max_param']==0 for v in json.loads((D/'equivalence.json').read_text()).values())
    assert {u['arm'] for u in rows(D/'scores.csv') if u['model']=='Distribution'}>={'local','matched','prior','random','class','loc'}
    assert len(rows(D/'scores.csv'))==64 and len(rows(D/'archives.csv'))==10
    for t in ('gallery','test'):
        cfg=json.loads((D/(t+'_cache.json')).read_text());assert cfg['code']==sha(D/'store53.py') and sha(STORE/(t+'.pt'))==cfg['sha']
    entries=[]
    for file in [D/'archives.csv',D.parent/'v2_g49_1219_a/archives.csv',G50/'archives_test.csv',G50/'archives_val.csv']:
        for u in rows(file):
            p=Path(u['path']);assert sha(p)==u['sha256']
            if file==D/'archives.csv':
                with ZipFile(p) as z:assert z.testzip() is None and len(z.namelist())==int(u['images'])
            entries.append(p)
    print('OK',len(entries),'old and new packages, 6 head pairs, 5 replays, 2 speed parity checks',flush=True)
    with (D/'manifest.sha256').open('w') as f:
        files=sorted(p for p in D.rglob('*') if p.is_file() and p.suffix in ('.md','.py','.npz','.pt','.json','.csv','.sh','.zip'))
        for p in files+sorted(STORE.glob('*.pt'))+sorted(q for q in entries if D not in q.parents):f.write(sha(p)+'  '+str(p)+'\n')
if __name__=='__main__':verify()
