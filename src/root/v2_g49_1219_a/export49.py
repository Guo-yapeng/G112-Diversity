"""Validation archives never share a directory with test results. Offline only."""
from compare49 import *
from io import BytesIO
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from collections import Counter
SELECT=(BASE,EDGE,RSCORE,PAIR,ROUTE)

def make(names,p):
    buf=BytesIO()
    with ZipFile(buf,'w') as z:
        for n,a in zip(names,p,strict=True):
            info=ZipInfo(Path(n).stem+'.txt',(2026,12,19,0,0,0))
            body=exporter.serialize(a.tolist())[0]
            z.writestr(info,body,compress_type=ZIP_DEFLATED,compresslevel=5)
    return buf.getvalue()

def readback(src,names,expect):
    out=[]
    with ZipFile(src) as z:
        files=[Path(n).stem+'.txt' for n in names]
        assert z.testzip() is None and z.namelist()==files and len(set(files))==len(files)
        for f,a in zip(files,expect,strict=True):
            buf=z.read(f);lines=buf.splitlines()
            assert len(lines)==100 and all(len(row.split())==6 for row in lines)
            b=np.fromstring(buf.decode('ascii'),sep=' ').reshape(100,6)
            assert np.isfinite(b).all() and np.all(np.diff(b[:,5])<=0) and np.isin(b[:,0],np.arange(12)).all()
            assert (b[:,3:5]>0).all() and b.min()>=0 and b[:,1:].max()<=1
            assert corners(b).min()>=-1e-11 and corners(b).max()<=1+1e-11
            assert np.array_equal(b[:,0],a[:,0]) and np.max(abs(b[:,1:5]-a[:,1:5]))<2.1e-7
            assert np.max(abs(b[:,5]-a[:,5]))<6e-15
            assert exporter.serialize(a.tolist())[0]==buf
            out.append(b)
    return np.stack(out)

def audit_change(q,p,k):
    count,geo,rate=0,0,0
    for a,b in zip(q,p,strict=True):
        if np.array_equal(a,b):continue
        count+=1
        assert Counter(a[:,0])==Counter(b[:,0])
        assert np.array_equal(a[np.isin(a[:,0],(7,11))],b[np.isin(b[:,0],(7,11))])
        def fields(arr,key):return Counter(tuple(row) for row in arr[:,key])
        changes=fields(a,[0,1,2,3,4])-fields(b,[0,1,2,3,4])
        assert all(row[0] in (0,2) for row in changes)
        geo+=sum(changes.values())
        rate+=sum((fields(a,[0,5])-fields(b,[0,5])).values())
        if k==PAIR:assert np.array_equal(a[a[:,5]>=.5,5],b[b[:,5]>=.5,5])
    if k in (BASE,EDGE):assert rate==0
    if k in (BASE,RSCORE):assert geo==0
    return dict(changed_images=count,geometry_changes=geo,score_changes=rate)

def archive(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open('xb') as file:file.write(raw)
    assert path.read_bytes()==raw

def run():
    report=[];hashes=set()
    scores={(r['tag'],r['labels']):float(r['map_pct']) for r in csv.DictReader((D/'scores.csv').open(encoding='utf-8-sig')) if r['scope']=='all'}
    for split in ['val','test']:
        names,base,ref=frozen(split)
        if split=='test':assert names==exporter.test_names(R/'datasets/test')
        results=predict(split)
        if split=='val':
            with np.load(D/'pred_val.npz') as f:
                assert names==f['names'].tolist()
                for tag in SELECT:np.testing.assert_allclose(results[tag],f[tag],atol=1e-14,rtol=0)
        for tag in SELECT:
            p=results[tag];raw=make(names,p)
            path=(SUB if split=='test' else D/'validation')/tag/'results.zip'
            readback(BytesIO(raw),names,p)
            archive(path,raw);q=readback(path,names,p)
            if tag==BASE:ref_box=q
            checks=audit_change(q,ref_box,tag)
            dig=sha(path);assert dig not in hashes;hashes.add(dig)
            row=dict(split=split,tag=tag,path=str(path),images=len(names),rows=len(names)*100,sha256=dig,**checks,official='',v2='')
            if split=='val':
                for key,y in validation()[0].items():
                    row[key]=100*assess(q,y)['map']
                    assert abs(row[key]-scores[tag,key])<.001
            print(split,tag,checks,row['official'],row['v2'])
            report.append(row)
    save_csv('archives.csv',report)
    save('checks.json',dict(archive_count=len(hashes),crc=True,roster=True,geometry=True,protected_7_11=True,
         test_truth_used=False,submitted=False,source='G45 *_rank.npz, key rank',versions=dict(python=sys.version.split()[0],numpy=np.__version__),
         triplet_digests={s:str(np.load(D/f'edges_{s}.npz')['triplets']) for s in ['val','test']}))

if __name__=='__main__':run()
