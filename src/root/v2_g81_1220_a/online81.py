from pathlib import Path
import os,csv,zipfile
from flow55 import sha,read
from probe55 import table
D=Path(os.environ['G81']);rows=[]
for gen,name,score in [(68,'G68-Neighbor',.595),(77,'G77-Blend',.553),(77,'G77-Views',.550)]:
    root=Path(os.environ['G'+str(gen)]);manifest=root/'archives.csv';info=read(root/'exported.json');assert info['archives']==sha(manifest);x,=[q for q in csv.DictReader(manifest.open(encoding='utf-8-sig')) if q['split']=='test' and q['tag']==name];file=Path(x['path']);assert sha(file)==x['sha256']==info['paths'][str(file)]
    with zipfile.ZipFile(file) as f:assert f.testzip() is None and len(f.namelist())==1000 and all(len(f.read(k).splitlines())==100 for k in f.namelist())
    rows.append(dict(archive=name,online='%.3f'%score,source='user_report_by_variant',local_test_labels=False,archive_sha256=x['sha256'],path=str(file)))
table(D/'online.csv',rows);print('three archive identities verified; user-reported scores only')
