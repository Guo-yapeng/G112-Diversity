"""Apply the same six G28 ablations to one EMA. No test labels or fitted coefficients."""
from pathlib import Path
import json
import os
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='2')

import g28_combine as stage
import g28_mix as mix
import g28_extra as extra
from g28_mix import check

ORDER=('Protect','Box','Matched','Support','Joint','Single')
TAGS={key:'G28-R24-'+key for key in ORDER}
OLD={**stage.TAGS,**extra.TAGS}

def combined(base,rows,names):
    original,changes=extra.ORIGINAL(base,rows,names)
    protected,detail=extra.blend(base,rows,names)
    check(protected['Matched']==original['Matched'],'Different matched predictions')
    original['Protect']=protected['Protect']
    check(set(original)==set(ORDER),'Unexpected arms')
    return original,dict(**changes,protect=detail)

def process(mode,dest,src):
    from v2_run import read
    check(mode in ('val','test'),'Specify val or test')
    # Use the original evaluator and serializer. The only new arm is the already
    # tested Protect transform, with the same frozen predictions for classes 7 and 11.
    with patch.object(mix,'apply',combined),patch.object(stage,'TAGS',TAGS),\
            patch.object(sys,'argv',['g28_combine.py',mode,str(dest),str(src)]):
        stage.main()
    data=read(dest/'summary.json')
    if mode=='val':
        arms=data['arms']
        check(set(arms)==set(ORDER)|{'control'},'Incomplete evaluation')
        for label in ('official','v2'):
            scores={k:v['scores'] if label=='official' else v['scores']['dual']['v2'] for k,v in arms.items()}
            for i,item in enumerate(scores['Protect']['per_class']):
                check(item==scores['control' if i in extra.KEEP else 'Matched']['per_class'][i],
                      'Protected class drift')
    else:
        check(set(data['packages'])==set(TAGS.values()),'Incomplete export')
    return data

def replay():
    from v2_run import read,dump,now
    root=Path(os.environ['G28'])
    r=root/'round24'
    ref=read(root/'paired/summary.json')['arms']
    ref.update(read(root/'extra/val/summary.json')['arms'])
    # Disposable fixture outputs, never reported as results for the continuation.
    with tempfile.TemporaryDirectory(dir=r) as folder:
        path=Path(folder)
        valid=process('val',path/'val',root/'B/val_012.json.gz')
        for arm in valid['arms']:
            for key in ('scores','delta','class_delta','hits'):
                check(valid['arms'][arm][key]==ref[arm][key],arm+' validation replay differs')
        exported=process('test',path/'test',root/'test/test.json.gz')
        for key,name in TAGS.items():
            current=path/'test'/exported['packages'][name]['file']
            oldroot=root/('extra/test' if key in extra.TAGS else 'export')
            with ZipFile(current) as a,ZipFile(oldroot/'exports'/OLD[key]/'results.zip') as b:
                check(a.namelist()==b.namelist() and len(a.namelist())==1000 and
                      all(a.read(f)==b.read(f) for f in a.namelist()),'TXT replay differs: '+key)
    dump(r/'replay.json',dict(time=now(),epoch=12,fixture_only=True,arms=list(ORDER),equal_txt=6000,
                              dual_equal=True,script=stage.sha(Path(__file__)),code=stage.code(),
                              extra=stage.sha(Path(extra.__file__))))
    print('REPLAY_OK')

if __name__=='__main__':
    if sys.argv[1:] == ['replay']:
        replay()
    else:
        process(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
