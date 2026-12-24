"""G28-C: export the original Matched ablation and an exploratory class-preserving ablation.
Only prediction data enter blend(). Keep the original evaluation and exports immutable.
"""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import os

if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='2')

import g28_mix as mix
import g28_combine as stage
from g28_mix import check

KEEP=(7,11)
ORIGINAL=mix.apply
TAGS={'Matched':'G28-C-Matched','Protect':'G28-C-Protect'}
RULE=dict(base=mix.RULE,arms=list(TAGS),keep=list(KEEP),
          change='Protect retains predicted ball and tricycle rows from G25-A. No independent additions.',
          status='Matched preplanned. Protect exploratory after examining Fold 0 results.')

def blend(base,rows,names):
    variants, orig = ORIGINAL(base,rows,names)
    source=variants['Matched']
    out=[]
    changed=kept=0
    for left,right in zip(base,source,strict=True):
        p=left['pred']
        m=right['pred']
        check(Counter(item[0] for item in p)==Counter(item[0] for item in m),'Class totals changed')
        fixed=[item for item in p if item[0] in KEEP]
        result=sorted(fixed+[item for item in m if item[0] not in KEEP],key=lambda x:-x[-1])
        mix.validate(result)
        check([v for v in result if v[0] in KEEP]==fixed,'Changed protected predictions')
        check([v for v in result if v[0] not in KEEP]==[v for v in m if v[0] not in KEEP],'Changed other classes')
        kept+=len(fixed)
        changed+=int(result!=m)
        out.append(dict(name=left['name'],pred=result))
    return dict(Matched=source,Protect=out),dict(matches=orig['matches'],kept=kept,changed_images=changed,added=0)

def main():
    from v2_run import read,dump,event,now
    from v2_entry import INPUT_HASH
    check(__debug__,'Run with assertions enabled')
    root=Path(os.environ['G28'])
    target=root/'extra'
    target.mkdir(mode=0o700)
    try:
        q=read(root/'queue/summary.json')
        check(q['best']['epoch']==12 and not q['submitted'],'Wrong source')
        val=read(root/'paired/summary.json')
        test=read(root/'test/summary.json')
        check(stage.sha(root/'paired/summary.json')=='0724e314f67a13f646ab11de360a2babfbf239fb59cc002474a9096e66d72366'
              and stage.sha(root/'test/summary.json')=='31de140cf0d016917ad6be6e2e581e431a5ce8aa44fdce797d97e6f11bfc72d6',
              'Mismatched G28 reports')
        check(test['plan']['checkpoint']['sha256']==q['best']['ema_sha256'],'Test EMA drift')
        check(stage.code()==val['plan']['code'] and mix.RULE==val['plan']['rule'],'Fusion rules changed')
        for mode,src,sha in [('val',root/'B'/q['best']['file'],q['best']['predictions_sha256']),
                            ('test',root/'test/test.json.gz',test['snapshot']['sha256'])]:
            folder=target/mode
            folder.mkdir(mode=0o700)
            check(stage.sha(src)==sha,'Prediction file drift')
            event(target,'starting',mode=mode)
            plan=dict(start=now(),mode=mode,rule=RULE,v2=INPUT_HASH,code=stage.code(),extra=stage.sha(Path(__file__)),
                      test=mode=='test',training=False,submitted=False,source=dict(file=str(src),sha256=sha))
            with patch.object(mix,'apply',blend),patch.object(stage,'TAGS',TAGS):
                if mode=='val':
                    results=stage.validation(folder,src,plan)
                    for arm in ('control','Matched'):
                        for key in ('scores','class_delta','delta','hits'):
                            check(results['arms'][arm][key]==val['arms'][arm][key],arm+' replay mismatch: '+key)
                    for lab in ('official','v2'):
                        scores={k:(d['scores'] if lab=='official' else d['scores']['dual']['v2'])
                                for k,d in results['arms'].items()}
                        for i,v in enumerate(scores['Protect']['per_class']):
                            want=scores['control' if i in KEEP else 'Matched']['per_class'][i]
                            check(v==want,'Unexpected per-class result')
                else:
                    results=stage.export(folder,src,plan)
            check(stage.sha(src)==sha,'Source changed')
            dump(folder/'summary.json',dict(plan=plan,finished=now(),training=False,submitted=False,**results))
            event(target,'verified',mode=mode,summary=stage.sha(folder/'summary.json'))
        event(target,'complete',packages=list(TAGS.values()),submitted=False)
    except BaseException as exc:
        event(target,'failed',error=repr(exc))
        raise

if __name__=='__main__':
    main()
