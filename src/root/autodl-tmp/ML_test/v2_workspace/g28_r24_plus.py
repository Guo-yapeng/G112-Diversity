"""Exploratory G28-R24-ProtectJoint. Same frozen match and addition settings.
Class protection applies to scores, geometry, new proposals and displaced rows.
"""
from collections import Counter
import os
from pathlib import Path
from unittest.mock import patch

if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='2')

import numpy as np
import g28_mix as mix
import g28_combine as stage
import g28_extra as extra
from g28_mix import check
from t12_fusion import _pairs

NAME='G28-R24-ProtectJoint'
KEY='ProtectJoint'
RULE=dict(source=mix.RULE,keep=list(extra.KEEP),exploratory=True,
          base='Protect',add='Joint except blocked classes are never changed, added or displaced',
          note='Chosen after observing Fold 0 aggregate results. No fitting, no per-image adjustments.')

def combine(base,rows,names):
    protected,detail=extra.blend(base,rows,names)
    answers=[]
    additions=Counter()
    changed=0
    for anchor,row,prot in zip(base,rows,protected['Protect'],strict=True):
        a,b,p=map(lambda r:mix.validate(r['pred']),(anchor,row,prot))
        _,j=_pairs(a,b,mix.RULE['match_iou'])
        used=np.isin(b[:,0],extra.KEEP)
        used[j]=True
        keep=np.isin(p[:,0],extra.KEEP)
        movable=p[~keep]
        # The protected predictions already occur unchanged in a (for overlap checks).
        if len(movable)>=mix.RULE['joint']['max_per_frame']:
            moved,types=mix._independent(movable,a,b,used)
        else:
            moved,types=movable,[]
        check(not set(types).intersection(extra.KEEP),'Protected class added')
        if types:
            changed+=1
            additions.update(types)
            result=mix._ordered(np.vstack((p[keep],moved)))
            pred=[[int(c),x,y,w,h,s] for c,x,y,w,h,s in result.tolist()]
        else:
            pred=prot['pred']
        mix.validate(pred)
        check([v for v in pred if v[0] in extra.KEEP]==[v for v in anchor['pred'] if v[0] in extra.KEEP],
              'Protected rows changed')
        answers.append(dict(name=row['name'],pred=pred))
    return {'Protect':protected['Protect'],KEY:answers},dict(protect=detail,additions=sum(additions.values()),
             frames_with_additions=changed,by_class=[additions[c] for c in range(12)])

def compare(dest,report):
    from v2_entry import prepared
    from t12_eval import labels,load_predictions
    import g02_bootstrap as boot
    import t12_stats as paired
    import t06_hits as hits
    ds=prepared(0,'val')
    scenes={n:ds.info[n]['scene_group'] for n in ds.names}
    labs=labels(ds)
    ids,weights,totals,n,omit=boot.design(scenes,labs)
    frames={}
    stats={}
    for k in ('Protect',KEY):
        item=report['arms'][k]
        frames[k]=load_predictions(dest,item)
        samples=boot.collect(frames[k],scenes,ids,labs)
        stats[k]={}
        for lab in labs:
            s=item['scores'] if lab=='official' else item['scores']['dual']['v2']
            stats[k][lab]=paired.scores(samples[lab],s,weights,totals[lab],test=True)
    report['vs_protect']={lab:boot.contrast(stats[KEY][lab]-stats['Protect'][lab],n,omit) for lab in labs}
    report['hits_vs_protect']=stage.with_net(hits.compare(frames['Protect'],frames[KEY],labs,scenes))

def main():
    from v2_run import read,dump,event,now
    from v2_entry import INPUT_HASH
    root=Path(os.environ['G28'])
    r=root/'round24'
    d=r/'plus'
    d.mkdir(mode=0o700)
    try:
        q=read(r/'queue/summary.json')
        row=q['exported']
        known=read(r/'paired_020/summary.json')
        test=read(r/'test/summary.json')
        check(q['global_best']==row and row['epoch']==20 and row['ema_sha256']==test['plan']['checkpoint']['sha256'],
              'Wrong source')
        check(known['plan']['code']==stage.code() and known['plan']['rule']==mix.RULE,'Frozen source drift')
        for mode,src,h in [('val',root/'B'/row['file'],row['predictions_sha256']),
                           ('test',r/'test/test.json.gz',test['snapshot']['sha256'])]:
            check(stage.sha(src)==h,'Changed predictions')
            event(d,'start',mode=mode)
            dest=d/mode
            dest.mkdir(mode=0o700)
            plan=dict(start=now(),mode=mode,test=(mode=='test'),training=False,submitted=False,
                      v2=INPUT_HASH,checkpoint=row['ema_sha256'],rule=RULE,code=stage.code(),
                      script=stage.sha(Path(__file__)),extra=stage.sha(Path(extra.__file__)),
                      source=dict(file=str(src),sha256=h))
            with patch.object(mix,'apply',combine),patch.object(stage,'TAGS',{KEY:NAME}):
                if mode=='val':
                    outcome=stage.validation(dest,src,plan)
                    for key in ('control','Protect'):
                        for field in ('scores','class_delta','delta','hits'):
                            check(known['arms'][key][field]==outcome['arms'][key][field],'Validation replay drift')
                    compare(dest,outcome)
                else:
                    outcome=stage.export(dest,src,plan)
            check(stage.sha(src)==h,'Source drift')
            dump(dest/'summary.json',dict(plan=plan,finished=now(),training=False,submitted=False,**outcome))
            event(d,'verified',mode=mode,sha256=stage.sha(dest/'summary.json'))
        event(d,'complete',package=NAME,submitted=False)
    except BaseException as exc:
        event(d,'failed',error=repr(exc))
        raise

if __name__=='__main__':
    main()
