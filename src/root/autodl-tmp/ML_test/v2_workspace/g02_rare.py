"""Post-hoc sensitivity experiment. Restore the original scores for ball and tricycle."""
from collections import Counter
import os
import numpy as np
import dual_validate as dv
import v2_entry as v
from v2_run import now, read, dump, event
from g02_cpu import SOURCES, check
from t12_eval import load_predictions
from t12_views import save_records

KEEP=(7,11)
NAME='G02-D'


def compare(run, dest, fold, diagnostic):
    root=run/f'fold{fold}'
    base=read(root/'T10-C.json')
    move=read(root/'G02-B.json')
    anchor=load_predictions(v.HERE/'dual_runs'/SOURCES[fold],base)
    reranked=load_predictions(root,move)
    rows=[]
    for a,b in zip(anchor,reranked,strict=True):
        check(a['name']==b['name'],'Unaligned records')
        original=[box for box in a['pred'] if box[0] in KEEP]
        calibrated=[box for box in b['pred'] if box[0] not in KEEP]
        pred=sorted(original+calibrated,key=lambda box:-box[-1])
        check(Counter(tuple(p[:5]) for p in pred)==Counter(tuple(p[:5]) for p in a['pred']),
              'Coordinates, classes or counts differ')
        rows.append(dict(name=a['name'],pred=pred))
    scores=dv.score_predictions(rows,fold)
    info={}
    for label in ('official','v2'):
        select=lambda s:s if label=='official' else s['dual']['v2']
        s,prior,other=map(select,(scores,base['scores'],move['scores']))
        for i,item in enumerate(s['per_class']):
            check(item==(prior if i in KEEP else other)['per_class'][i],'Changed within-class ordering')
        delta={k:100*(s[k]-prior[k]) for k in dv.KEYS}
        # Ties and candidate counts are unchanged within each class. Restore two
        # zero deltas in each resampled 12-class mean, using its ten-class diagnostic.
        diag=diagnostic['comparisons']['G02-B'][label]['without_ball_tricycle']
        check(np.isclose(delta['map'],diag['delta_pp']*10/12,atol=1e-10),'Decomposition mismatch')
        info[label]=dict(map=s['map'],delta_pp=delta,
                         conditional_95_pp=[diag[k]*10/12 for k in ('lo_pp','hi_pp')])
    entry=dict(scores=scores,snapshot=save_records(dest,f'{NAME}-fold{fold}',rows))
    check(load_predictions(dest,entry)==rows,'Replay')
    dump(dest/f'fold{fold}.json',entry)
    event(dest,'scored',fold=fold,**info)
    return info


if __name__=='__main__':
    os.umask(0o077)
    run=v.HERE/'dual_runs/g02_t10c_v2_1218_a'
    dest=run/'posthoc'
    diag=read(run/'bootstrap_all.json')
    check(diag['summary_sha256']==v.sha(run/'summary.json'),'Different G02')
    dest.mkdir(exist_ok=False)
    result={str(f):compare(run,dest,f,diag['folds'][str(f)]) for f in (0,2)}
    dump(dest/'summary.json',dict(variant=NAME,started_after_results=True,rule=__doc__,
         restored_ids=list(KEEP),folds=result,source=v.sha(run/'summary.json'),
         code_sha256=v.sha(v.HERE/'g02_rare.py'),finished=now()))
    event(dest,'completed',sha256=v.sha(dest/'summary.json'))
