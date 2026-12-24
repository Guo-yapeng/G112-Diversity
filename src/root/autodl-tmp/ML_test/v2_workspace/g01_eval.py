"""Paired G01 validation with a fixed four-view anchor and a complete crossed comparison."""
import gc
import time
import torch
import t05
import t09
import t09_tiles as tile
import t12_views as tv
import t34_train as ft
import v2_entry as v
from t12_eval import load_predictions
from v2_entry import require, sha
from v2_run import dump, read, event, now, environment, space

CONTROL=tv.ROOT/'t08_t10_s03_v2_f0_1217_b'/'T10'
DIGEST='e0771aff9cf1714dc537af85471e31f3fab368ef3c2cc97c3c5c8290769e61ad'
PRIMARY='G01-tiles'
PAIRS={'G01-tiles':'T10-C','G01-all':'T10-C','G01-oldtiles':'T10-C','G01-four':'T10-B'}


def delta(a,b):
    def one(s,t):
        require([c['name'] for c in s['per_class']]==[c['name'] for c in t['per_class']],'Class order')
        result={k:100*(s[k]-t[k]) for k in ['map','ap50','ap75']}
        result['per_class']={x['name']:{k:100*(x[k]-y[k]) for k in ['ap','ap50','ap75']}
                             for x,y in zip(s['per_class'],t['per_class'],strict=True)}
        return result
    return dict(official=one(a,b),v2=one(a['dual']['v2'],b['dual']['v2']))


def controls():
    require(sha(CONTROL/'summary.json')==DIGEST,'Different T10 run')
    report=read(CONTROL/'summary.json')
    require(report['replayed'] and report['choice_base']=='four' and report['choice_mode']=='weak'
            and report['rule']==t09.RULE and report['fold']==0,'Different T10 rule')
    require(all(sha(v.HERE/f)==report['code'][f] for f in t09.sources()),'Different fusion or scores')
    recorded={k:report['variants'][k] for k in ('T10-B','T10-C')}
    four=t09.checked(CONTROL,recorded['T10-B'])
    old=t09.replay_tiles(CONTROL,report['tiles'])
    require(t09.combine(four,old,'weak')==t09.checked(CONTROL,recorded['T10-C']),'T10-C replay failed')
    return recorded,four,old,report['tiles']['forward_s']


def evaluate(root,ref):
    environment(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tile.self_test()
    t05.self_test()
    require(space()>1.5,'Disk budget')
    dest=root/'comparison'
    dest.mkdir(mode=0o700,exist_ok=False)
    run=root/'G01'
    train=read(root/'summary.json')
    cfg=read(run/'config.json')
    rc=read(run/'recheck.json')
    ds=v.prepared(0,'val')
    require(train['complete']['steps']==672 and cfg['fold']==0 and cfg['train_labels']=='v2'
            and cfg['source_checkpoint']==ref['checkpoint'] and read(root/'roster.json')['val']==ds.names
            and read(root/'plan.json')['config']==cfg and train['recheck']==rc
            and rc['checkpoint']==read(run/'best.json') and rc['epoch']==train['complete']['best_epoch'],
            'Training provenance or fold')
    tv.check_scores(rc['validation'],ref['scores'])
    deps=read(root/'evaluation.json')
    plan=dict(started=now(),fold=0,primary=PRIMARY,comparisons=PAIRS,control_sha256=DIGEST,
              checkpoint=rc['checkpoint'],training_sha256=sha(root/'summary.json'),
              code=deps,rule=t09.RULE,labels=['official','v2'],precision='FP32',tf32=False)
    dump(dest/'plan.json',plan)
    event(dest,'control_replay')
    results,anchor,prior,prior_cost=controls()
    require([r['name'] for r in anchor]==ds.names,'Different control images')
    anchor_cost=results['T10-B']['forward_s']
    event(dest,'reproduced',control='T10-C')
    ema=ft.restore(run,'best',cfg)['ema']
    model,_=tv.build(ema,1536)
    info,boxes=t09.archive_tiles(dest,model,t09.TileFrames(ds))
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def combine(name,base,crops,cost):
        start=time.monotonic()
        rows=t09.combine(base,crops,'weak')
        results[name]=t09.save_result(dest,name,rows,cost,time.monotonic()-start,name)

    combine(PRIMARY,anchor,boxes,anchor_cost+info['forward_s'])
    dump(dest/'primary.json',delta(results[PRIMARY]['scores'],results['T10-C']['scores']))
    views=t05._views(dest,ema,rc['validation'],ds.names)
    dump(dest/'views.json',views)
    preds={k:load_predictions(dest,r) for k,r in views.items()}
    require(preds['native']==load_predictions(run,dict(snapshot=rc['snapshot'],scores=rc['validation'])),
            'Native G01 replay failed')
    variant,keys=t05.VARIANTS['T05-D']
    require(variant=='weak4' and keys==['native','flip','small','large'],'Four-view protocol changed')
    cost=round(sum(views[k]['forward_s'] for k in keys),4)
    start=time.monotonic()
    four=t05.merge_views(preds,keys,variant)
    results['G01-four']=t09.save_result(dest,'G01-four',four,cost,time.monotonic()-start,'G01-four')
    combine('G01-all',four,boxes,cost+info['forward_s'])
    combine('G01-oldtiles',four,prior,cost+prior_cost)
    event(dest,'rechecking')
    fresh=t05.merge_views({k:load_predictions(dest,r) for k,r in views.items()},keys,variant)
    require(fresh==t09.checked(dest,results['G01-four']),'Four-view replay failed')
    replay=t09.replay_tiles(dest,info)
    for key,base,crops in [(PRIMARY,anchor,replay),('G01-all',fresh,replay),('G01-oldtiles',fresh,prior)]:
        require(t09.combine(base,crops,'weak')==t09.checked(dest,results[key]),'Fusion replay failed '+key)
    require(all(sha(v.HERE/k)==h for k,h in deps.items()) and sha(CONTROL/'summary.json')==DIGEST,
            'Evaluation sources changed')
    differences={k:delta(results[k]['scores'],results[r]['scores']) for k,r in PAIRS.items()}
    dump(dest/'summary.json',dict(**plan,variants=results,tiles=info,views=views,
                                  delta_pp=differences,replayed=True,finished=now()))
    event(dest,'completed',sha256=sha(dest/'summary.json'))
