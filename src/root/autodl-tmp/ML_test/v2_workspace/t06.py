"""T06. Replay the sealed validation predictions, then match individual GT boxes."""
import argparse
import os
import re
from pathlib import Path
import numpy as np

import dual_validate as dv
import t05
import t06_hits as hits
import t345_stats as st
import v2_entry as v
from v2_entry import require, sha
from v2_run import dump, read, event, now, write_atomic
from t12_views import ROOT, SOURCE, load_reference, check_scores
from t12_eval import load_predictions

OLD = ROOT/'t34_s03_v2_f0_1217_a'
ORIGIN = '1d1d506a289c4dc32bdc433cd8dcb2fee4cb68330bf42bfdd413c37653c701b4'
PAIRS = {'AA':['SA','TA'], 'CC':['SC','TC'], 'DD':['SD','TD'], 'DC':['SD','TC']}
MODES = ['box-S','box-T','weak-S','weak-T','joint','joint-21','joint-12']
PRIMARY = 'DD-weak-S'
CONFIGS = {'A':'T05-A','B':'T05-B-W','C':'T05-C','D':'T05-D'}


def folder(name):
    require(re.fullmatch(r't06_t07_[a-z0-9_]{1,55}',name), 'Bad job')
    d = ROOT/name
    require(d.resolve() == d, 'Refuse symlink')
    return d


def verify():
    require(sha(OLD/'comparisons.json')==ORIGIN,'Different reference archive')
    cp=read(OLD/'comparisons.json')
    ctr=read(OLD/'controls/summary.json')
    new=st.completed(OLD/'T05','summary.json')
    choice=st.completed(OLD,'selection.json')
    ref=load_reference()
    prior=read(st.PARENT/'views.json')
    hist=prior['plan']
    require(sha(OLD/'controls/summary.json')==cp['controls_sha256'] and
            sha(OLD/'T05/summary.json')==cp['t05_sha256'] and
            sha(OLD/'selection.json')==cp['selection_sha256'] and
            sha(st.PARENT/'views.json')==read(st.PARENT/'status.json')['sha256'],'Integrity failure')
    require(new['selection']==choice and choice['winner']==new['winner']=='T04' and
            new['native_reproduced'] and new['replayed'] and cp['replayed'],'Bad T05 run')
    require(hist['checkpoint']==ref['checkpoint']==new['s03'] and
            new['checkpoint']==choice['checkpoint']==read(OLD/'T04/best.json') and
            new['checkpoint']['epoch']==8, 'Checkpoints differ')
    for src,entry in [(SOURCE,new['s03']),(OLD/'T04',new['checkpoint'])]:
        require(str(src)==entry['run'] and sha(src/'best.pt')==entry['sha256'],'EMA bytes changed')
    require(all(hist[k]==new[k] for k in ('data','source','fold','precision','tf32','torch','gpu','plan','workers'))
            and new['fold']==0 and new['data']==v.INPUT_HASH and new['source']==v.SOURCE_HASH and
            new['precision']=='FP32' and not new['tf32'], 'Incompatible views')
    code={n:sha(v.HERE/n) for n in ('t06.py','t06_hits.py','v2_run.py')}
    for deps in (hist['code'],new['code'],cp['code'],ctr['code']):
        require(all(sha(v.HERE/n)==h for n,h in deps.items()),'Different implementation')
        code.update(deps)
    return cp,ctr,new,prior,code


def parents():
    return {'S':OLD/'controls','T':OLD/'T05'}


def run(d):
    cp,ctr,new,prior,code=verify()
    hits.self_test()
    t05.self_test()
    ctx=st.Pairing()
    require(ctx.info==cp['resampling']==ctr['resampling'], 'Inconsistent bootstrap')
    plan=dict(job=d.name,started=now(),source_comparison=ORIGIN,old=OLD.name,
              s03_views_sha256=sha(st.PARENT/'views.json'),controls_sha256=cp['controls_sha256'],
              t05_sha256=cp['t05_sha256'],s03=new['s03'],t04=new['checkpoint'],code=code,
              pairs=PAIRS,modes=MODES,reference='SD',primary=PRIMARY,threshold=.6,weak=sorted(t05.WEAK),
              configs=CONFIGS,resampling=ctx.info,views=new['plan'],topk=100,fold=0,
              v2=v.INPUT_HASH,raw=v.SOURCE_HASH,precision='FP32',tf32=False,batch=8,
              selection='Maximum original-label mAP of fixed candidates. Secondary v2 score for the same predictions.')
    dump(d/'plan.json',plan)
    event(d,'verified',valid=ctx.info['valid'])
    controls,records,dist={},{},{}
    for prefix,src,report,base in [('S',st.PARENT,ctr,prior),('T',OLD/'T05',new,new)]:
        views={}
        for key,width,flip in new['plan']:
            item=base['views'][key]
            require((item['width'],item['height'],item['flip'],item['batch'])==
                    (width,width*9//16,flip,8),'View drift')
            views[key]=load_predictions(src,item)
        for tag,key in CONFIGS.items():
            uid=prefix+tag
            info=report['variants'][key]
            rows=load_predictions(parents()[prefix],info)
            require(rows==t05.merge_views(views,info['keys'],info['mode']),'Prediction replay mismatch')
            score=info['scores']
            require(dv.score_predictions(rows,0,metric=score['metric'])==score,'Dual replay mismatch')
            check_scores(score,ctx.ref)
            if uid=='SA':
                require(score==ctx.ref,'Changed S03 baseline')
            if uid=='TA':
                require(score==read(OLD/'T04/recheck.json')['validation'],'Changed T04 baseline')
            draws,sz=ctx.assess(rows,score,uid=='SD')
            require(sz==info['sizes'],'Different size totals')
            for lab,a in draws.items():
                dist[lab+uid]=a
            controls[uid]=dict(snapshot=info['snapshot'],scores=score,sizes=sz,keys=info['keys'],
                               forward_s=round(sum(base['views'][k]['forward_s'] for k in info['keys']),4))
            records[uid]=rows
            event(d,'reproduced',key=uid,official=score['map'],v2=score['dual']['v2']['map'])
    for lab in ctx.labels:
        require(st.contrast(dist[lab+'TC'],dist[lab+'SC'])==cp['contrasts'][lab]['T05-C vs S03/T05-C'],
                'Different bootstrap controls')
    write_atomic(d/'controls.npz',lambda f:np.savez_compressed(f,**dist))
    dump(d/'controls.json',controls)
    files=['controls.json','controls.npz','plan.json']
    for key,(a,b) in PAIRS.items():
        result=hits.compare(records[a],records[b],ctx.labels,ctx.groups)
        for lab in ctx.labels:
            for i,th in enumerate(hits.IOU_KEYS,1):
                z=result[lab][th]
                for s,n in [('all',4),('small',2)]:
                    r=z[s]
                    require(r['gt']==sum(r[k] for k in ('both','a_only','b_only','neither')),'Overlap')
                    for src,field in [(a,'a_only'),(b,'b_only')]:
                        sizes=controls[src]['sizes'][lab][:n]
                        require(r['gt']==sum(x[0] for x in sizes) and
                                r['both']+r[field]==sum(x[i] for x in sizes),'Count mismatch')
                for field in ('gt','both','a_only','b_only','neither'):
                    require(z['all'][field]==sum(r[field] for r in z['per_class']),'Class count')
        dump(d/(key+'.json'),result)
        files.append(key+'.json')
        event(d,'overlap',pair=key,**result['official']['75']['all'])
    require(all(sha(v.HERE/f)==h for f,h in code.items()),'Source changed')
    dump(d/'summary.json',dict(job=d.name,finished=now(),files={n:sha(d/n) for n in files}))
    event(d,'completed',sha256=sha(d/'summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--id',required=True)
    os.umask(0o077)
    dest=folder(p.parse_args().id)
    dest.mkdir(exist_ok=False)
    event(dest,'checking',pid=os.getpid())
    try:
        run(dest)
    except BaseException as e:
        event(dest,'failed',error=repr(e))
        raise
