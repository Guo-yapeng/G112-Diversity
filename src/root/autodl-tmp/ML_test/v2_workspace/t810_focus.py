"""Post-hoc T10 analysis. Only the two weak classes with highest training small-box fraction use tiles.

Defined after seeing T09. Keep every other parameter fixed. Never overwrite the main runs.
"""
import argparse
import os
import time
import numpy as np

import t07
import t09
import t810_stats as audit
import t345_stats as st
import v2_entry as v
from pathlib import Path
from t12_fusion import fuse
from t12_eval import load_predictions
from v2_entry import HERE,require,sha
from v2_run import dump, event, read, now


def describe():
    ds=v.prepared(0,'train')
    cnt=np.zeros((12,2),dtype=int)
    for name in ds.names:
        boxes=np.loadtxt(ds.out/'labels'/Path(name).with_suffix('.txt'),ndmin=2,encoding='utf-8-sig')
        for c,x,y,w,h in boxes:
            cnt[int(c),0]+=1
            cnt[int(c),1]+=int(w*1024*h*576<32**2)
    require(cnt[:,0].sum()==9910,'Train fold mismatch')
    rank=sorted(t09.tile.WEAK,key=lambda c:-cnt[c,1]/cnt[c,0])
    require(sorted(rank[:2])==[4,7],'Unexpected training class sizes')
    return cnt.tolist(),rank[:2]


def selective(rows,projected,classes):
    out=[]
    for row in rows:
        n,b=row['name'],row['pred']
        if n not in projected:
            out.append(row)
            continue
        keep=[p for p in b if p[0] not in classes]
        parts=[[p for p in view if p[0] in classes] for view in [b,projected[n]]]
        more=fuse(parts,'joint',t09.tile.MATCH_IOU)
        y=sorted(keep+more,key=lambda box:-box[5])[:100]
        out.append(dict(name=n,pred=y))
    return out


def run(d,dest):
    schedule=t09.check_plan(d)
    cnt,classes=describe()
    require(st.completed(d/'T09','summary.json')['winner']=='T09-D','Not the expected arm')
    plan=dict(job=d.name,post_hoc_after='T09',created=now(),classes=classes,counts=cnt,
              code=sha(HERE/'t810_focus.py'),stats=sha(HERE/'t810_stats.py'),schedule=sha(d/'schedule.json'),
              hypotheses=['S03-D two-class vs four-class','T08-D two-class vs four-class',
                          'only when the original gate passes, combine the two using weak-T'],
              observed_before_plan=(d/'T10/summary.json').exists())
    dump(dest/'plan.json',plan)
    event(dest,'planned',classes=classes)
    stats=audit.await_report(d,d/'stats')
    final=st.completed(d/'T10','summary.json')
    require(stats['verified'] and stats['sources']['T10']==sha(d/'T10/summary.json') and
            stats['script_sha256']==plan['stats'] and t09.check_plan(d)==schedule,'Unexpected sources')
    require(sha(d/'stats/paired.npz')==stats['paired_sha256'],'Bootstrap controls')
    ctx=st.Pairing()
    require(ctx.info==stats['sampling'],'Resampling drift')
    with np.load(d/'stats/paired.npz',allow_pickle=False) as z:
        dist={k:z[k] for k in z.files}
    extra={}
    result=dict(**plan,source=sha(d/'stats/summary.json'),variants={},contrasts={},hits={})
    configs=[('X-S','SD','T09-D','T09'),('X-8','T10-B','T10-C','T10')]
    if final['gate']['run']:
        configs.append(('X-D','T10-D','T10-D',None))
    def data(k):
        meta=stats['items'][k]
        return load_predictions(HERE/meta['folder'],meta)
    for key,ref,standard,stage in configs:
        before=data(ref)
        if stage:
            tile=t09.replay_tiles(d/stage,read(d/stage/'tiles.json'))
            require(selective(before,tile,t09.tile.WEAK)==data(standard),'Four-class parity')
            start=time.monotonic()
            rows=selective(before,tile,classes)
            cost=stats['items'][standard]['forward_s']
        else:
            require(final['gate']['run'] and t07.merge(data('SD'),data('T10-B'),'weak-T')==before,'D control')
            start=time.monotonic()
            rows=t07.merge(extra['X-S'],extra['X-8'],'weak-T')
            cost=sum(x['forward_s'] for x in result['variants'].values())
        seconds=time.monotonic()-start
        item=t09.save_result(dest,key,rows,cost,seconds,'posthoc-'+key)
        require(t09.checked(dest,item)==rows,'Post-hoc archive failure')
        draws,sizes=ctx.assess(rows,item['scores'],key=='X-S')
        for lab,a in draws.items():
            dist[lab+key]=a
        item['sizes']=sizes
        result['variants'][key]=item
        extra[key]=rows
        for b in dict.fromkeys([standard,ref,'SD','T07']+(['X-S','X-8'] if not stage else [])):
            result['contrasts'][key+' vs '+b]=audit.contrast(ctx,dist,key,b)
        result['hits'][key+' vs '+ref]=audit.compact(before,rows,ctx,stats['items'][ref],item)
    require(sha(HERE/'t810_focus.py')==plan['code'] and t09.check_plan(d)==schedule,'Program changed')
    dump(dest/'summary.json',dict(**result,finished=now()))
    event(dest,'completed',sha256=sha(dest/'summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--id',required=True)
    os.umask(0o077)
    root=t09.folder(p.parse_args().id)
    dest=root/'posthoc'
    dest.mkdir(exist_ok=False)
    event(dest,'checking',pid=os.getpid())
    try:
        run(root,dest)
    except BaseException as exc:
        event(dest,'failed',error=repr(exc))
        raise
