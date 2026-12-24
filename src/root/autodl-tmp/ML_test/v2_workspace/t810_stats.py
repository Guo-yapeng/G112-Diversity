"""CPU-only replay, stage-level contrasts and GT-level gains/losses for T08-T10."""
import argparse
import os
import time
import numpy as np

import t06_hits as hits
import t09
import v2_entry as v
import t345_stats as st
from v2_entry import HERE, require, sha
from v2_run import dump, event, read, now, write_atomic


def await_report(root,d):
    while True:
        if (d/'status.json').is_file():
            s=read(d/'status.json')
            if s['event']=='completed':
                return st.completed(d,'summary.json')
            require(s['event']!='failed','Experiment failed')
        if (root/'follow/status.json').exists():
            require(read(root/'follow/status.json')['event']!='failed','Follow-up failed')
        time.sleep(6)


def contrast(ctx,distributions,a,b):
    out={}
    for tag in ctx.labels:
        x=distributions[tag+a]
        y=distributions[tag+b]
        out[tag]={key:st.contrast(x[:,subset],y[:,subset]) for key,subset in
                  [('all',list(range(12))),('no_tricycle',list(range(11))),('weak4',[4,7,8,9])]}
    return out


def compact(before,after,ctx,oldinfo,newinfo):
    overlap=hits.compare(before,after,ctx.labels,ctx.groups)
    result={}
    for lab,groups in overlap.items():
        result[lab]={}
        for i,th in enumerate(hits.IOU_KEYS,1):
            result[lab][th]={}
            for name,n in [('all',4),('small',2),('weak4',0)]:
                r=groups[th][name]
                if n:
                    for rec,k in [(oldinfo,'a_only'),(newinfo,'b_only')]:
                        require(r['both']+r[k]==sum(row[i] for row in rec['sizes'][lab][:n]),'Gain/loss mismatch')
                result[lab][th][name]=dict(gt=r['gt'],kept=r['both'],gained=r['b_only'],
                          lost=r['a_only'],missed=r['neither'],gain_groups=r['b_only_groups'],
                          loss_groups=r['a_only_groups'])
    return result


def run(root,dest):
    schedule=t09.check_plan(root)
    base=t09.references()
    await_report(root,root)
    ctx=st.Pairing()
    skip=set(ctx.groups)-set(t09.TileFrames(v.prepared(0,'val')).names)
    require(len(skip)==49,'Bad low-resolution roster')
    require(ctx.info==read(t09.PREV/'plan.json')['resampling'],'Resampling strata mismatch')
    hits.self_test()
    report=dict(job=root.name,started=now(),sampling=ctx.info,script_sha256=sha(HERE/'t810_stats.py'),
                schedule_sha256=sha(root/'schedule.json'),sources={},comparisons={},hits={},items={})
    dist,records={},{}
    items=report['items']

    def add(key,src,row,test=False,alias=None):
        rec=t09.checked(src,row)
        score=row['scores']
        if alias:
            require(rec==records[alias] and score==items[alias]['scores'],'Alias failed')
            size=items[alias]['sizes']
            samples={lab:dist[lab+alias] for lab in ctx.labels}
        else:
            samples,size=ctx.assess(rec,score,test)
        if 'sizes' in row:
            require(size==row['sizes'],'Replay area mismatch')
        for lab,m in samples.items():
            dist[lab+key]=m
        records[key]=rec
        items[key]=dict(scores=score,sizes=size,mode=row.get('mode',key),forward_s=row.get('forward_s'),
                         snapshot=row['snapshot'],folder=str(src.relative_to(HERE)),fuse_s=row.get('fuse_s'))
        event(dest,'replayed',variant=key,official=score['map'],v2=score['dual']['v2']['map'])

    def compare(a,b,track=False):
        key=a+' vs '+b
        if key not in report['comparisons']:
            report['comparisons'][key]=contrast(ctx,dist,a,b)
        if track and key not in report['hits']:
            report['hits'][key]=compact(records[b],records[a],ctx,items[b],items[a])

    def stage(key):
        report['sources'][key]=sha((root if key=='T08' else root/key)/'summary.json')
        dump(dest/(key+'.json'),{k:v for k,v in report.items() if k!='items'})
        event(dest,'stage',variant=key,compared=len(report['comparisons']))

    t09.check8(root)
    add('SA',t09.OLD/'controls',base['SA'])
    add('SD',t09.OLD/'controls',base['SD'])
    for k in ('T03','T04','T08'):
        path=(root if k=='T08' else t09.OLD)/k
        r=read(path/'recheck.json')
        if k=='T04':
            require(r['validation']==base['TA']['scores'],'Wrong T04')
        add(k,path,dict(scores=r['validation'],snapshot=r['snapshot']),k=='T08')
    prev=st.completed(t09.PREV/'T07','summary.json')
    require(prev['winner']=='DD-weak-T','Changed T07 selection')
    add('T07',t09.PREV/'T07',prev['variants'][prev['winner']])
    require(contrast(ctx,dist,'T07','SD')['official']['all']==
            read(t09.PREV/'T07/stats.json')['comparisons']['official']['DD-weak-T']['SD'],'Different paired controls')
    for b in ('T03','SA','T04'):
        compare('T08',b,b!='T04')
    stage('T08')
    tiles=await_report(root,root/'T09')
    for k,row in tiles['variants'].items():
        add(k,root/'T09',row,k=='T09-D','SA' if k=='T09-A' else None)
        if k!='T09-A':
            ref='SD' if k=='T09-D' else 'SA'
            require(all(a==b for a,b in zip(records[k],records[ref],strict=True) if a['name'] in skip),
                    'Low-resolution prediction changed')
            for other in ('SA','SD','T07'):
                compare(k,other,other==ref)
    compare('T09-D','T09-C')
    stage('T09')
    final=await_report(root,root/'T10')
    require(final['chosen']==tiles['winner'] and ('T10-D' in final['variants'])==final['gate']['run'],'T10 gate')
    for k,row in final['variants'].items():
        add(k,root/'T10',row,k=='T10-C',tiles['winner'] if k=='T10-A' else None)
    key='T10-B' if final['choice_base']=='four' else 'T08'
    require(all(a==b for a,b in zip(records['T10-C'],records[key],strict=True) if a['name'] in skip),
            'T08 fallback changed')
    for k in final['variants']:
        for other in ('SD','T07'):
            compare(k,other,k in ('T10-B','T10-D') and other=='SD')
    compare('T10-B','T08',True)
    compare('T10-C','T08',True)
    compare('T10-C','T10-B',True)
    compare('T10-C','T10-A',True)
    if final['gate']['run']:
        compare('T10-D','T10-B',True)
    stage('T10')
    require(t09.check_plan(root)==schedule and sha(HERE/'t810_stats.py')==report['script_sha256'],'Changed program')
    write_atomic(dest/'paired.npz',lambda f:np.savez_compressed(f,**dist))
    report.update(finished=now(),winner=max(items,key=lambda k:items[k]['scores']['map']),
                  paired_sha256=sha(dest/'paired.npz'),verified=True)
    dump(dest/'summary.json',report)
    event(dest,'completed',sha256=sha(dest/'summary.json'),winner=report['winner'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--id',required=True)
    p.add_argument('--tag',choices=['stats','stats2'],default='stats')
    args=p.parse_args()
    os.umask(0o077)
    root=t09.folder(args.id)
    dest=root/args.tag
    dest.mkdir(mode=0o700,exist_ok=False)
    event(dest,'checking',pid=os.getpid())
    try:
        run(root,dest)
    except BaseException as e:
        event(dest,'failed',error=repr(e))
        raise
