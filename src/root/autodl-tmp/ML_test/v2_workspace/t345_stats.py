"""CPU-only, same-inference S03 controls and scene-paired contrasts for T03-T05."""
import argparse
import os
from pathlib import Path
import re

import numpy as np
import v2_entry as v
from v2_entry import require
from v2_run import read, dump, now, identity, write_atomic
from t12_eval import labels, load_predictions
from t12_views import ROOT, SOURCE, load_reference, check_scores, save_records
from t12_stats import prep, scores, contrast
from s2_train import size_counts
import dual_validate as dv
from t05 import VARIANTS, merge_views

PARENT = ROOT/'t12_s03_v2_f0_1217_a'
SINGLE = 'T05-A'
SEED = 20261217
REPS = 2000


def hashes():
    return {n:v.sha(v.HERE/n) for n in ('t345_stats.py','t05.py','t12_stats.py','t12_fusion.py',
        't12_eval.py','t12_views.py','s2_train.py','dual_validate.py','v2_metrics.py')}


class Pairing:
    def __init__(self):
        base=v.prepared(0,'val')
        self.labels=labels(base)
        self.groups={n:base.info[n]['scene_group'] for n in base.names}
        self.ids={s:i for i,s in enumerate(sorted(set(self.groups.values())))}
        require(len(self.ids)==291, 'Wrong scene coverage')
        rng=np.random.default_rng(SEED)
        samples=np.stack([np.bincount(row,minlength=291) for row in rng.integers(0,291,(REPS,291))])
        self.counts={}
        valid=np.ones(REPS,bool)
        for name,lab in self.labels.items():
            mat=np.zeros((12,291),dtype=np.int64)
            for n,boxes in lab.items():
                for r in boxes:
                    mat[int(r[0]),self.ids[self.groups[n]]]+=1
            self.counts[name]=mat
            valid &= (samples@mat.T>0).all(axis=1)
        self.weights=np.vstack([np.ones(291,dtype=int),samples[valid]])
        require(len(self.weights)==1966,'Different resampling support')
        self.totals={n:(self.weights@m.T).T.copy() for n,m in self.counts.items()}
        self.info=dict(seed=SEED,trials=REPS,valid=int(valid.sum()),groups=291,
                       sha256=dv.digest(self.weights.tolist()))
        self.ref=load_reference()['scores']

    def assess(self, rows, score, test=False):
        check_scores(score,self.ref)
        result, sizes={},{}
        for label,lab in self.labels.items():
            ref=score if label=='official' else score['dual']['v2']
            records=[dict(r,gt=lab[r['name']]) for r in rows]
            counts, groups=prep(records,self.ids,self.groups)
            require(np.array_equal(counts,self.counts[label]),'GT distribution mismatch')
            sizes[label]=size_counts(records)
            result[label]=scores(groups,ref,self.weights,self.totals[label],test)
        return result,sizes


def completed(path,filename):
    status=read(path/'status.json')
    require(status['event']=='completed' and status['sha256']==v.sha(path/filename),'Incomplete report')
    return read(path/filename)


def controls(root):
    ctx=Pairing()
    dest=root/'controls'
    dest.mkdir(exist_ok=False)
    prior=read(PARENT/'views.json')
    require(v.sha(PARENT/'views.json')==read(PARENT/'status.json')['sha256']
            and prior['plan']['checkpoint']==read(SOURCE/'best.json') and
            prior['views']['native']['scores']==ctx.ref,'Different S03 source')
    fusion=completed(PARENT/'fusion','summary.json')
    weak=read(PARENT/'weak'/'summary.json')
    require(weak['parent']==v.sha(PARENT/'fusion/summary.json') and weak['replayed'],'Bad weak-class run')
    expected={**fusion['variants'],**weak['variants']}
    mapped={'T05-A':'T01-A','T05-B':'T01-B','T05-B-W':'T01-W',
            'T05-C-box':'T02-D-box','T05-C':'T02-D-W'}
    views={k:load_predictions(PARENT,it) for k,it in prior['views'].items()}
    distributions={}
    report=dict(started=now(),parent=PARENT.name,code=hashes(),resampling=ctx.info,variants={})
    for key,(mode,keys) in VARIANTS.items():
        rows=merge_views(views,keys,mode)
        met=expected[mapped[key]]['scores']['metric'] if key in mapped else 'COCO101-top100/'+mode+'-iou0.60'
        score=dv.score_predictions(rows,0,metric=met)
        if key in mapped:
            require(score==expected[mapped[key]]['scores'],'Different S03 predictions from T01/T02')
        dist,sizes=ctx.assess(rows,score,key==SINGLE)
        for lab,raw in dist.items():
            distributions[lab+key]=raw
        snap=save_records(dest,key,rows)
        report['variants'][key]=dict(scores=score,sizes=sizes,snapshot=snap,mode=mode,keys=keys,source=mapped.get(key))
        print(now(),'S03',key,score['map'],score['dual']['v2']['map'],flush=True)
    write_atomic(dest/'paired.npz',lambda f:np.savez_compressed(f,**distributions))
    report.update(finished=now(),dist_sha256=v.sha(dest/'paired.npz'))
    dump(dest/'summary.json',report)
    print('S03 controls OK',v.sha(dest/'summary.json'),flush=True)


def compare(root):
    ctx=Pairing()
    ctrl=read(root/'controls/summary.json')
    require(ctrl['code']==hashes() and ctrl['resampling']==ctx.info and
            ctrl['dist_sha256']==v.sha(root/'controls/paired.npz'),'Control data changed')
    pair=completed(root,'selection.json')
    vdir=root/'T05'
    t5=completed(vdir,'summary.json')
    require(t5['selection']==pair and t5['replayed'] and t5['native_reproduced'],'T05 selection')
    require(all(v.sha(v.HERE/n)==h for n,h in t5['code'].items()),'Changed evaluation code')
    report=dict(started=now(),job=root.name,code=hashes(),resampling=ctx.info,winner=pair['winner'],
                selection_sha256=v.sha(root/'selection.json'),controls_sha256=v.sha(root/'controls/summary.json'),
                t05_sha256=v.sha(vdir/'summary.json'),training={},contrasts={})
    dist={lab:{} for lab in ctx.labels}
    with np.load(root/'controls/paired.npz',allow_pickle=False) as z:
        for lab in dist:
            for k in VARIANTS:
                dist[lab]['S03/'+k]=z[lab+k]
    for arm in ('T03','T04'):
        run=root/arm
        result=read(run/'recheck.json')
        s=result['validation']
        rows=load_predictions(run,dict(snapshot=result['snapshot'],scores=s))
        require(dv.score_predictions(rows,0)==s,'Fine-tune validation mismatch')
        draws,sizes=ctx.assess(rows,s,True)
        report['training'][arm]=dict(sizes=sizes,ema_sha256=result['checkpoint']['sha256'])
        for lab in dist:
            dist[lab][arm]=draws[lab]
        print(now(),'paired',arm,flush=True)
    views={n:load_predictions(vdir,info) for n,info in t5['views'].items()}
    for key,(mode,keys) in VARIANTS.items():
        entry=t5['variants'][key]
        rows=load_predictions(vdir,entry)
        require(merge_views(views,keys,mode)==rows,'Combination changed')
        s=entry['scores']
        if key==SINGLE:
            require(s==read(root/pair['winner']/'recheck.json')['validation'],'Wrong baseline')
            for lab in dist:
                dist[lab][key]=dist[lab][pair['winner']]
        else:
            draws,sizes=ctx.assess(rows,s,key=='T05-D')
            require(sizes==entry['sizes'],'Recall by area changed')
            for lab in dist:
                dist[lab][key]=draws[lab]
        print(now(),'paired',key,flush=True)
    for lab,values in dist.items():
        comparisons=[('T03','S03/T05-A'),('T04','S03/T05-A'),('T04','T03')]
        for key in VARIANTS:
            comparisons.extend([(key,'S03/'+key),(key,'S03/T05-C')])
            if key!=SINGLE:
                comparisons.extend([(key,SINGLE),(key,'S03/T05-A'),('S03/'+key,'S03/T05-A')])
        report['contrasts'][lab]={a+' vs '+b:contrast(values[a],values[b]) for a,b in comparisons}
    report.update(finished=now(),replayed=True)
    dest=root/'comparisons.json'
    if dest.exists():
        require(read(dest)['contrasts']==report['contrasts'],'Different resampling result')
    else:
        dump(dest,report)
    print('Completed',v.sha(dest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--id',required=True)
    parser.add_argument('--controls',action='store_true')
    args=parser.parse_args()
    require(re.fullmatch(r't34_[a-z0-9_]{1,60}',args.id),'Bad ID')
    os.umask(0o077)
    folder=ROOT/args.id
    require(folder.resolve()==folder and (folder/'plan.json').is_file(),'Missing pair')
    (controls if args.controls else compare)(folder)
