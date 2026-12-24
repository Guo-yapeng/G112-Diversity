"""Offline G28-C evaluation or export on completed DEIMv2 prediction files.

Usage: python -B g28_combine.py <val|test> <new-folder> <rows.json.gz>
The input is exactly [{name: filename, pred: [[class, cx, cy, w, h, score], ...]}, ...].
The input hash pins the predictions. The producer retains checkpoint provenance.
Only val reads ground truth. Nothing is fitted, uploaded or submitted here.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import zipfile

if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='2')

import g28_mix as mix
from g28_mix import check

G25 = Path(os.environ.get('G25','/root/v2_g25_1218_a'))
G26 = Path(os.environ.get('G26','/root/v2_g26_1218_a'))
FOLD_SOURCES = (
    (G25/'paired', 'A', '6e3e3e2078f2e5b01701ae61b71492cc39563d7f6b3b87cef7e8a7ed8da1c03f'),
    (G26/'paired', 'control', '4ec0c7554ff9b60d7dcb76c16da1d515a2cef9112b021f335a74ef71ba1f4377'),
)
BASE = mix.RULE['anchor']
WINNER = '6bc43cc78242aeca543fe28b0758511982138ee293046aae1804cd83882bb619'
REFERENCE = G25/'export/exports'/BASE/'results.zip'
TEST_NAMES = '2ee74829dedb862e28418a0c9d02a400125e1b06e5070f7ed9ef62e79009cbc3'
TAGS = {'Single':'G28-DEIMv2-Single','Support':'G28-C-Support',
        'Box':'G28-C-Box','Joint':'G28-C-Joint'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def incoming(path, names):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        rows = json.load(f)
    check(isinstance(rows,list) and len(rows)==len(names), 'Wrong frame count')
    for row,name in zip(rows,names,strict=True):
        check(isinstance(row,dict) and set(row)=={'name','pred'} and row['name']==name,
              'Wrong prediction schema or order at '+name)
        mix.validate(row['pred'])
    return rows


def code():
    root = Path(__file__).resolve().parent
    return {name:sha(root/name) for name in
            ('g28_combine.py','g28_mix.py','t12_fusion.py','v2_entry.py','v2_run.py')}


def frozen_anchor():
    from t12_eval import load_predictions
    from v2_run import read
    for folder,key,digest in FOLD_SOURCES:
        summary = folder/'summary.json'
        if not summary.is_file():
            continue
        check(sha(summary)==digest, 'Changed G25-A evaluation manifest')
        data = read(summary)
        arm = data['arms'][key]
        if not (folder/arm['snapshot']['file']).is_file():
            continue
        pred = load_predictions(folder,arm)
        return pred,arm['scores'],dict(source=str(folder),key=key,manifest=digest,
                    snapshot=arm['snapshot'],labels=data['plan']['label_hashes'])
    raise FileNotFoundError('Need G25 paired A or its G26 paired control replay')


def with_net(hits):
    for by_iou in hits.values():
        for groups in by_iou.values():
            for item in [groups['all'],groups['small'],groups['weak4'],*groups['per_class']]:
                check(item['gt']==sum(item[k] for k in ('both','a_only','b_only','neither')),
                      'GT match counts disagree')
                item['net'] = item['b_only'] - item['a_only']
    return hits


def validation(dest, source, plan):
    import torch
    import numpy as np
    import dual_validate as dv
    import g02_bootstrap as boot
    import t06_hits as hits
    import t12_stats as paired
    from v2_entry import prepared
    from t12_eval import labels, load_predictions
    from t12_views import save_records
    from v2_run import dump, event

    torch.set_num_threads(1)
    ds = prepared(0,'val')
    train = prepared(0,'train')
    scenes = {n:ds.info[n]['scene_group'] for n in ds.names}
    check(len(ds.names)==667 and len(train.names)==1333 and
          set(scenes.values()).isdisjoint(train.info[n]['scene_group'] for n in train.names),
          'Wrong or overlapping Fold 0 roster')
    labs = labels(ds)
    ids,weights,totals,n,omit = boot.design(scenes,labs)
    check((len(ids),n)==(291,394),'Unexpected Fold 0 scene design')
    base,known,anchor = frozen_anchor()
    check(all(dv.digest(y.items())==anchor['labels'][lab] for lab,y in labs.items()),
          'Changed official or v2 labels')
    rows = incoming(source,ds.names)
    plan.update(fold=0,images=len(ds.names),scenes=len(ids),anchor=anchor,labels=['official','v2'],
                bootstrap=boot.REPS,valid=n,seed=boot.SEED,order=dv.digest(ds.names),
                score_code={s:sha(Path(__file__).resolve().parent/s) for s in
                            ('t06_hits.py','t12_stats.py','g02_bootstrap.py','v2_metrics.py','dual_validate.py')})
    dump(dest/'plan.json',plan)
    variants,changes = mix.apply(base,rows,ds.names)
    event(dest,'combined',**changes)
    report = {}
    stats = {}
    for tag,outputs in [('control',base),*variants.items()]:
        scores = dv.score_predictions(outputs,0)
        if tag=='control':
            check(scores==known,'The held-out G25-A score or prediction digest changed')
        check(scores['dual']['fold']==0 and scores['dual']['predictions_sha256']==dv.digest(outputs),
              'Fold or prediction hash drift')
        snap = save_records(dest,tag,outputs)
        arm = dict(scores=scores,snapshot=snap)
        check(outputs==load_predictions(dest,arm),'Snapshot roundtrip mismatch')
        dump(dest/(tag+'.json'), arm)
        stats[tag] = {}
        samples = boot.collect(outputs,scenes,ids,labs)
        for lab in labs:
            score = scores if lab=='official' else scores['dual']['v2']
            check(scores['dual'][lab+'_labels_sha256']==anchor['labels'][lab] and
                  score['gt']==len_gt(lab) and score['complete_fold'] and score['pred']==66700 and
                  not score['truncated_pred'] and not score['invalid_pred'], 'Invalid validation counts')
            stats[tag][lab] = paired.scores(samples[lab],score,weights,totals[lab],test=True)
        def contrast(other):
            return {lab:boot.contrast(stats[tag][lab]-stats[other][lab],n,omit) for lab in labs}
        delta = contrast('control')
        by_class = {}
        for lab in labs:
            diff = stats[tag][lab] - stats['control'][lab]
            by_class[lab] = [dict(id=c,delta_pp=float(diff[0,c]),
                                   lo_pp=float(np.quantile(diff[1:n+1,c],.025)),
                                   hi_pp=float(np.quantile(diff[1:n+1,c],.975))) for c in range(12)]
        arm.update(delta=delta,class_delta=by_class,hits=with_net(hits.compare(base,outputs,labs,scenes)))
        if tag=='Joint':
            arm.update(vs_matched=contrast('Matched'),
                       hits_vs_matched=with_net(hits.compare(variants['Matched'],outputs,labs,scenes)))
        report[tag] = arm
        dump(dest/(tag+'_stats.json'),arm)
        event(dest,'arm_done',arm=tag,official=scores['map']*100,v2=scores['dual']['v2']['map']*100,
              pp=delta['official']['all']['delta_pp'],net75=arm['hits']['official']['75']['all']['net'])
    return dict(arms=report,changes=changes)


def len_gt(lab):
    return {'official':4608,'v2':4588}[lab]


def serialize(pred):
    """Same decimal precision and border protection as the G25-A exporter."""
    mix.validate(pred)
    scale = 10**12
    lines = []
    adjusted = 0
    for c,x,y,w,h,s in pred:
        bw,bh = min(w,2*x,2*(1-x)),min(h,2*y,2*(1-y))
        check(bw>0 and bh>0 and max(w-bw,h-bh)<=2.01e-7, 'Out-of-frame detection')
        cx,cy,ww,hh = [round(t*scale) for t in (x,y,bw,bh)]
        ww = min(ww,2*cx,2*(scale-cx))
        hh = min(hh,2*cy,2*(scale-cy))
        check(ww>0 and hh>0,'Degenerate after decimal rounding')
        adjusted += int(w!=bw or h!=bh)
        lines.append(f'{int(c)} {cx/scale:.12f} {cy/scale:.12f} {ww/scale:.12f} {hh/scale:.12f} {s:.14f}\n')
    return ''.join(lines).encode('ascii'),adjusted


def test_names(root):
    names = sorted(f.name for f in (root/'visible').iterdir())
    check(len(names)==len({Path(n).stem.casefold() for n in names})==1000 and
          all(sorted(f.name for f in (root/k).iterdir())==names for k in ('infrared','depth')) and
          hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest()==TEST_NAMES, 'Unexpected test roster')
    return names


def test_anchor(archive,names):
    check(sha(archive)==WINNER, 'G25-A test anchor checksum mismatch')
    base = []
    with zipfile.ZipFile(archive) as z:
        check(z.testzip() is None and z.namelist()==[Path(n).stem+'.txt' for n in names], 'G25-A roster or CRC')
        for n,f in zip(names,z.namelist(),strict=True):
            body = z.read(f)
            pred = []
            for line in body.splitlines():
                c,*args = line.split()
                pred.append([int(c),*map(float,args)])
            check(serialize(pred)[0]==body,'G25-A serialization mismatch')
            base.append(dict(name=n,pred=pred))
    return base


def package(path,outputs,anchor,arm):
    """Also works with BytesIO for disk-free unit tests."""
    count = changed = fixed = 0
    with zipfile.ZipFile(path,'w' if hasattr(path,'write') else 'x',
                         compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for row in outputs:
            f = Path(row['name']).stem+'.txt'
            data,clips = serialize(row['pred'])
            fixed += clips
            original = anchor.read(f)
            if arm=='Support':
                geometry = lambda txt:sorted(r.rsplit(b' ',1)[0] for r in txt.splitlines())
                check(geometry(original)==geometry(data),'Rank-only export changed coordinates')
            elif arm=='Box':
                order = lambda txt:[(l.split()[0],l.split()[-1]) for l in txt.splitlines()]
                check(order(original)==order(data),'Box-only export changed score or type')
            changed += int(original!=data)
            count += 1
            z.writestr(f,data)
    with zipfile.ZipFile(path) as z:
        check(z.namelist()==anchor.namelist() and z.testzip() is None, 'Wrong output names or CRC')
    return dict(images=count,changed_txt=changed,border_rounding=fixed)


def export(dest,source,plan):
    from v2_entry import PROJECT
    from v2_run import dump,event
    names = test_names(PROJECT/'datasets/test')
    base = test_anchor(REFERENCE,names)
    rows = incoming(source,names)
    plan.update(images=len(names),order=TEST_NAMES,anchor=dict(file=str(REFERENCE),sha256=WINNER),tags=TAGS)
    dump(dest/'plan.json',plan)
    variants,changes = mix.apply(base,rows,names)
    event(dest,'combined',**changes)
    packages = {}
    with zipfile.ZipFile(REFERENCE) as original:
        for arm,tag in TAGS.items():
            folder = dest/'exports'/tag
            folder.mkdir(mode=0o700,parents=True,exist_ok=False)
            target = folder/'results.zip'
            meta = package(target,variants[arm],original,arm)
            check(meta['images']==1000,'Incomplete export')
            packages[tag] = dict(**meta,file=target.relative_to(dest).as_posix(),size=target.stat().st_size,
                                 sha256=sha(target),arm=arm)
            dump(dest/'receipts.json',packages)
            event(dest,'ready',package=tag,changed_txt=meta['changed_txt'],sha256=packages[tag]['sha256'])
    check(sha(REFERENCE)==WINNER,'Anchor changed during export')
    return dict(reference=dict(original=WINNER,equal_txt=1000),packages=packages,changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('val','test'))
    parser.add_argument('dest',type=Path)
    parser.add_argument('predictions',type=Path)
    args = parser.parse_args()
    from v2_run import dump,event,now
    from v2_entry import INPUT_HASH
    check(__debug__,'Assertions must be enabled')
    os.umask(0o077)
    dest = args.dest.resolve()
    source = args.predictions.resolve(strict=True)
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    try:
        event(dest,'checking',mode=args.mode)
        mix.self_test()
        plan = dict(start=now(),mode=args.mode,test=args.mode=='test',v2=INPUT_HASH,rule=mix.RULE,code=code(),
                    source=dict(file=str(source),sha256=sha(source)),training=False,submitted=False)
        outcome = (validation if args.mode=='val' else export)(dest,source,plan)
        check(sha(source)==plan['source']['sha256'] and plan['code']==code(), 'Input/code changed')
        dump(dest/'summary.json',dict(plan=plan,finished=now(),training=False,submitted=False,**outcome))
        event(dest,'complete',sha256=sha(dest/'summary.json'))
    except BaseException as exc:
        event(dest,'failed',error=repr(exc))
        raise


if __name__=='__main__':
    main()
