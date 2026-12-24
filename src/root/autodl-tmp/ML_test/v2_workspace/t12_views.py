"""T01/T02 offline, one pass per view. Original v2 validation fold only."""
import argparse
import fcntl
import gc
import gzip
import json
import os
from pathlib import Path
import re
import time

import torch
import dual_validate as dv
import s2_fast_core as core
import v2_entry as v
from v2_batches import make_loader
from v2_entry import require
from v2_metrics import self_test
from v2_run import dump, environment, event, identity, now, read, seed_all, write_atomic
from v2_validate import METRIC, decode

ROOT = v.HERE / 'dual_runs'
T00 = ROOT / 't00_v2_f0_1217_a'
SOURCE = core.ROOT / 'dfinel_v2_s2_fast_f0_1217_a' / 'S03'
WEIGHT = '061f22297455b8e3c2cdae9262f0f8d101dea96901d09495e762508d0d7a9d0b'
PLAN = [('native',1536,False), ('flip',1536,True), ('small',1024,False), ('large',2048,False)]
GEO = {'gated.detector.decoder.anchors', 'gated.detector.decoder.valid_mask'}


def job_folder(job):
    require(re.fullmatch(r't12_[a-z0-9_]{1,60}', job), 'Invalid T12 job ID')
    return ROOT / job


def save_records(dest, tag, recs):
    path = dest / (tag + '.json.gz')
    require(not path.exists(), 'Snapshot already exists')
    data = json.dumps(recs, separators=(',', ':'), allow_nan=False).encode()
    write_atomic(path, lambda f: f.write(gzip.compress(data, compresslevel=3, mtime=0)))
    with gzip.open(path, 'rt') as f:
        require(json.load(f) == recs, 'Snapshot roundtrip failed')
    return dict(file=path.name, sha256=v.sha(path))


def check_scores(s, ref):
    require(s['complete_fold'] and s['dual']['v2']['complete_fold'], 'Partial evaluation')
    require(s['gt'] == 4608 and s['dual']['v2']['gt'] == 4588, 'Wrong labels')
    for field in ('names_sha256', 'official_labels_sha256', 'v2_labels_sha256', 'protocol', 'fold'):
        require(s['dual'][field] == ref['dual'][field], 'Different fold or labels')
    for scores in [s, s['dual']['v2']]:
        require(scores['images'] == 667 and scores['pred'] <= 66700 and
                not (scores['invalid_pred'] or scores['truncated_pred']), 'Invalid predictions')


def load_reference():
    status = read(T00/'status.json')
    require(status['event'] == 'completed' and status['sha256'] == v.sha(T00/'summary.json'),
            'Incomplete or changed T00')
    t = read(T00/'summary.json')
    require(all(v.sha(v.HERE/k) == h for k,h in t['code'].items()), 'T00 implementation changed')
    a = t['arms']['S03']
    require(a['checkpoint'] == read(SOURCE/'best.json') and a['checkpoint']['sha256'] == WEIGHT
            and a['checkpoint']['epoch'] == 70, 'Wrong S03 EMA')
    return a


def build(ema, width):
    shape = (width * 9 // 16, width)
    seed_all(42)
    model = v.make_dfine('l', shape)
    state = model.state_dict()
    require(state.keys() == ema.keys() and GEO <= set(state), 'State keys changed')
    expected = set() if width == 1536 else GEO
    require({k for k in ema if state[k].shape != ema[k].shape} == expected, 'Unexpected shape change')
    require(not set(dict(model.named_parameters())).intersection(GEO), 'Learned geometry')
    model.load_state_dict({k:state[k] if k in expected else ema[k] for k in state}, strict=True)
    require(all(torch.equal(x, ema[k]) for k,x in model.state_dict().items() if k not in expected),
            'Learned or non-geometry tensor changed')
    detector = model.gated.detector
    count = sum((shape[0]//s)*(shape[1]//s) for s in (8,16,32))
    require(detector.decoder.anchors.shape == (1,count,4)
            and detector.decoder.valid_mask.shape == (1,count,1)
            and tuple(detector.encoder.eval_spatial_size) == shape, 'Wrong geometry')
    return model.cuda().eval(), dict(anchors=count, rebuilt=sorted(expected), exact=len(state)-len(expected))


def unflip(detections):
    for row in detections:
        for box in row:
            box[1] = 1.0 - box[1]
    return detections


@torch.inference_mode()
def infer(dest, key, model, loader, mirror, ref, geometry):
    event(dest, 'inference', view=key)
    ds = loader.dataset
    torch.cuda.reset_peak_memory_stats()
    records, timings = [], []
    started = time.monotonic()
    for x, _, meta in loader:
        x = x.cuda(non_blocking=True)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        out = model(x.flip(-1) if mirror else x)
        end.record()
        preds = decode(out)
        if mirror:
            preds = unflip(preds)
        timings.append(begin.elapsed_time(end))
        records.extend(dict(name=m['name'],pred=p) for m,p in zip(meta,preds))
        del out, x
    elapsed = time.monotonic()-started
    require([r['name'] for r in records] == ds.data.names, 'Incomplete view')
    peak = torch.cuda.max_memory_allocated()/2**30
    scores = dv.score_predictions(records, 0, metric=METRIC)
    check_scores(scores, ref)
    if key == 'native':
        require(scores == ref, 'T00 predictions or scores not reproduced exactly')
    saved = save_records(dest, key, records)
    result = dict(width=ds.width, height=ds.width*9//16, flip=mirror, batch=loader.batch_size,
                  geometry=geometry, scores=scores, snapshot=saved, batches=len(timings),
                  wall_s=round(elapsed,3), forward_s=round(sum(timings)/1000,4),
                  peak_allocated_gib=round(peak,3), finished=now())
    dump(dest/(key+'.json'),result)
    event(dest,'view_done',view=key,official=scores['map'],v2=scores['dual']['v2']['map'],
          forward_s=result['forward_s'],peak=result['peak_allocated_gib'])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--id',required=True)
    args = parser.parse_args()
    os.umask(0o077)
    dest = job_folder(args.id)
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest.mkdir(parents=True, exist_ok=False)
        event(dest,'checking',pid=os.getpid())
        try:
            environment(42)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            self_test()
            sample = [[[4,0.125,0.75,0.25,0.1,0.7]]]
            require(unflip(unflip(sample))[0][0][1] == 0.125, 'Flip roundtrip')
            t = load_reference()
            cfg = core.verify_run(SOURCE)
            require(identity(cfg) == t['config_sha256'] and cfg['mode']=='gated' and cfg['fold']==0,'S03 config')
            ck = core.read_checkpoint(SOURCE,'best',cfg)
            ema = ck['ema']
            plan = dict(job=args.id, time=now(), checkpoint=t['checkpoint'], config_sha256=identity(cfg),
                        source=v.SOURCE_HASH, data=v.INPUT_HASH, fold=0, precision='FP32',tf32=False,
                        torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),workers=8,plan=PLAN,
                        code={n:v.sha(v.HERE/n) for n in ('t12_views.py','dual_validate.py','v2_metrics.py',
                                'v2_validate.py','v2_entry.py','v2_batches.py')})
            dump(dest/'plan.json',plan)
            views = {}
            for width in (1536,1024,2048):
                ds = v.V2Dataset(0,'val',width=width)
                require(ds.data.names == read(SOURCE/'roster.json')['val'], 'Bad roster')
                model, geometry = build(ema, width)
                if width == 2048:
                    with torch.inference_mode():
                        probe = torch.stack([ds[i][0] for i in (0,1)]).cuda()
                        torch.cuda.reset_peak_memory_stats()
                        require(len(decode(model(probe))) == 2, 'Large probe failed')
                        peak = torch.cuda.max_memory_allocated()
                        require(4*peak < 0.88*torch.cuda.get_device_properties(0).total_memory,
                                'Insufficient headroom at batch 8')
                        event(dest,'large_probe_ok',batch=2,peak_gib=round(peak/2**30,3))
                        del probe
                loader = make_loader(ds,8,8,42)
                for key,w,mirror in PLAN:
                    if w == width:
                        views[key] = infer(dest,key,model,loader,mirror,t['scores'],geometry)
                del model,loader,ds
                gc.collect()
                torch.cuda.empty_cache()
            dump(dest/'views.json',dict(plan=plan,views=views,finished=now()))
            event(dest,'views_completed',sha256=v.sha(dest/'views.json'))
        except BaseException as e:
            event(dest,'failed',error=repr(e))
            raise


if __name__ == '__main__':
    main()
