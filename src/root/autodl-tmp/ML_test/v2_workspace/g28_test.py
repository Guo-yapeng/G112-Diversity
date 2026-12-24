"""Offline single-view inference from the selected G28-B EMA, no score fitting."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import time
from unittest.mock import patch

if __name__ == '__main__':
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', WANDB_MODE='disabled', NVIDIA_TF32_OVERRIDE='0')

from g28_mix import check, validate
from g28_combine import incoming, test_names, TEST_NAMES

HW = (864, 1536)
BATCH = 2
# Frozen G25 export/summary.json, plan.inputs. No model or prior test view is loaded.
G25_SUMMARY = '9eea359fdc2fc24c91360ad2216ffcbc0bb93e8cccc2f5d7865c0ebe72ca4dd8'
G25_INPUTS = 'ef757d43800604a44917b0409d54694ea17490fa4463f5d52e0b2bd0a02028f3'


@contextmanager
def offline():
    def blocked(*args, **kwargs):
        raise RuntimeError('Offline inference only')
    with patch.object(socket.socket, 'connect', blocked), patch.object(socket.socket, 'connect_ex', blocked), \
            patch.object(socket, 'create_connection', blocked):
        yield


def selected(folder, read, sha):
    manifest = folder/'summary.json'
    record = read(manifest)
    epoch = record['best_epoch']
    check(type(epoch) is int and epoch > 0, 'Invalid best epoch')
    path = folder/f'ema_{epoch:03d}.pt'
    digest = sha(path)
    check(digest == record['best_sha256'], 'Best EMA checkpoint digest mismatch')
    return path, dict(summary=sha(manifest), file=path.name, epoch=epoch, sha256=digest)


def buffered(names, sample):
    """Bounded prefetch, in exact roster order, with no decoded image cache."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = deque()
        for n in names:
            tasks.append((n, pool.submit(sample, n)))
            if len(tasks) == 4 * BATCH:
                name, task = tasks.popleft()
                yield name, task.result()
        while tasks:
            name, task = tasks.popleft()
            yield name, task.result()


def infer(root, folder, dest):
    import numpy as np
    import torch
    import v2_entry as v
    import v2_run as r
    import g28_model as model
    import g21_ir as ir
    import final_views70 as frames
    # This is the original source of earlier_v2_exports.NAMES without reading G06/G09 files.
    from final_export70 import NAMES
    from t12_views import save_records
    from v2_validate import decode

    r.environment(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32 and
          not torch.backends.cudnn.allow_tf32, 'Expected strict FP32')
    check(NAMES == test_names(frames.TEST), 'Unexpected test file order')
    checkpoint, source = selected(folder, r.read, v.sha)
    files = ('g28_test.py', 'g28_model.py', 'g28_mix.py', 'g28_combine.py', 'v2_validate.py',
             'final_views70.py', 'g21_ir.py', 'train_prep/modalities.py', 't12_views.py')
    code = {f:v.sha(v.HERE/f) for f in files}
    plan = dict(start=r.now(), training=False, test=True, submitted=False, code=code, checkpoint=source,
                images=len(NAMES), names_sha256=TEST_NAMES, inputs=G25_INPUTS, g25_manifest=G25_SUMMARY,
                view='native', width=HW[1], height=HW[0], batch=BATCH, tf32=False, precision='FP32',
                seed=42, v2=v.INPUT_HASH, channels=list(v.CHANNELS), gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), pretrained=model.COCO_SHA256, reader='g21_ir.unpack')
    r.dump(dest/'plan.json', plan)
    r.event(dest, 'starting', epoch=source['epoch'], images=len(NAMES))
    net, criterion, proof = model.build(root/'deimv2', root/'model.safetensors')
    del criterion
    check(tuple(proof['hw']) == HW and proof['sha256'] == plan['pretrained'], 'Unexpected detector')
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')['ema']
    net.load_state_dict(state, strict=True)
    del state
    net.float().eval().requires_grad_(False).cuda()
    torch.cuda.reset_peak_memory_stats()

    def sample(name):
        data, digests = ir.unpack(frames.TEST, name)
        pixels = frames.project(data, HW[1])
        check(pixels.shape == (*HW,7) and pixels.dtype == np.float32 and np.isfinite(pixels).all(),
              'Invalid v2 projected sample '+name)
        masks = pixels[:,:,5:]
        check(((masks==0)|(masks==1)).all(), 'Invalid sensor masks '+name)
        return pixels, digests

    start = time.monotonic()
    hashes, rows, batch, tensors = {}, [], [], []
    with torch.inference_mode():
        for name, (image, digests) in buffered(NAMES, sample):
            hashes[name] = digests
            batch.append(name)
            tensors.append(torch.from_numpy(image).permute(2,0,1))
            if len(batch) < BATCH and name != NAMES[-1]:
                continue
            x = torch.stack(tensors).contiguous().cuda()
            output = net(x)
            check(output['pred_logits'].dtype == output['pred_boxes'].dtype == torch.float32,
                  'Unexpected inference precision')
            for n, pred in zip(batch, decode(output), strict=True):
                validate(pred)
                rows.append(dict(name=n, pred=pred))
            del x, output
            batch.clear()
            tensors.clear()
            if len(rows) % 100 == 0:
                r.event(dest, 'progress', images=len(rows), seconds=round(time.monotonic()-start,2))
    elapsed = time.monotonic() - start
    check([row['name'] for row in rows] == list(hashes) == NAMES, 'Incomplete inference roster')
    check(r.identity(hashes) == G25_INPUTS, 'Test image digest differs from G25')
    check((checkpoint, source) == selected(folder,r.read,v.sha), 'EMA changed during inference')
    check(all(v.sha(v.HERE/f)==code[f] for f in files), 'Inference code changed')
    r.dump(dest/'inputs.json',hashes)
    snapshot = save_records(dest,'test',rows)
    path = dest/snapshot['file']
    check(path.name == 'test.json.gz' and v.sha(path) == snapshot['sha256'] and
          incoming(path,NAMES) == rows, 'Snapshot mismatch')
    summary = dict(plan=plan, finished=r.now(), snapshot=snapshot, inputs=r.identity(hashes),
                   images=len(rows), detections=sum(len(row['pred']) for row in rows), seconds=elapsed,
                   peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3), training=False, submitted=False)
    r.dump(dest/'summary.json',summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    import fcntl
    from v2_entry import HERE, sha
    from v2_run import event

    check(__debug__, 'Assertions must be enabled')
    os.umask(0o077)
    root = Path(os.environ['G28']).resolve(strict=True)
    folder = args.training.resolve(strict=True)
    dest = args.dest.resolve()
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        event(dest,'checking')
        with (HERE/'stage1/single_gpu.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with offline():
                infer(root,folder,dest)
        event(dest,'complete',sha256=sha(dest/'summary.json'))
    except BaseException as exc:
        event(dest,'failed',error=repr(exc))
        raise


if __name__ == '__main__':
    main()
