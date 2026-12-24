"""Continue F01 from the audited epoch 36 snapshot on the original 72-epoch clock."""
import argparse
import fcntl
import os
import shutil
from pathlib import Path

import full_boot as boot
import full_train as ft
import v2_entry as v
from full_io import FullSession
from full_sampler import orders, roster
from v2_entry import require, sha
from v2_run import dump, environment, event, identity, now, rate, read, space

ROOT = v.HERE / 'full_runs/full_v2_f01e20_f02_1217_a'
F01 = ROOT / 'F01'
RUN = ROOT / 'continue72'
PREVIOUS = ROOT / 'branch36'
PARENT = '13e5363ca3486f41b9b96a96f5012ba63737d4a24474c7f902be85fbacf83032'
RECEIPT = 'd4d45676f79c833567aba985112f3cc7daca493f99a2bf7ba4c0d502978a4bb7'
SAVE = (60, 65, 70, 72)


def verify_parent():
    require(sha(PREVIOUS/'complete.json') == RECEIPT, 'Wrong 36 receipt')
    prior = read(PREVIOUS/'complete.json')
    require(sha(PREVIOUS/'result.json') == prior['sha256'] and
            sha(ROOT/'complete.json') == prior['plan']['before'], 'Historic records changed')
    result = read(PREVIOUS/'result.json')
    h = read(F01/'epoch_036.json')
    require(h == result['full'] and h == dict(result['parent'], file='epoch_036.pt')
            and read(F01/'through_036.json')['checkpoint'] == result['parent']
            and h['epoch'] == 36 and h['step'] == 4500 and h['kind'] == 'resume'
            and h['sha256'] == sha(F01/'epoch_036.pt') == PARENT, 'Invalid F01 snapshot')
    require(result['ema']['sha256'] == sha(F01/'epoch_036_ema.pt'), 'Changed 36 EMA')
    return prior['plan']


def run(resume):
    os.umask(0o077)
    require(all(p.resolve() == p for p in (ROOT, F01, RUN, PREVIOUS)), 'Bad work directory')
    boot.protect(ROOT)
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume:
            RUN.mkdir(mode=0o700, exist_ok=False)
        require(RUN.is_dir() and not (RUN/'complete.json').exists(), 'No pending continuation')
        mem = None
        try:
            event(RUN, 'checking', pid=os.getpid(), resume=resume, target=72)
            environment(42)
            require(space() > 3.05, 'Disk headroom')
            prior = verify_parent()
            inputs = read(ROOT/'inputs.json')
            ft.check_sources(ROOT, inputs)
            cf = ft.config(ROOT, 'F01')
            require(cf == read(F01/'config.json') == read(ROOT/'plan.json')['f01']
                    and identity(cf) == prior['full_signature'] and cf['epochs'] == 72
                    and cf['weight_sha256'] == inputs['official'] == ft.core.DIGEST
                    and cf['train_labels'] == 'v2' and cf['split'] == 'full', 'F01 drift')
            last = read(F01/'last.json')
            start = last['epoch']
            require(36 <= start <= 72 and (start == 36 or resume)
                    and sha(F01/'last.pt') == last['sha256']
                    and (start != 36 or last['sha256'] == PARENT), 'Invalid starting point')
            obj = ft.checkpoint(F01, 'last', cf)
            step = start * 125
            require(obj['kind'] == 'resume' and obj['step'] == step and obj['next_epoch'] == start+1
                    and obj['schedule'] == ft.schedule(cf, step) and len(obj['optimizer']['state']) == 776
                    and obj['record'] == read(F01/f'metrics_{start:03d}.json'), 'Incomplete training state')
            del obj
            ds = v.prepared(0, 'full')
            plan = orders(ds)
            seq = {arm: {str(ep): s for ep, (_, s) in values.items()} for arm, values in plan.items()}
            require(read(ROOT/'sampling.json') == seq and identity(seq) == inputs['order'] == boot.SEQUENCE
                    and prior['v2'] == inputs['v2'] == v.INPUT_HASH and prior['raw'] == inputs['raw'] == v.SOURCE_HASH
                    and read(ROOT/'roster.json') == dict(split='full', names=ds.names, groups=roster(ds),
                        label_root='processed_data/v2/labels'), 'Input identity')
            code = Path(__file__).resolve()
            if not (RUN/code.name).exists():
                shutil.copyfile(code, RUN/code.name)
            require(sha(code) == sha(RUN/code.name), 'Controller changed')
            spec = dict(job=ROOT.name, arm='F01', parent=PARENT, signature=identity(cf), start_epoch=37,
                        stop_epoch=72, total_steps=9000, ema_epochs=SAVE, launch_f02=False, held_out=False,
                        code=sha(code), trainer=sha(v.HERE/'full_train.py'), receipt=RECEIPT,
                        cleanup=sha(ROOT/'cleanup_36_72.json'), memory=prior['memory'],
                        official=inputs['official'], v2=inputs['v2'], sampling=identity(seq))
            ft.fixed(RUN/'plan.json', dict(spec, ema_epochs=list(SAVE)))
            event(RUN, 'packing', images=len(ds), resume_epoch=start, step=step,
                  next_lr=ft.schedule(cf, step)['next_lr'], disk_gib=space())
            mem = FullSession(ds)
            require(mem.digest == prior['memory'] == cf['ram_sha256'] and mem.info['images'] == 2000
                    and mem.info['boxes'] == 14498 and mem.info['raw_bitwise_equal'], 'Fresh RAM changed')
            dump(RUN/'memory.json', mem.info)
            event(RUN, 'training', start=start+1, target=72, sha256=last['sha256'], memory=mem.digest)
            ft.fit(ROOT, ds, mem, plan, cf, 72, continuation=True)
            ft.release()
            require(verify_parent() == prior, 'Parent changed')
            ft.check_sources(ROOT, inputs)
            for ep in range(37, 73):
                record = read(F01/f'metrics_{ep:03d}.json')
                require(record['sampling'] == plan['F01'][ep][1] and record['step'] == ep*125 and
                        record['lr'] == rate(cf, ep*125) and record['samples'] == 2000, 'History mismatch')
            final = ft.checkpoint(F01, 'last', cf)
            require(final['step'] == 9000 and final['schedule'] == ft.schedule(cf, 9000) and
                    read(F01/'through_072.json')['checkpoint'] == read(F01/'last.json'), 'End state')
            saved = []
            for ep in SAVE:
                tag = f'epoch_{ep:03d}_ema'
                ema = ft.checkpoint(F01, tag, cf)
                require(ema['epoch'] == ep and (ep != 72 or ft.same(ema['ema'], final['ema'])), 'EMA mismatch')
                saved.append(read(F01/(tag+'.json')))
            dump(RUN/'complete.json', dict(finished=now(), plan=spec, last=read(F01/'last.json'),
                                           checkpoints=saved, free_gib=space()))
            event(RUN, 'completed', epoch=72, step=9000, receipt=sha(RUN/'complete.json'))
            event(ROOT, 'F01_completed', epoch=72, step=9000, receipt=sha(RUN/'complete.json'))
        except BaseException as exc:
            event(RUN, 'failed', error=repr(exc))
            raise
        finally:
            if mem is not None:
                mem.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args().resume)
