"""G01. Replay T08 from the Fold 0 S03 EMA, replacing half the training views."""
from functools import partial
from unittest.mock import patch

import torch

import g01_data as data
import t34_train as base
from t08_train import CAP, CappedOrder, audit
from t12_views import ROOT, SOURCE, check_scores
from v2_entry import HERE, collate, prepared, require, sha
from v2_run import dump, event, identity, now, read
from pt_train import fp32

CONTROL = ROOT/'t08_t10_s03_v2_f0_1217_b'
PLAN_SHA = '787826b8262e8932154a46f56557d235746d2afe0bfe8e80266265e89401b2a0'
EVAL_EPOCHS = (2, 4, 6, 8)


def pairing(raw, ds, old):
    order = CappedOrder(raw, 42, True)
    pairs, mapping, coverage = {}, {}, set()
    for ep in range(1, 9):
        info = order.reset(ep)
        control = old['paired'][str(ep)]
        baseline = audit(ds, order.keys)
        require(info == control['order'] and order.control == control['original']
                and order.changed == control['changed'] and baseline == control['stats']['T08']
                and baseline['target_views'] == CAP, f'T08 sampling mismatch at epoch {ep}')
        tiles, stats = data.plan_epoch(ds, order.keys)
        require(len(tiles) == stats['tiles'] == 672 and set(tiles) <= set(order.keys)
                and all(c in range(4) for c in tiles.values()) and stats['boxes'] > 0,
                f'Invalid tile plan at epoch {ep}')
        # Record corners in sampler order. -1 denotes the unmodified T08 transform.
        corners = [int(tiles.get(k, -1)) for k in order.keys]
        pairs[str(ep)] = dict(order=info, original=order.control, changed=order.changed,
                              stats=dict(T08=baseline, G01=stats), corners=corners)
        mapping.update(tiles)
        coverage.update(k[0] for k in order.keys)
    require(len(mapping) == 8*672 and len(coverage) == old['coverage'] == 1332,
            'Unexpected view count or Fold 0 coverage')
    return pairs, mapping, len(coverage)


def smoke(raw, ds, cfg, orig, mapping, initial):
    """Exercise a real mixed batch with an empty target. Discard this model before fitting."""
    order = CappedOrder(raw, 42, True)
    order.reset(1)
    keys = order.keys
    empty = [i for i,k in enumerate(keys) if k in mapping
             and len(data._clip(ds.items[k[0]]['labels'], mapping[k])) == 0]
    require(empty and len({i//8 for i in empty}) == len(empty), 'Invalid background sampling')
    offset = empty[0]//8*8
    views = data.TrainingViews(ds, 42, cfg['input_hw'], False, mapping=mapping)
    control = base.TrainingViews(ds, 42, cfg['input_hw'], False)
    key = next(k for k in keys if k not in mapping)
    x, y = views[key]
    ref_x, ref_y = control[key]
    require(torch.equal(x, ref_x) and all(torch.equal(y[k], ref_y[k]) for k in ('labels','boxes')),
            'Untiled transform differs from T08')
    batch = keys[offset:offset+8]
    images, targets, meta = collate([views[k] for k in batch])
    counts = [len(t['labels']) for t in targets]
    require(counts.count(0) == 1 and counts[empty[0]-offset] == 0
            and all(t['boxes'].shape == (n,4) for t,n in zip(targets, counts))
            and [m['name'] for m in meta] == [ds.names[k[0]] for k in batch]
            and images.shape == (8,7,864,1536) and bool(torch.isfinite(images).all()),
            'Broken mixed microbatch')
    net = base.make_model(orig).train()
    require(base.parameter_digest(net) == initial, 'Smoke model differs from S03')
    criterion = base.core.criterion(cfg['input_hw'])
    targets = [{k:v.cuda() for k,v in t.items()} for t in targets]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = net(images.cuda(), targets)
    loss = sum(criterion(fp32(output), targets).values())
    require(bool(torch.isfinite(loss)), 'Nonfinite mixed-batch loss')
    (loss/cfg['accumulate']).backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'], error_if_nonfinite=True)
    require(float(norm) > 0, 'No mixed-batch gradient')
    return dict(microbatch=offset//8+1, boxes=counts, loss=float(loss.detach()),
                grad_norm=float(norm), optimizer_steps=0, control_equal=True)


def train(run, cfg, orig, store, ref, plan, resuming, mapping):
    save = base.save

    def save_with_ema(run, tag, cfg, ep, step, best, ema, net=None, opt=None):
        # Commit the EMA before 'last' advances the restart point past its epoch.
        if tag == 'last' and ep in EVAL_EPOCHS:
            save(run, f'epoch_{ep:03d}_ema', cfg, ep, step, best, ema)
        save(run, tag, cfg, ep, step, best, ema, net, opt)

    factory = partial(data.TrainingViews, mapping=mapping)
    with patch.object(base, 'NewOrder', CappedOrder), patch.object(base, 'TrainingViews', factory), \
            patch.object(base, 'save', save_with_ema):
        base.fit(run, cfg, orig, store, ref, plan, resuming)


def checked_epochs(run, cfg, ref, pairs, upto):
    epochs, snapshots = [], []
    for ep in range(1, upto+1):
        item = read(run/f'epoch_{ep:03d}.json')
        prior = read(CONTROL/f'T08/epoch_{ep:03d}.json')
        proof = pairs[str(ep)]
        require(all(item[k] == prior[k] for k in ('epoch','step','epoch_step','samples','lr',
                                                  'lr_by_group','backbone_frozen','sampling'))
                and item['sampling'] == proof['order'] and item['boxes'] == proof['stats']['G01']['boxes']
                and ('validation' in item) == (ep in EVAL_EPOCHS), f'G01 epoch {ep} audit failed')
        if ep in EVAL_EPOCHS:
            check_scores(item['validation'], ref['scores'])
            tag = f'epoch_{ep:03d}_ema'
            head = read(run/(tag+'.json'))
            require(head['tag'] == tag and head['run'] == str(run) and head['signature'] == identity(cfg)
                    and head['epoch'] == ep and head['step'] == 84*ep
                    and head['sha256'] == sha(run/(tag+'.pt')), f'Bad G01 EMA at epoch {ep}')
            snapshots.append(head)
        epochs.append(item)
    return epochs, snapshots


def run_arm(root, store, ref, orig, codes, resuming):
    require(sha(CONTROL/'plan.json') == PLAN_SHA, 'Changed T08 control')
    old = read(CONTROL/'plan.json')
    cfg = base.config('G01', orig, codes, ref)
    cfg.update(phase='g01_half_tiles', sampling_cap=dict(max_per_group=CAP,stream=108,prefer_unsampled=True))
    previous = old['config']
    require(cfg['fold'] == 0 and cfg['train_labels'] == 'v2' and set(cfg) == set(previous)
            and {k for k in cfg if cfg[k] != previous[k]} == {'exp','phase','code'},
            'Non-view change relative to T08')
    cfg.update(tile_policy=data.POLICY)
    event(root, 'preflight')
    init = base.preflight(root, orig, store, ref)
    base.release()
    require(init == old['preflight'] and store.digest == old['ram'] and ref['checkpoint'] == old['source']
            and sha(SOURCE/'roster.json') == old['roster_sha256'], 'Different S03 data or initialization')
    raw = prepared(0, 'train')
    ds = store.apply(raw)
    pairs, mapping, coverage = pairing(raw, ds, old)
    plan = dict(job=root.name, config=cfg, preflight=init, paired=pairs, ram=store.digest,
                roster_sha256=old['roster_sha256'], source=ref['checkpoint'], seed=42,
                control_sha256=PLAN_SHA, layout_sha256=sha(CONTROL/'layout.json'), coverage=coverage)
    if resuming:
        require(read(root/'plan.json') == plan and read(root/'roster.json') == read(SOURCE/'roster.json')
                and read(root/'layout.json') == read(CONTROL/'layout.json'), 'Changed G01 plan')
    else:
        dump(root/'roster.json', read(SOURCE/'roster.json'))
        dump(root/'layout.json', read(CONTROL/'layout.json'))
        dump(root/'plan.json', plan)
    event(root, 'paired_verified', tiles=len(mapping), cap=CAP, coverage=coverage)
    run = root/'G01'
    require(all(sha(HERE/n) == h for n,h in codes.items()), 'Trainer changed')
    if not (run/'complete.json').is_file():
        if resuming and (run/'last.json').is_file():
            checked_epochs(run, cfg, ref, pairs, read(run/'last.json')['epoch'])
        event(root, 'smoke')
        proof = smoke(raw, ds, cfg, orig, mapping, init['initial'])
        base.release()
        dump(root/'smoke.json', proof)
        event(root, 'smoke_passed', **proof)
        event(root, 'training', arm='G01')
        train(run, cfg, orig, store, ref, plan, resuming, mapping)
        base.release()
    done = read(run/'complete.json')
    epochs, snapshots = checked_epochs(run, cfg, ref, pairs, 8)
    winner = max((e for e in epochs if 'validation' in e), key=lambda e:e['validation']['map'])
    require(done['steps'] == 672 and done['epochs'] == 8 and done['signature'] == identity(cfg)
            and read(run/'config.json') == cfg and done['best_epoch'] == winner['epoch']
            and done['best_map'] == winner['validation']['map'], 'Incomplete or misselected G01')
    checks = {tag:read(run/(tag+'.json')) for tag in ('best','last')}
    for tag, head in checks.items():
        ep = done['best_epoch'] if tag == 'best' else 8
        require(head['epoch'] == ep, f'Wrong {tag} checkpoint epoch')
        left = base.restore(run, tag, cfg)['ema']
        right = base.restore(run, f'epoch_{ep:03d}_ema', cfg)['ema']
        require(left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left),
                f'G01 {tag} EMA differs from retained epoch {ep}')
        del left, right
    if not (run/'recheck.json').is_file() or read(run/'status.json')['event'] != 'verified':
        event(root, 'rechecking')
        base.recheck(run, cfg, store, ref)
        base.release()
    report = read(run/'recheck.json')
    check_scores(report['validation'], ref['scores'])
    require(report['checkpoint'] == checks['best'] and report['epoch'] == done['best_epoch']
            and sha(run/report['snapshot']['file']) == report['snapshot']['sha256'], 'Bad G01 replay')
    require(all(sha(HERE/n) == h for n,h in codes.items()) and base.core.code_hashes() == orig['code'],
            'Changed sources')
    return dict(job=root.name, finished=now(), plan_sha256=sha(root/'plan.json'), code=codes,
                complete=done, checkpoints=checks, ema=snapshots, epochs=epochs,
                recheck=report, recheck_sha256=sha(run/'recheck.json'))
