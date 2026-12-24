"""Rebuild Equal, Rank, Even, Half and Only after swapping both DEIM 2048 views.

python -B refit47.py e02 val
python -B refit47.py e02 test

Use 'replay' in place of e02 to refit G45 from its original 2048 inputs. Reference
arm archives are read only for replay diagnostics, after producing predictions.
"""
import argparse
import os
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import scipy
from scipy.special import expit

sys.dont_write_bytecode = True
D = Path(__file__).resolve().parent
G45 = D.parent / "analysis_g45_1219"
REMOTE = not G45.is_dir()
if REMOTE:
    G45 = Path(os.environ['G45'])
sys.path[:0] = [str(G45), '/root/autodl-tmp/ML_test/v2_workspace' if REMOTE else str(D.parent)]
import candidates45 as candidates
import dynamic45
import learn45
import rerank45
import v2_metrics as metrics


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def aligned(names, incoming, high):
    ids = np.asarray(incoming).astype(str).tolist()
    if not len(set(ids)) == len(ids) == len(names) or set(ids) != set(names):
        raise ValueError("Expected each baseline image exactly once")
    if high.shape != (len(names), 2, 100, 6):
        raise ValueError(f"Expected two full-frame high-resolution views, got {high.shape}")
    order = {name: i for i, name in enumerate(ids)}
    q = np.asarray(high[[order[n] for n in names]], dtype=np.float64)
    assert np.isfinite(q).all() and np.isin(q[..., 0], np.arange(12)).all()
    assert np.all(q[..., 3:5] > 0) and np.all(np.diff(q[..., 5], axis=2) <= 0)
    assert q[..., 5].min() >= 0 and q[..., 5].max() <= 1
    corners = candidates.corners(q)
    assert corners.min() >= -1e-7 and corners.max() <= 1 + 1e-7
    return q


def views(epoch, tag):
    names, b, t = candidates.load(tag)
    if not REMOTE:
        with np.load(D.parent / "analysis_g43_1219" / "baseline.npz") as f:
            assert names == f["names" if tag == "val" else "test_names"].tolist()
    if epoch == "replay":
        # Exercise the reorder path with the archive provided in reverse image order.
        high = aligned(names, names[::-1], t[::-1, 2:])
        assert np.array_equal(high, t[:, 2:])
        src = G45 / f"{tag}_views.npz"
    else:
        src = D / f"{tag}2048_{epoch}.npz"
        with np.load(src, allow_pickle=False) as f:
            high = aligned(names, f["names"], f["pred"])
    mixed = np.concatenate((t[:, :2], high), axis=1)
    assert np.array_equal(mixed[:, :2], t[:, :2])
    fine = rerank45.oldviews(tag, names)
    assert digest(fine) == dict(val='e00d807898f285bdb75cc6f6cd96ef9b333c685075ae4f6e27ddd316fc2151cc',
                                 test='2c8a4e54b727775dd6bed765672aa3eb4e6cd0bf294e88b278b71403230c1bea')[tag]
    info = dict(source=src.name, source_sha256=candidates.sha(src), original_2048=digest(t[:, 2:]),
                replacement_2048=digest(high), original_1536=digest(t[:, :2]), dfine=digest(fine),
                baseline=digest(b), roster=candidates.NAMES[tag])
    return names, b, mixed, fine, info


def rank_features(b, mixed, fine):
    active = (b[..., 5] >= .004) & ~np.isin(b[..., 0], (7, 11))
    feats = [rerank45.design_rank(frame[keep], old, new)
             for frame, keep, old, new in zip(b, active, fine, mixed, strict=True) if keep.any()]
    x, extra = map(np.vstack, zip(*feats))
    s = b[..., 5][active]
    assert np.all(s < 1) and len(s) == len(x) == len(extra)
    return active, {"base": x, "extended": np.column_stack([x, extra])}, np.log(s/(1.-s))


def fit_rank(names, b, active, design, prior, folds):
    scenes, groups, _, gt = learn45.layout(names)
    assert np.array_equal(folds, groups)
    labels = np.zeros((*active.shape, 10))
    for i, (p, target) in enumerate(zip(b, gt, strict=True)):
        assert np.array_equal(metrics._predictions(p)[0], p)
        for cls in np.unique(p[:, 0]):
            keep = p[:, 0] == cls
            labels[i, keep] = metrics._match(p[keep], target[target[:, 0] == cls])
    labels = labels[active]
    y = np.column_stack([labels[:, :5].mean(1), labels[:, 5:].mean(1)])
    g = np.repeat(folds, active.sum(1))
    weights = {}
    for name, u in design.items():
        beta = []
        for k in range(5):
            assert not set(scenes[groups == k]) & set(scenes[groups != k])
            train = g != k
            beta.append(rerank45.fit_priors(u[train], y[train], prior[train], 12.))
            learn45.log("rank_fit", kind=name, fold=k, train=int(train.sum()))
        weights[name] = np.stack(beta)
    return weights


def residuals(active, design, prior, ck, tag):
    vals = []
    if tag == "val":
        g = np.broadcast_to(ck["folds"][:, None], active.shape)[active]
    for name, u in design.items():
        pred = np.zeros((len(u), 2))
        assert ck[name].shape == (5, u.shape[1], 2)
        for k, beta in enumerate(ck[name]):
            use = g == k if tag == "val" else slice(None)
            pred[use] += expit(prior[use, None] + u[use] @ beta) / (1 if tag == "val" else 5)
        vals.append(pred)
    delta = np.zeros((*active.shape, 2))
    for j, weight in enumerate((.5, 2/3)):
        def change(q):
            w = q[:, 0]*(1-weight) + q[:, 1]*weight
            return np.log(w.clip(min=1e-9)/(1.-w).clip(min=1e-9))
        delta[:, :, j][active] = change(vals[1]) - change(vals[0])
    assert np.isfinite(delta).all()
    return delta


def arms(b, parts, probs, delta):
    values = np.split(probs.mean(1), np.cumsum(list(map(len, parts)))[:-1])
    equal, stats = dynamic45.apply(b, parts, values, "fixed")
    assert stats["max_removed"] < .004
    result = dict(equal=equal, rank=rerank45.update(b, equal, delta[:, :, 1], 1.),
                  even=rerank45.update(b, equal, delta[:, :, 0], 1.),
                  half=rerank45.update(b, equal, delta[:, :, 1], .5),
                  only=rerank45.update(b, b, delta[:, :, 1], 1.))
    for name, z in result.items():
        assert np.isfinite(z).all() and z.shape == b.shape and np.all(np.diff(z[..., 5], axis=1) <= 0)
        for src, ref, out in zip(b, b if name == "only" else equal, z, strict=True):
            def locked(p):
                return p[(p[:, 5] >= .50) | np.isin(p[:, 0], (7, 11))]
            assert np.array_equal(locked(src), locked(out))
            if name != "equal":
                assert Counter(map(tuple, ref[:, :5])) == Counter(map(tuple, out[:, :5]))
                extra = Counter(map(tuple, ref)) - Counter(map(tuple, src))
                assert not (extra - Counter(map(tuple, out)))
    return result, stats


def compare(tag, names, result, probs, delta):
    with np.load(G45 / f"{tag}_arms.npz") as a, np.load(G45 / f"{tag}_rank.npz") as r:
        err = dict(max_proposal_abs=float(np.abs(a["prob"] - probs).max()),
                   max_residual_abs=float(np.abs(r["delta"] - delta).max()), arms={})
        for name, new in result.items():
            old = a[name] if name == "equal" else r[name]
            removed, matched = 0, []
            for p, q in zip(old, new, strict=True):
                before = {tuple(row[:5]): row[5] for row in p}
                after = {tuple(row[:5]): row[5] for row in q}
                removed += len(before.keys() - after.keys())
                matched.extend(abs(before[k] - after[k]) for k in before.keys() & after.keys())
            err["arms"][name] = dict(unmatched=int(removed), max_matched_score_abs=float(max(matched)),
                                     mean_matched_score_abs=float(np.mean(matched)),
                                     changed_positions=int(np.any(old[:, :, :5] != new[:, :, :5], axis=2).sum()))
        if tag == "val":
            gt = learn45.layout(names)[3]
            def evaluate(p):
                return metrics.evaluate(dict(name=n, gt=y, pred=z)
                                        for n, y, z in zip(names, gt, p, strict=True))["map"]
            err["rank_v2"] = evaluate(result["rank"])
            err["original_rank_v2"] = evaluate(r["rank"])
            err["rank_v2_delta_pp"] = 100 * (err["rank_v2"] - err["original_rank_v2"])
    return err


def run(epoch, tag):
    start = time.monotonic()
    root = D / f"refit47_{epoch}"
    checkpoint = D / f"{root.name}_weights.npz"
    output = D / f"{root.name}_{tag}.npz"
    assert not output.exists() and not (tag == "val" and checkpoint.exists())
    names, b, mixed, fine, info = views(epoch, tag)
    parts, x = candidates.design(b, mixed)
    active, design, prior = rank_features(b, mixed, fine)
    learn45.log("features", epoch=epoch, tag=tag, candidates=len(x), active=len(prior))
    with learn45.threadpool_limits(limits=1):
        if tag == "val":
            learned = learn45.learn(names, b, parts, x)
            ck = fit_rank(names, b, active, design, prior, learned["folds"])
            ck.update(beta=learned["beta"], folds=learned["folds"], epoch=epoch,
                      val_source=info["source_sha256"])
            probs = learned["oof"]
            np.savez(checkpoint, **ck)
        else:
            with np.load(checkpoint, allow_pickle=False) as f:
                ck = dict(f)
            assert str(ck["epoch"]) == epoch
            assert digest(ck["folds"].astype("i8")) == learn45.FOLD_PIN
            probs = learn45.score(ck, x)
        delta = residuals(active, design, prior, ck, tag)
    result, stats = arms(b, parts, probs, delta)
    np.savez_compressed(output, names=names, **result)
    report = dict(epoch=epoch, split=tag, inputs=info, weight_sha256=candidates.sha(checkpoint),
                  output_sha256=candidates.sha(output), seconds=round(time.monotonic()-start, 3),
                  numpy=np.__version__, scipy=scipy.__version__, candidates=len(x),
                  rank_rows=len(prior), added=stats["added"], changed_images=stats["changed"])
    if epoch == "replay":
        report["replay"] = compare(tag, names, result, probs, delta)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    learn45.log("done", **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epoch", help="e02, e04, ... or replay")
    parser.add_argument("tag", choices=("val", "test"))
    args = parser.parse_args()
    if not re.fullmatch(r"e[0-9]{2,3}|replay", args.epoch):
        parser.error("invalid epoch")
    run(args.epoch, args.tag)
