"""Rebuild the original test branch in a fresh Linux workspace. See docs/07_完整复现教程.md."""
import argparse, contextlib, hashlib, io, json, os, shutil, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
PRI = ROOT/'priors'
G = lambda n: Path(os.environ[f'G{n}'])
C = lambda n: Path(os.environ[f'CACHE{n}'])
TAG = 'TestFull'

def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
        return h.hexdigest()

def write_zip(path, ns, p):
    import export49 as e
    raw = e.make(ns,p)
    e.readback(io.BytesIO(raw),ns,p)
    with path.open('xb') as f:
        f.write(raw)
    print(path.name, sha(path), flush=True)
    return e.sha(path)

def dfine(tag, names):
    # Same decoded floats as joint45.oldviews. No original RGB or model weights involved.
    with np.load(PRI / f'dfine_{tag}.npz') as z:
        assert z['names'].tolist() == names
        return z['fine']

def ranks(out):
    # Preserve original feature extractors and numeric implementation. Output is redirected
    # to a fresh directory; the original inference files remain read-only.
    import core49, candidates45, learn45, rerank45, joint45, rank49, fit49, edge49, refine49, compare49
    d = out/'rank'
    shutil.copytree(PRI/'G45',d)
    for key in ('candidates45.py','learn45.py','dynamic45.py','test_views.npz'):
        shutil.copyfile(candidates45.D/key, d/key)
    for path in (PRI/'G49').glob('*.npz'):
        shutil.copyfile(path,d/path.name)
    for mod in (learn45,rerank45,joint45,rank49,fit49,edge49,refine49,compare49):
        mod.D = d
    rerank45.oldviews = joint45.oldviews = dfine
    ns = candidates45.load('test')[0]
    learn45.run('test')
    with (d/'rank.log').open('x') as log, contextlib.redirect_stdout(log):
        rerank45.run_rank('test')
    core49.G45 = d
    core49.frozen.cache_clear()
    p = core49.frozen('test')[1]
    write_zip(out/'G45-Rank.zip',ns,p)
    # rank49.G45 still points at test_views.npz; frozen() reads rank.log from d.
    feats = rank49.features('test',False)
    np.savez(d/'test_features.npz', **feats)
    edge49.extract('test')
    route = compare49.predict('test')[compare49.ROUTE]
    write_zip(out/'G49-Route.zip',ns,route)

def foreground(out):
    import run62 as g
    from score50 import zipread
    names,n,z,_,meta = g.data(TAG,False)
    ns = names[n:]
    assert (n,len(ns)) == (2000,1000) and not set(ns) & set(names[:n])
    route = zipread(out/'G49-Route.zip',ns)
    t = g.m.token(z)
    bank, mu, gs = g.gallery(names,n,t,z)
    pred,stats = g.infer(route,True,t,n,z,bank,mu,gs,False)
    p = g.selected(pred,True,False)['expert']
    print('G62',stats)
    write_zip(out/'G62-Foreground.zip',ns,p)

def memory(out):
    import local68 as l
    from score50 import zipread
    import scan81 as scan
    # Reuse original image-only motion cache, recompute detector role bits from training labels.
    s,lib,_,ema = l.get_bank(TAG)
    ns = s['val']
    p = zipread(out/'G62-Foreground.zip',ns)
    l.init(s,lib)
    i,j,z = l.get(TAG,s,p,True)
    with (out/'TestRoute_features.npz').open('xb') as f:
        np.savez_compressed(f,names=ns,i=i,j=j,z=z)
    print('G68:',len(i),ema,flush=True)
    scan.run(TAG)
    checked_copy(C(81)/'TestFull_tracks.npz',out)

def checked_copy(src,out):
    path = out/src.name
    if not path.exists():
        with src.open('rb') as a, path.open('xb') as b:
            shutil.copyfileobj(a,b)
    assert sha(path)==sha(src)
    print(path.name,sha(path),flush=True)

def appearance(out):
    import combine81, local68, verify90
    from score50 import zipread
    with np.load(out/'TestRoute_features.npz') as a:
        ns = a['names'].tolist()
        parent = zipread(out/'G62-Foreground.zip',ns)
        p68 = local68.summarize(parent,a['i'],a['j'],a['z'],True,TAG,'TestRoute')[0]['neighbor']
    refs,_ = combine81.load(TAG,ns)
    p81 = combine81.compose(p68,refs,True,['loc'])[0]['loc']
    write_zip(out/'G81-Peak.zip',ns,p81)
    verify90.bank(TAG,ns,{TAG:p81})
    checked_copy(C(90)/'TestFull_logits.npz',out)
    checked_copy(C(83)/'TestFull_views.npz',out)
    checked_copy(ROOT/'inputs/calibrator.npz',out)

def calibration(out):
    import calibrate89 as h
    with np.load(PRI/'route_calibration.npz') as f:
        ns,p,idx,e = f['names'].tolist(),f['p'],f['idx'],f['e'].astype(float)
    assert len(ns)==667 and ns==h.f.split('Hard')['val']
    x = h.inputs(p,idx,e,True)
    y = h.label(ns,p,idx)
    b,m,target,c,z,rate = h.params('joint',x,y)
    tr = np.ones(len(b),dtype=bool)
    _,state = h.regressor(b,m,target,c,z,tr,~tr,rate)
    with (out/'refit_calibrator.npz').open('xb') as f:
        np.savez_compressed(f,**state)
    with np.load(ROOT/'inputs/calibrator.npz') as f:
        for k,q in state.items():
            print(k, 'max_abs',np.abs(q-f[k]).max())
            np.testing.assert_array_equal(q,f[k])
    print('Route calibrator: exact')

def main():
    if not __debug__:
        raise RuntimeError('Requires Python assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    stages={'ranks':ranks,'foreground':foreground,'memory':memory,'appearance':appearance,'calibration':calibration}
    ap.add_argument('stage',choices=stages)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    stages[args.stage](args.output.resolve())
if __name__=='__main__':main()
