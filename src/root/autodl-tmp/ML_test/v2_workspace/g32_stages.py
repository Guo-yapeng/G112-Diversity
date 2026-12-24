"""G32-A: retrieve only frozen Fold 0 views and verify the G31 stage digests. CPU."""
import os
from pathlib import Path
import time
import g31_fusion as base
import numpy as np
from v2_entry import HERE, require, sha
from v2_run import dump, event, now, read, write_atomic

SRC = Path(os.environ['G31'])
OUT = Path(os.environ['G32'])
CHECK = '31ef8b7f4d459e9a7009c90deef3fde7e90f749067bfd968154ae2aefd31c5f9'


def run():
    assert __debug__ and not base.torch.cuda.is_available()
    base.torch.set_num_threads(1)
    base.cv2.setNumThreads(1)
    base.cv2.ocl.setUseOpenCL(False)
    path = SRC/'fusedBC02/summary.json'
    require(sha(path)==CHECK==read(path.parent/'status.json')['sha256'],'G31 changed')
    ref = read(path)
    cfg = ref['plan']
    require(all(sha(HERE/k)==v for k,v in cfg['code'].items()),'Fusion code changed')
    fixed, views, peer, _, _, plan = base.prepare()
    ds = fixed['ds']
    require(peer is not None and all(plan[k]==cfg[k] for k in ('views','heads','labels','fixed','deim')),
            'Changed G31 sources')
    assets = dict(names=np.array(ds.names))
    def array(rows):
        assert [r['name'] for r in rows]==ds.names
        p = np.array([r['pred'] for r in rows],dtype=np.float64)
        assert p.shape==(667,100,6) and np.isfinite(p).all()
        return p
    for key in ('flip','small','large'):
        assets[key] = array(views[key])
    other = fixed['peers'][0]
    assert [r['name'] for r in other]==ds.names
    assets['ng03'] = np.array([len(r['pred']) for r in other])
    assets['g03'] = np.array([row for r in other for row in r['pred']],dtype=np.float64)
    assert assets['ng03'].max()<=100 and np.isfinite(assets['g03']).all()
    assets['ntiles'] = np.array([len(fixed['tiles'].get(n,[])) for n in ds.names])
    assets['tiles'] = np.array([b for n in ds.names for b in fixed['tiles'].get(n,[])],dtype=np.float64)
    assert len(fixed['tiles'])==618 and assets['ntiles'].sum()==len(assets['tiles'])
    assets['tiled'] = np.array([n in fixed['tiles'] for n in ds.names])
    trace = {}
    for tag in ['control','B']:
        event(OUT,'replaying',arm=tag)
        src = SRC/'BC/e02'/(tag+'.json.gz')
        require(sha(src)==cfg['native'][tag],'Wrong G31 pass')
        native = base.stage.incoming(src,ds.names)
        joint = dict(views,native=native)
        four,raw = base.f.anchor(joint,fixed['tiles'])
        work = OUT/tag
        work.mkdir(mode=0o700)
        z = base.f.extract(work,ds,[raw,*fixed['peers']],list(joint.values())+fixed['old_views'])
        rows,direct = base.old.scored(z,ds,fixed['model'],plan['heads'])
        trace[tag] = {k:base.dv.digest(y) for k,y in [('native',native),('four',four),('tiles',raw),
                                                   ('direct',direct),('curve125',rows)]}
        require(trace[tag]==ref['arms'][tag]['stages'],'G31 intermediate drift')
        assets['direct_'+tag] = array(direct)
        del z
        event(OUT,'reproduced',arm=tag)
    blob = OUT/'views.npz'
    write_atomic(blob,lambda fp: np.savez_compressed(fp,**assets))
    dump(OUT/'replay.json',dict(when=now(),inputs=cfg['views'],stages=trace,g31=CHECK,fold=0,
        raw=cfg['raw'],v2=cfg['v2'],deim=cfg['deim'],peer=cfg['fixed']['inputs'][1],images=len(ds.names),
        tiled=len(fixed['tiles']),code=sha(HERE/'g32_stages.py'),test=False,training=False,
        sha256=sha(blob),shapes={k:list(a.shape) for k,a in assets.items()}))
    event(OUT,'complete',sha256=sha(OUT/'replay.json'))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(mode=0o700)
    try:
        event(OUT,'start')
        run()
    except BaseException as exc:
        event(OUT,'failed',error=repr(exc))
        raise
