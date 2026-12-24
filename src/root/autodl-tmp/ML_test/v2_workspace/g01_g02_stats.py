"""Locked paired scene sensitivity. Results condition on trained models and selected rules."""
import os
import numpy as np
import dual_validate as dv
import t06_hits as hits
import t12_stats as paired
from t12_eval import labels, load_predictions
import g02_bootstrap as boot
from g01_g02_replay import T, G, H, DEST, ARMS, BASE
import v2_entry as v
from v2_entry import require,sha
from v2_run import read,dump,event,now

def run():
    path=DEST/'stability'
    path.mkdir(exist_ok=False)
    require(read(DEST/'status.json')['event']=='completed' and
            read(DEST/'status.json')['sha256']==sha(DEST/'summary.json'),'Missing replay')
    joint=read(DEST/'summary.json')
    require(all(sha(v.HERE/p)==h for p,h in joint['hashes'].items()),'Changed archives')
    main=read(G/'summary.json')
    ds=v.prepared(0,'val')
    labs=labels(ds)
    scenes={n:ds.info[n]['scene_group'] for n in ds.names}
    ids,weights,totals,n,omit=boot.design(scenes,labs)
    summary=dict(started=now(),seed=boot.SEED,trials=boot.REPS,valid=n,
                 omitted=len(omit),weights_sha256=dv.digest(weights.tolist()),
                 code_sha256={k:sha(v.HERE/k) for k in ['g01_g02_stats.py','t06_hits.py','t12_stats.py','g02_bootstrap.py']},
                 source_sha256=sha(DEST/'summary.json'),contrasts={},hits={})
    require(summary['weights_sha256']==read(H/'bootstrap_all.json')['folds']['0']['weights_sha256'],'Group mismatch')
    branches={**main['variants'],**joint['results']}
    result={}
    for key,meta in branches.items():
        src=T if key.startswith('T10') and key not in joint['results'] else (DEST if key in joint['results'] else G)
        rows=load_predictions(src,meta)
        require([r['name'] for r in rows]==ds.names,'Incomplete split')
        ref=meta['scores']
        if key==BASE:
            anchor=rows
        if key in ['G01-oldtiles-D','G01-four-D','G01-all-D']:
            audit=hits.compare(anchor,rows,labs,scenes)
            dump(path/(key+'-hits.json'),audit)
            summary['hits'][key]={l:{t:{s:[a[s][k] for k in ('gt','both','a_only','b_only')] for s in ('small','all')}
                                     for t,a in target.items()} for l,target in audit.items()}
        chunks=boot.collect(rows,scenes,ids,labs)
        mats={}
        for lab,parts in chunks.items():
            require(dv.digest(labs[lab].items())==ref['dual'][lab+'_labels_sha256'],'Wrong labels')
            score=ref if lab=='official' else ref['dual']['v2']
            mats[lab]=paired.scores(parts,score,weights,totals[lab],test=True)
        result[key]=mats
        event(path,'reproduced',key=key)
    pairs=[(k,BASE) for k in branches if k!=BASE]
    pairs+= [(k+'-D',k) for k in ARMS if k!=BASE]+[(k+'-D',BASE+'-D') for k in ARMS if k!=BASE]
    pairs+= [('G01-four','T10-B'),('G01-oldtiles-D','G01-four-D'),('G01-oldtiles','G01-four')]
    for a,b in pairs:
        name=a+' vs '+b
        summary['contrasts'][name]={}
        for lab in labs:
            delta=result[a][lab]-result[b][lab]
            item=boot.contrast(delta,n,omit)['all']
            item['excluding_boat_uav_pp']=float(np.delete(delta[0],[1,10]).mean())
            summary['contrasts'][name][lab]=item
    summary['finished']=now()
    dump(path/'summary.json',summary)
    event(path,'completed',sha256=sha(path/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    run()
