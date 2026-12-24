"""CPU-only post-run verification and concise, reproducible G54 report."""
import math,sys,csv,torch
from data54 import *
from score54 import readout,ARMS,PAIRS,SEEDS,t,b
from measure54 import read_pair,assess
from memory54 import provenance
from verify_checkpoint54 import verify as checkpoint

def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def anchors():
    manifest={path:sha for sha,path in (s.split(None,1) for s in (t.D/'manifest.sha256').read_text().splitlines())}
    protected={path:sha for path,sha in manifest.items() if path.endswith('results.zip') or Path(path).suffix=='.py' or path.endswith('warps.npz')}
    check(sum(k.endswith('/G45-Rank/results.zip') or k.endswith('/G49-Route/results.zip') for k in protected)==4,'missing anchors')
    for path,sha in protected.items():check(digest(Path(path))==sha,'anchor drift: '+path)
    return protected

def p0(tag,epochs,final):
    run=D/tag;steps=[];cfg=r.read((O/'B' if tag=='Hard' else run)/'plan.json');s=split(tag)
    check(cfg['data']==v.INPUT_HASH and cfg['raw']==v.SOURCE_HASH and cfg['hw']==[864,1536] and cfg['seed']==42,'model spec change')
    if tag!='Hard':
        check(all(digest(D/n)==sha for n,sha in cfg['files'].items()) and all(digest(v.HERE/n)==sha for n,sha in cfg['base'].items()),'trainer files')
        check(r.read(run/'transfer.json')==r.read(O/'B/transfer.json') and cfg['split_sha']==PINS[tag] and cfg['micro']*cfg['acc']==16,'wrong model or split')
        check(cfg['ram']==r.read(run/'memory.json')['sha256'] and r.read(run/'memory.json')['raw_bitwise_equal'],'cache integrity')
        if final:
            checkpoint(tag);check(r.read(run/'last.json')['epoch']==24,'uncompleted detector')
    for ep in epochs:
        obj=r.read(run/f'score_{ep:03d}.json');tr,va,sha,loss=read_pair(tag,ep);check(obj['ema']==sha and obj['loss']==loss and obj['roster']==PINS[tag],'wrong predictions')
        for role,p in [('train',tr),('val',va)]:
            metric=obj['metrics'][role]['v2'];check(metric['pred']==100*len(s[role]) and metric['images']==len(s[role]) and not metric['invalid_pred'],'wrong eval')
            if ep==20 or not final:
                for lab in ('v2','official'):check(obj['metrics'][role][lab]==assess(s[role],p,lab),'P0 score replay failure')
        steps.append(ep)
    if final:
        done=r.read(run/'complete.json');check(all(digest(run/f'score_{ep:03d}.json')==done['scores'][str(ep)] for ep in epochs),'score receipt')
        for ep in range(1,25):
            rec=r.read((O/'B' if tag=='Hard' else run)/f'epoch_{ep:03d}.json');check(rec['step']==84*ep and rec['samples']==1344 and rec['sampling']==cfg['sampling'][str(ep)] and math.isfinite(rec['loss']),'P0 training audit')
    print('P0 verified',tag,steps,flush=True)

def p1(tag):
    run=D/tag;folder=run/'P1';f=r.read(folder/'receipt.json');names,variants,sha=readout(tag,False);pr=provenance(tag)
    check(len(variants)==len(ARMS) and f['source']==sha and f['code']==digest(D/'score54.py') and f['primary']=='direct_loc','incorrect P1 experiment')
    check(all(digest(folder/name)==value for name,value in f['outputs'].items()),'P1 CSV drift')
    check(len(rows(folder/'paired.csv'))==4*(len(PAIRS)+1) and len(rows(folder/'scores.csv'))==len(ARMS),'arm count')
    check(pr['features']==digest(C/tag/'features.pt') and r.read(run/'features.json')['val_error']<=1.3e-7,'trunk replay')
    for seed in SEEDS:
        ck=run/f'heads_{seed}.pt';rec=r.read(run/f'heads_{seed}.json');check(digest(ck)==rec['sha256'] and rec['identity']==r.identity(pr),'heads drift')
        state=torch.load(ck,map_location='cpu',weights_only=True);check(state['identity']==rec['identity'] and state['seed']==seed,'head origin')
        for key,cls in [('local',t.Local),('direct',t.Memory),('paired',t.Memory)]:
            m=cls();m.load_state_dict(state['weights'][key],strict=True);y=rec[key]
            check(y['mode']=='graph' and y['stats']['steps']==y['epochs']*math.ceil(y['n']/32) and all(torch.isfinite(x).all() for x in m.parameters()),'head update audit')
    for key,field in [('base','base'),('direct_loc','loc')]:check(abs(assess(names,variants[key],'v2')['map']*100-f[field])<1.e-9,'P1 score replay')
    check(abs(f['loc']-f['base']-f['map']['delta'])<1.e-9,'incorrect contrast');print('P1 verified',tag,f['map']);return f

def interval(q):return f"{q['delta']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]"

def report(f):
    p0r=D/'P0';curves=rows(p0r/'curves.csv');end=rows(p0r/'paired_24_minus_20.csv');common=rows(p0r/'common_held_out.csv');proxy=rows(p0r/'scale_proxy.csv')
    check(len(curves)==72 and len(end)==36 and len(common)==90 and len(proxy)==8,'incomplete P0 table')
    check((p0r/'learning_curves.png').read_bytes()[:8]==b'\x89PNG\r\n\x1a\n','bad plot')
    def v2(tag,role,ep):return next(x for x in curves if (x['split'],x['role'],x['labels'],int(x['epoch']))==(tag,role,'v2',ep))
    def delta(tag,role):return {k:float(a) for k,a in next(x for x in end if (x['split'],x['role'],x['labels'],x['metric'])==(tag,role,'v2','map')).items() if k in ('delta','lo','hi')}
    q=f['Distribution'];gate=q['map']['lo']>0 and q['raw']['delta']>0 and q['common']['delta']>0 and f['Random']['map']['delta']>0
    action='Further independent replication is warranted; do not promote automatically.' if gate else 'Hold the current anchors; the full robustness gate was not met.'
    text=['# G54 | Validation distributions and cross-image localization', '',action,'',
        'All scores are percentages. Differences and intervals are percentage points, scene-resampled within each split. Hard reuses G28-B. Each other split is independently trained from official COCO. No validation or test examples used as references in their own fold. No test labels, online scores or external submissions. Historical G45-Rank and G49-Route archives are unchanged.',
        '', '## Detector curves, no augmentation, EMA, FP32', '', '| Split | Train E20 | Val E20 | Val AP75 E20 | Train E24-E20 | Val E24-E20 |', '|---|---:|---:|---:|---:|---:|']
    for tag in PINS:
        tr=v2(tag,'train',20);va=v2(tag,'val',20);text.append(f"|{tag}|{float(tr['map']):.4f}|{float(va['map']):.4f}|{float(va['ap75']):.4f}|{interval(delta(tag,'train'))}|{interval(delta(tag,'val'))}|")
    text+=['','![Learning curves](P0/learning_curves.png)','', 'The independent sampling units for the intervals are scenes, not head seeds. 400 draws; retain only draws with all classes. Only four tricycle labels on Distribution. See P0/curves.csv for v2 and raw labels and P0/hits_24_minus_20.csv for GT recall at fixed top-100, not area AP.', '', '## Same-frame diagnostics (not causal)', '']
    for x in common:
        if x['epoch']=='20' and x['group'] in ('common','gain_support') and x['ref']=='Hard':text.append(f"* {x['alt']} vs Hard, {x['group']}, n={x['n']}, {x['classes']} classes: mAP {float(x['delta_map']):+.4f}, recall@75 {float(x['recall75_delta']):+.4f} pp.")
    text+=['','These models have different training sets; overlap comparisons are restricted to identical withheld images. P0/scale_proxy.csv uses only official COCO predictions, not a measured test GT size distribution.','', '## Frozen E20 detector, location-only cross-image residual', '', '| Split | Base | Direct | Delta mAP [95%] | Delta AP75 [95%] | Delta raw | Excl ball/tricycle | vs prior | vs random |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag,x in f.items():text.append(f"|{tag}|{x['base']:.4f}|{x['loc']:.4f}|{interval(x['map'])}|{interval(x['ap75'])}|{x['raw']['delta']:+.4f}|{x['common']['delta']:+.4f}|{interval(x['prior'])}|{interval(x['negative'])}|")
    text+=['','Primary: Distribution v2 mAP, 3 head seeds averaged before decoding, identical detector logits and classes. Per-split P1/paired.csv, scores.csv, categories.csv, groups.csv, hits.csv contain controls. Positive gains vs baseline do not establish learned attention beats the geometric prior. No 36-60 epoch extension was run.','']
    r.write_atomic(D/'results.md',lambda h:h.write(('\n'.join(text)).encode()));return gate

def main(preview=False):
    torch.set_num_threads(2);old=anchors();print('protected',len(old));check(digest(O/'model.safetensors')==g.m.COCO_SHA256,'init')
    if preview:
        p0('Distribution',[4],False);p0('Hard',[20,24],False);check(r.read(D/'control/P1/receipt.json')['smoke'],'legacy smoke')
        check(len(rows(D/'control/common_epoch04.csv'))==5,'intersection controls');print('first checkpoint, Hard control, paired bootstrap, archives OK');return
    for tag in PINS:p0(tag,EPOCHS,True)
    f={tag:p1(tag) for tag in PINS};scale=r.read(D/'scale_receipt.json');check(scale['sha256']==digest(D/'scale_test.npz') and scale['official']==g.m.COCO_SHA256 and not scale['test_gt'],'scale audit')
    gate=report(f);r.dump(D/'verified.json',dict(at=r.now(),protected=len(old),rosters=list(PINS),p0_epochs=list(EPOCHS),p1_seeds=list(SEEDS),p1_arms=len(ARMS),further_review=gate,promoted=False,submitted=False))
    files=[p for root in [D,C] for p in root.rglob('*') if p.is_file() and p.suffix in ('.py','.sh','.md','.csv','.json','.png','.npz','.pt') and not {'mplconfig','control'}.intersection(p.parts)]
    manifest={str(p):digest(p) for p in files};manifest.update(old);body=''.join(f'{sha}  {path}\n' for path,sha in sorted(manifest.items()))
    r.write_atomic(D/'manifest.sha256',lambda f:f.write(body.encode()));print('verified entries',len(manifest),flush=True)

if __name__=='__main__':main('--preview' in sys.argv)
