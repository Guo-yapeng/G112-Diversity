from memory52 import *
def rows(name):return list(csv.DictReader((HERE/name).open(encoding='utf-8-sig')))
def summary52():
    report=['# G52 | First retrieval contrast','', 'v2 mAP points; compare within rows. Raw-label scores and AP75 in each CSV. No test scoring or change to the reference pipelines.','', '| Backbone | Split | No ref | Random | Matched | Matched minus no ref |','|---|---|---:|---:|---:|---:|'];initial=[]
    for name,tag in [('G28','Hard'),('G49','Hard')]+[('Probe',t) for t in ('Hard','Random','Distribution')]:
        file=f'{name}_{tag}';s=rows(file+'.csv');assert len(s)==6
        if name=='Probe':
            ck=torch.load(HERE/(tag+'_head.pt'),weights_only=True,map_location='cpu');assert ck['split']==tag and ck['roster']==sha(G51/(tag+'.json')) and ck['epochs']==12;initial.append(ck['initial'])
        d={u['arm']:float(u['map']) for u in s if u['labels']=='v2'};assert len(d)==3
        with np.load(HERE/(file+'.npz')) as z:
            ns=z['names'].tolist();assert ns==roster(tag)['val'];keep=~active(tag,ns)
            for k in d:
                p=z[k];assert p.shape==(667,100,6) and np.isfinite(p).all() and np.array_equal(p[keep],z['none'][keep]) and np.all(np.diff(p[...,5],axis=1)<=0)
        report.append('| %s | %s | %.5f | %.5f | %.5f | %+.5f |'%(name,tag,d['none'],d['random'],d['matched'],d['matched']-d['none']))
    assert len(set(initial))==1
    report+=['','G28 and G49 are actual historical held-out baselines. G49 is an exploratory score-only transfer with fixed .25 IoU^2 weighting; no candidate geometry changes. See *_contrasts.csv for scene bootstrap intervals.','', 'Probe = independent 12-epoch classification heads with frozen COCO localization and image-only sensor/ROI features, one seed. No project-trained trunk in the new splits. Random and Distribution share scenes with their own training galleries. Distribution has 4 tricycle GT. This tests sensitivity to the split, not generalization to new scenes or a forecast of test mAP.','', 'Entry points: env52.sh, memory52.py, transfer52.py, probe52.py, verify52.py. Caches and predictions have write-once safeguards.']
    text='\n'.join(report)+'\n';print(text);(HERE/'results.md').write_text(text)
if __name__=='__main__':summary52()
