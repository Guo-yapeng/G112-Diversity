"""Remote-only regression check; no re-fit or write to any input, archive or older run."""
from review49 import *
from html.parser import HTMLParser

def readcsv(path):
    with (D/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

class Gallery(HTMLParser):
    def __init__(self):
        super().__init__();self.count=Counter()
    def handle_starttag(self,tag,attrs):
        self.count[tag]+=1
        if tag=='image':
            href=dict(attrs)['href'];assert href.startswith('data:image/jpeg;base64,')
            jpg=base64.b64decode(href.split(',')[1],validate=True)
            image=cv2.imdecode(np.frombuffer(jpg,np.uint8),1)
            assert image is not None and max(image.shape[:2])==520
        if tag=='rect':
            q=dict(attrs);assert float(q['width'])>0 and float(q['height'])>0

def check_review():
    gallery=Gallery();gallery.feed((D/'review.html').read_text());gallery.close()
    cases=readcsv('cases.csv');assert len(cases)==gallery.count['section']==36
    assert gallery.count['image']==gallery.count['svg']==108 and gallery.count['option']==7
    assert len({(r['group'],r['scene']) for r in cases})==36
    names=frozen('val')[0];gt=validation()[0]['v2']
    for row in cases:
        i=names.index(row['image']);j=int(row['gt_index'])
        if j>=0:assert row['category']==LABEL[int(gt[i][j,0])]
        else:assert LABEL.index(row['category']) not in gt[i][:,0]
    rows=readcsv('target_comparison.csv');assert len(rows)==4588
    for r in rows:
        i=names.index(r['image']);k=int(r['gt_index']);assert r['category']==CATS[int(gt[i][k,0])]
    h={}
    for tag in [BASE,RSCORE,EDGE,ROUTE]:
        top=sum(0<int(r[tag+'_rank'])<=int(r['class_gt']) for r in rows)
        allhits=sum(int(r[tag+'_hits']) for r in rows)
        assert sum(int(r['hits']) for r in readcsv('thresholds.csv') if r['labels']=='v2' and r['tag']==tag)==allhits
        h[tag]=top
    return dict(cases=len(cases),images=gallery.count['image'],targets=len(rows),top_n_hits=h)

if __name__=='__main__':
    met.self_test();truth,scenes,folds=validation()
    report=check_review();print('review',report)
    table=readcsv('archives.csv');assert len(table)==len({r['sha256'] for r in table})==10
    for split in ('val','test'):
        names,z,ref=frozen(split);pred=predict(split)
        tagged={r['tag']:r for r in table if r['split']==split};assert set(tagged)==set(SELECT)
        assert np.array_equal(pred[ROUTE][ref],pred[PAIR][ref]) and np.array_equal(pred[ROUTE][~ref],pred[FLEX][~ref])
        for k in SELECT:
            record=tagged[k];file=Path(record['path']);assert sha(file)==record['sha256']
            q=readback(file,names,pred[k]);assert len(q)==int(record['images'])
            if split=='val':
                for key,y in truth.items():
                    assert abs(assess(q,y)['map']*100-float(record[key]))<1e-9
            else:assert not record['v2'] and not record['official']
        print('verified',split,len(tagged),'archives')
    save('verified.json',dict(**report,archives=10,validation_scores_replayed=10,test_scores_known=False))
