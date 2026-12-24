from proto57 import *
from paired57 import compare
def main(tag):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,p=row.split('  ');assert sha(D/p)==h
    s,tr,p,ema=labelset(tag);ns=s['val'];lib=coco();bank=memory(s['train'],tr,lib);extra=dict(ema=ema,coco=read(H/'coco.json')['sha'],gallery=len(bank['ids']),counts=np.bincount(bank['labels'],minlength=12).tolist(),images=len(set(bank['ids'])))
    for name,base in [(tag,p)]+([('Route',baseline('val',ns)[1])] if tag=='Hard' else []):
        out=shifts(ns,base,lib,bank,name=='Route');compare(D,C,name,tag,ns,out,'contrast',extra,['wrong','cosine'])
if __name__=='__main__':main(sys.argv[1])
