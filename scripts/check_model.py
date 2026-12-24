"""Validate the DEIMv2 source tar and supplied external COCO tensor bundle on CPU."""
from pathlib import Path
import json,hashlib,os,sys
ROOT = Path(__file__).resolve().parents[1]
D = ROOT/'src/root/v2_g28_1219_a'
sys.path.insert(0,str(ROOT/'src/root/autodl-tmp/ML_test/v2_workspace'))
import torch
import g28_model as g
os.environ["G28"]=str(D)
from g28_probe import TAR

def main():
    if not __debug__:
        raise RuntimeError('Requires assertions')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    weight=Path(sys.argv[1]).resolve(strict=True)
    assert weight.suffix=='.safetensors'
    assert hashlib.sha256((D/'deimv2.tar.gz').read_bytes()).hexdigest()==TAR
    net,criterion,proof=g.build(D/'deimv2',weight,hw=(864,1536))
    reference=json.loads((ROOT/'manifests/history/G29/B/transfer.json').read_bytes())
    for key in ('sha256','loaded_tensors','trainable_params','dinov3_params','eval_anchors','config'):
        assert proof[key]==reference[key], key
        print(key,proof[key])
    assert len(net.ir.gates)==len(net.depth.gates)==3
    print('DEIMv2-L COCO -> 7-channel, 12-class detector verified (CPU)')
if __name__=='__main__':main()
