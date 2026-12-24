"""Read-only v2 data entry and D-FINE compatibility checks. No trainer or checkpoint loader."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import importlib.util
import json
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
V2 = HERE / 'processed_data/v2'
RAW = PROJECT / 'datasets/train'
GATES = PROJECT / 'scripts/train_dfine_gated.py'
VENDOR = PROJECT / 'vendor/dfine'
SOURCE_HASH = '40261bdaf8e5d4c706fbb2a852f5dde2c52ce8bca7c9d8d060dc10e2fe1c381d'
INPUT_HASH = '8264aea1475bf026093f2d547251ac26bddaa5f7fd0a083ef755a7e52be2ae9f'
GATES_HASH = '62087f0f9e737d18e7e541ef310552efb00194266a24cc4a77df16aab062bf28'
CHANNELS = ('R','G','B','IR','depth','ir_valid','depth_valid')
DFINE_ORDER = (0,1,2,3,4,6,5)

def require(test, msg):
    if not test:
        raise ValueError(msg)

def sha(path):
    require(path.resolve(strict=True) == path and path.is_file(), f'Unsafe or missing input: {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(root, paths, count, expected):
    paths = sorted(paths, key=lambda p:p.relative_to(root).as_posix())
    require(len(set(paths)) == len(paths) == count, f'Unexpected number of inputs: {len(paths)}')
    h = hashlib.sha256()
    with ThreadPoolExecutor(4) as pool:
        for p, value in zip(paths, pool.map(sha, paths)):
            h.update(f'{value}  {p.relative_to(root).as_posix()}\n'.encode())
    require(h.hexdigest() == expected, f'Unexpected data revision in {root}')
    return h.hexdigest()

@lru_cache(maxsize=1)
def verify_inputs():
    files = [p for d in ('labels','masks','splits') for p in (V2/d).rglob('*') if p.is_file()]
    files += [V2/'metadata/images.csv', HERE/'train_prep/dataset.py', HERE/'train_prep/modalities.py']
    digest(HERE, files, 6009, INPUT_HASH)
    raw = [p for d in ('visible','infrared','depth','labels') for p in (RAW/d).iterdir()
           if p.suffix.lower() in ('.png','.jpg','.txt') and p.is_file()]
    digest(PROJECT, raw, 8000, SOURCE_HASH)
    sys.path.insert(0,str(HERE))
    from train_prep import dataset, modalities
    for mod in (dataset,modalities):
        require(Path(mod.__file__).resolve().parent == HERE/'train_prep', 'Unexpected loader origin')
    require(dataset.CHANNELS == CHANNELS, 'Wrong channel order')
    return dataset.PreparedTrain

def prepared(fold, split):
    if fold not in (0,1,2) or split not in ('train','val','full'):
        raise ValueError((fold,split))
    return verify_inputs()(source=RAW, out=V2, fold=fold, split=split)

class V2Dataset(torch.utils.data.Dataset):
    """Native v2 order, no scaling beyond the v2 loader, only 16:9 sizes divisible by 32."""
    def __init__(self, fold, split, width=1024, seed=None):
        require(width > 0 and width % 512 == 0, 'Use 512, 1024 or 1536 for exact 16:9 inputs')
        require(seed is None or split != 'val', 'Do not augment validation images')
        self.data = prepared(fold,split)
        self.width, self.seed, self.epoch = width, seed, 0

    def __len__(self):
        return len(self.data)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        seed = None if self.seed is None else np.random.SeedSequence([self.seed,self.epoch,index])
        s = self.data.get(index, width=self.width, augment_seed=seed, weak_depth=0.)
        require(s['channels'] == CHANNELS, 'Wrong v2 channel layout')
        x = torch.from_numpy(s['image']).permute(2,0,1).contiguous()
        y = torch.from_numpy(s['labels'])
        return x, dict(labels=y[:,0].long(), boxes=y[:,1:].float(), name=s['image_id'],
                       group=s['group'], depth_format=s['depth_format'])

def collate(batch):
    images, items = zip(*batch)
    targets = [{k:t[k] for k in ('labels','boxes')} for t in items]
    meta = [{k:t[k] for k in ('name','group','depth_format')} for t in items]
    return torch.stack(images), targets, meta

class V2GatedDetector(nn.Module):
    """Public tensor layout is always v2. Convert exactly once at the existing gate boundary."""
    def __init__(self, model, shape):
        super().__init__()
        self.gated = model
        self.shape = tuple(shape)

    def forward(self, image, targets=None):
        require(image.ndim == 4 and image.shape[1] == 7 and image.is_floating_point(), 'Expected BCHW v2 floats')
        require(tuple(image.shape[-2:]) == self.shape, 'D-FINE anchor resolution mismatch')
        return self.gated(image[:, DFINE_ORDER], targets)

def make_dfine(size='l', shape=(576,1024)):
    require(size in ('l','x') and len(shape)==2 and all(i>0 and i%32==0 for i in shape), 'Invalid architecture or shape')
    require(sha(GATES) == GATES_HASH, 'Recheck the legacy model channel contract before using changed gates')
    sys.path.insert(0,str(VENDOR))
    from src.core import YAMLConfig
    require(Path(sys.modules['src'].__file__).resolve().is_relative_to(VENDOR), 'Unexpected D-FINE library')
    spec = importlib.util.spec_from_file_location('gates_for_v2',GATES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Build architecture only. No external weights, pretraining downloads, old data or resume.
    path = VENDOR/f'configs/dfine/objects365/dfine_hgnetv2_{size}_obj2coco.yml'
    cfg = YAMLConfig(str(path), num_classes=12, remap_mscoco_category=False,
                     eval_spatial_size=list(shape),
                     HGNetv2={'pretrained':False, 'freeze_at':-1, 'freeze_norm':False})
    require(cfg.yaml_cfg['HGNetv2']['pretrained'] is False, 'Disable automatic downloads')
    return V2GatedDetector(module.GatedDFine(cfg.model,'split'), shape)

def data_checks():
    groups, seen = {}, Counter()
    sums, folds = Counter(), []
    for k in range(3):
        tr, va = prepared(k,'train'), prepared(k,'val')
        a,b = set(tr.names),set(va.names)
        require(len(a)+len(b)==len(tr)+len(va)==2000 and not a & b and a|b==set(tr.info), 'Bad roster')
        require(all(set(v)<=a for v in tr.templates.values()) and not any(va.templates.values()), 'Mask leakage')
        for n in b:
            r = va.info[n]
            require(groups.setdefault(r['scene_group'],k)==k==int(r['val_fold']), 'Scene crossover')
        seen.update(b)
        folds.append([len(a),len(b)])
        # Prefer changed examples. Some splits have no JPG edits, so verify the path as well.
        loader = sys.modules[type(tr).__module__]
        for ds, root in ((tr,V2),(va,RAW)):
            for fmt in ('png','jpg'):
                choices = [n for n in ds.names if n.endswith('.'+fmt)]
                n = next((n for n in choices if
                          (RAW/'labels'/Path(n).with_suffix('.txt')).read_bytes()!=
                          (V2/'labels'/Path(n).with_suffix('.txt')).read_bytes()),choices[0])
                with patch.object(loader,'_boxes',wraps=loader._boxes) as read:
                    s = ds.get(ds.names.index(n),width=1024)
                    read.assert_called_once_with(root/'labels'/Path(n).with_suffix('.txt'))
                ref = np.loadtxt(root/'labels'/Path(n).with_suffix('.txt'), ndmin=2, encoding='utf-8-sig')
                require(np.array_equal(s['labels'],ref), 'Incorrect label source')
                x = s['image']
                require(x.shape==(576,1024,7) and x.dtype==np.float32 and np.isfinite(x).all()
                        and x.min()>=0 and x.max()<=1, 'Incorrect image shape or range')
                for value,mask in [(3,5),(4,6)]:
                    require(np.all(x[:,:,value][x[:,:,mask]==0]==0), 'Invalid pixels exposed')
    require(len(seen)==2000 and set(seen.values())=={1} and len(groups)==857, 'Incomplete group coverage')
    full = prepared(0,'full')
    require(set(full.names)==set(seen), 'Incomplete full-training roster')
    for n in full.names:
        for base,field in ((RAW,'raw_boxes'),(V2,'output_boxes')):
            rows = (base/'labels'/Path(n).with_suffix('.txt')).read_text(encoding='utf-8-sig').splitlines()
            require(len(rows)==int(full.info[n][field]), 'Wrong row count')
            sums[field] += len(rows)
    require(sums=={'raw_boxes':14417,'output_boxes':14498}, 'Unexpected label counts')
    return dict(source_sha256=SOURCE_HASH, v2_sha256=INPUT_HASH, files=6009,raw_files=8000,
                folds=folds,groups=len(groups),samples_checked=12,**sums)

@torch.inference_mode()
def check_forward(size,device):
    ds = V2Dataset(0,'train')
    names = ds.data.names
    indices = [next(i for i,n in enumerate(names) if n.endswith(ext)) for ext in ('.png','.jpg')]
    images, targets, meta = collate([ds[i] for i in indices])
    require(all(len(t['boxes'])==len(t['labels']) for t in targets), 'Target layout')
    require({m['depth_format'] for m in meta}=={'png','jpg'}, 'Format coverage')
    x = images.to(device)
    require(not torch.equal(x[:,5],x[:,6]), 'Need two distinct masks for this test')
    model = make_dfine(size).eval().to(device)
    hooks, checked = [], []
    def check_input(value,mask):
        def hook(mod,args):
            require(torch.equal(args[0],x[:,value:value+1]) and torch.equal(args[1],x[:,mask:mask+1]),
                    'Incorrect mask routing')
            checked.append(mask)
        return hook
    hooks.append(model.gated.ir.register_forward_pre_hook(check_input(3,5)))
    hooks.append(model.gated.depth.register_forward_pre_hook(check_input(4,6)))
    def check_fusion(mod,args):
        require(torch.equal(args[3],x[:,5:7]), 'Coverage order')
        checked.append(56)
    for gate in model.gated.fusion:
        hooks.append(gate.register_forward_pre_hook(check_fusion))
    result = model(x)
    for hook in hooks:
        hook.remove()
    require(checked==[5,6,56,56,56], 'Expected two auxiliary encoders and three gates')
    logits, boxes = result['pred_logits'],result['pred_boxes']
    require(logits.shape==(2,300,12) and boxes.shape==(2,300,4), 'Unexpected output dimensions')
    require(bool(torch.isfinite(logits).all() and torch.isfinite(boxes).all()), 'Nonfinite outputs')
    # Zero coverage in both auxiliary streams must recover RGB exactly.
    empty = x.clone()
    empty[:,5:] = 0
    fallback = model(empty)
    rgb = model.gated.detector(x[:,:3])
    for key in ('pred_logits','pred_boxes'):
        torch.testing.assert_close(fallback[key],rgb[key],rtol=1e-4,atol=1e-5)
    return dict(size=size,params=sum(p.numel() for p in model.parameters()),logits=list(logits.shape),
                boxes=list(boxes.shape),checked_gates=3,rgb_fallback=True,formats=['png','jpg'])

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forward',choices=['l','x'],nargs='+',default=[])
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.set_num_threads(2)
    info = data_checks()
    print(json.dumps(info),flush=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for size in args.forward:
        result = check_forward(size,device)
        print(json.dumps(dict(device=device,**result)),flush=True)
    print('Verified. No training or checkpoint loading.')
