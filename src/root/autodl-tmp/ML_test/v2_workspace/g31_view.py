"""G31-A: one G01 EMA, native image, stock vs row-major P5 position table."""
import fcntl
import os
from pathlib import Path
import sys

import torch
import t12_views as tv
import v2_entry as v
from v2_entry import require
from v2_run import dump, environment, event, now, read

G01 = tv.ROOT / 'g01_v2_f0_1218_a'
RUN = G01 / 'G01'
REFERENCE = G01 / 'comparison/summary.json'
COMPARISON = '064a086633f5b9d5c830893380cf87ab691cfb97b0dddd58bd043653f551529e'
NATIVE = 'b10b30a74b706b53ac6eb75bf453c122157f1303c327ec02ebf1caf90a20a4f7'
WEIGHTS = {'epoch_008_ema': '654172ff48eff63661e849af391344783fb3b5a76b84e493f36c409de451a339',
           'best': '70ee8b414f8e85e933318b3cefecfacd5d8561bfb8d19b549267f85fddaa611c'}
HW = (864, 1536)
BATCH = 8


def initialize():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled')
    environment(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def checkpoint():
    for name, digest in WEIGHTS.items():
        path = RUN/(name+'.pt')
        if path.is_file():
            require(v.sha(path) == digest, 'Changed G01 '+name)
            return path, digest
    raise FileNotFoundError('Missing G01 epoch 8 EMA')


def build():
    """Original positional layout. FP32, evaluation mode, CUDA, gradients disabled."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    path, _ = checkpoint()
    ck = torch.load(path, map_location='cpu', weights_only=True)
    require(ck['epoch'] == 8 and ck['step'] == 672 and ck['run'] == str(RUN)
            and ck['tag'] == path.stem, 'Unexpected G01 checkpoint metadata')
    net, _ = tv.build(ck['ema'], HW[1])
    encoder = net.gated.detector.encoder
    require(tuple(encoder.use_encoder_idx) == (2,) and encoder.num_encoder_layers == 1
            and tuple(encoder.feat_strides) == (8,16,32) and encoder.hidden_dim == 256
            and tuple(encoder.pos_embed2.shape) == (1,1296,256), 'Unexpected D-FINE encoder')
    return net.eval().requires_grad_(False)


def loader():
    """Use the same batch size, ordering and transformations as t05._views."""
    ds = v.V2Dataset(0,'val',width=HW[1])
    roster = read(G01/'roster.json')
    require(ds.data.names == roster['val'] and len(ds) == 667 and len(roster['train']) == 1333
            and set(roster['val']).isdisjoint(roster['train']), 'Fold 0 roster drift')
    return tv.make_loader(ds, BATCH, 8, 42)


def row_first(w, h, embed_dim=256, temperature=10000.):
    """Retain the channel order learned at square resolution."""
    from src.zoo.dfine.hybrid_encoder import HybridEncoder
    return HybridEncoder.build_2d_sincos_position_embedding(h, w, embed_dim, temperature)


def position(net, corrected=False):
    enc = net.gated.detector.encoder
    original = type(enc).build_2d_sincos_position_embedding
    dims = (enc.hidden_dim, enc.pe_temperature)
    require(torch.equal(row_first(20,20,*dims), original(20,20,*dims)), 'Square convention drift')
    # The table is a plain CPU attribute. Changing only the dynamic function
    # would leave evaluation on the old cached table.
    old = original(48,27,*dims)
    new = row_first(48,27,*dims)
    require(torch.equal(old, enc.pos_embed2) and not torch.equal(old,new), 'Unexpected old table')
    grid = new.view(27,48,256)
    require(torch.equal(grid[:,:,:128],grid[:,:1,:128].expand(-1,48,-1)) and
            torch.equal(grid[:,:,128:],grid[:1,:,128:].expand(27,-1,-1)) and
            not torch.equal(grid[0,0],grid[0,1]) and not torch.equal(grid[0,0],grid[1,0]),
            'Position token adjacency mismatch')
    if corrected:
        enc.build_2d_sincos_position_embedding = row_first
        enc.pos_embed2 = new
    require(torch.equal(enc.pos_embed2,enc.build_2d_sincos_position_embedding(48,27,*dims)),
            'Static and dynamic position tables differ')
    return enc


def evaluate(dest, tag, net, data, ref):
    enc = position(net, corrected=tag == 'A')
    observed = dict(batches=0, images=0, shape=[27,48], square_equal=True, static_dynamic_equal=True)

    def hook(module, args, kwargs):
        tokens, pos = args[0], kwargs['pos_embed']
        require(tuple(tokens.shape[1:]) == (1296,256) and tuple(pos.shape) == (1,1296,256)
                and tokens.dtype == pos.dtype == torch.float32, 'Wrong P5 geometry or precision')
        if not observed['batches']:
            require(torch.equal(pos.cpu(),enc.pos_embed2), 'Encoder used an unexpected table')
        observed['batches'] += 1
        observed['images'] += len(tokens)

    handle = enc.encoder[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        info = tv.infer(dest, tag, net, data, False, ref['scores'], ref['geometry'])
    finally:
        handle.remove()
    require((observed['batches'],observed['images']) == (84,667), 'Missing P5 calls')
    require(info['scores']['pred'] == 66700, 'Prediction count')
    info['position'] = dict(**observed, corrected=tag == 'A')
    dump(dest/(tag+'.json'),info)
    return info


def run(dest):
    initialize()
    require(v.sha(REFERENCE) == COMPARISON, 'G01 view reference changed')
    ref = read(REFERENCE)['views']['native']
    require(ref['snapshot']['sha256'] == NATIVE and ref['batch'] == BATCH and
            (ref['height'],ref['width']) == HW and not ref['flip'], 'Different G25-A native view')
    data = loader()
    path, digest = checkpoint()
    code = {k:v.sha(v.HERE/k) for k in ('g31_view.py','t12_views.py','v2_entry.py','v2_batches.py',
                                       'v2_run.py','v2_validate.py','dual_validate.py','v2_metrics.py')}
    plan = dict(start=now(), fold=0, train=False, test=False, submitted=False, seed=42, batch=BATCH,
                precision='FP32', tf32=False, shape=list(HW), weights=str(path), sha256=digest,
                v2=v.INPUT_HASH, raw=v.SOURCE_HASH, reference=COMPARISON, expected_native=NATIVE,
                code=code, encoder=v.sha(v.VENDOR/'src/zoo/dfine/hybrid_encoder.py'),
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                control='P5 (t // 27, t % 27)', A='P5 (t // 48, t % 48)')
    dump(dest/'plan.json', plan)
    net = build()
    control = evaluate(dest, 'control', net, data, ref)
    require(control['scores'] == ref['scores'] and control['snapshot']['sha256'] == NATIVE,
            'G25-A native reference did not reproduce exactly')
    changed = evaluate(dest, 'A', net, data, ref)
    require(changed['snapshot']['sha256'] != NATIVE, 'Position change had no effect')
    require(v.sha(path) == digest and all(v.sha(v.HERE/k) == h for k,h in code.items()), 'Inputs changed')
    out = dict(plan=plan, arms=dict(control=control,A=changed), exact_replay=True, finished=now())
    dump(dest/'summary.json', out)
    event(dest,'complete',sha256=v.sha(dest/'summary.json'))


if __name__ == '__main__':
    os.umask(0o077)
    require(len(sys.argv) == 2,'Expected a new G31-A output directory')
    folder = Path(sys.argv[1]).resolve()
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(not any(folder.iterdir()),'Output directory must be empty')
        try:
            event(folder,'checking',pid=os.getpid())
            run(folder)
        except BaseException as exc:
            event(folder,'failed',error=repr(exc))
            raise
