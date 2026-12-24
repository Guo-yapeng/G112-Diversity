"""G28: official DEIMv2-L COCO detector with masked IR and depth residuals."""
from __future__ import annotations

import hashlib
import io
import sys
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from types import ModuleType

import torch
import torch.nn.functional as F
import yaml
from torch import nn


COCO_SHA256 = "c0d0f45fa62b785126db5b40f5530866fecaab2d340cea812d2ba5f0f5646163"
NUM_CLASSES = 12
STRIDES = (8, 16, 32)


def _official(root):
    # Keep this registry separate from D-FINE, bypassing the vendored CLI,
    # dataset loaders and unrelated backbone imports.
    name = "_g28_deimv2"
    engine = root / "engine"
    if name in sys.modules and sys.modules[name].__path__ != [str(engine)]:
        raise RuntimeError("A different DEIMv2 source tree is already loaded")
    for part in ("", "core", "misc", "data", "backbone", "deim"):
        key = name + ("." + part if part else "")
        if key not in sys.modules:
            package = ModuleType(key)
            package.__path__ = [str(engine / part)]
            sys.modules[key] = package

    def module(path):
        return import_module(name + "." + path)

    module("core").register = module("core.workspace").register
    # dist_utils imports DataLoader for its own (unused) loader builder.
    module("data").DataLoader = torch.utils.data.DataLoader
    return module


def _load_coco(detector, checkpoint):
    data = checkpoint.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if checkpoint.suffix == ".safetensors":
        if sha != COCO_SHA256:
            raise ValueError(f"Unexpected DEIMv2-L COCO safetensors SHA256 {sha}")
        from safetensors.torch import load

        source = load(data)
    elif checkpoint.suffix in {".pth", ".pt"}:
        source = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if isinstance(source.get("ema"), dict):
            source = source["ema"]["module"]
        else:
            source = source.get("model", source)
    else:
        raise ValueError("Expected official .safetensors or .pth weights")
    # The official safetensors export stores one copy of each tied scalar.
    aliases = {}
    for scalar in ("up", "reg_scale"):
        a, b = "decoder." + scalar, "decoder.decoder." + scalar
        if b not in source:
            a, b = b, a
        if a not in source:
            source[a] = source[b]
            aliases[a] = b
        if not torch.equal(source[a], source[b]):
            raise ValueError(f"Inconsistent shared parameter {a}")

    state = detector.state_dict()
    geometry = {"decoder.anchors", "decoder.valid_mask"}
    heads = {k for k in state if k.startswith((
        "decoder.enc_score_head.", "decoder.dec_score_head.", "decoder.denoising_class_embed."
    ))}
    if (set(source) ^ set(state)) - geometry:
        raise ValueError(f"Unexpected COCO state keys {sorted(set(source) ^ set(state))}")
    loaded = 0
    for key, target in state.items():
        if key in geometry:
            continue  # Recreated for the new rectangle by the official decoder.
        src = source[key]
        if key in heads:
            rows = 81 if "denoising" in key else 80
            if src.shape != (rows, *target.shape[1:]) or target.size(0) != rows - 80 + NUM_CLASSES:
                raise ValueError(f"Unexpected label dimensions for {key}")
            continue
        if src.shape != target.shape:
            raise ValueError(f"Shape mismatch {key}: {src.shape} vs {target.shape}")
        state[key] = src
        loaded += 1
    detector.load_state_dict(state, strict=True)
    return dict(sha256=sha, loaded_tensors=loaded, shared_aliases=aliases,
                new_class_tensors=sorted(heads), rebuilt_buffers=sorted(geometry),
                eval_anchors=detector.decoder.anchors.size(1))


def _down(cin, cout, stride=2):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


class MaskedPyramid(nn.Module):
    """Use RGB context to gate the contribution of one sensor at each scale."""

    def __init__(self, channels):
        super().__init__()
        widths = (32, 48, 64)
        self.stages = nn.ModuleList([
            nn.Sequential(_down(2, 16, 4), _down(16, widths[0])),
            _down(widths[0], widths[1]), _down(widths[1], widths[2])
        ])
        self.gates = nn.ModuleList(nn.Conv2d(c + w + 1, 1, 1) for c, w in zip(channels, widths))
        self.residuals = nn.ModuleList(nn.Conv2d(w, c, 1, bias=False) for c, w in zip(channels, widths))
        for layer in self.residuals:
            nn.init.zeros_(layer.weight)

    def forward(self, value, valid, rgb):
        x = torch.cat(((value * 2 - 1) * valid, valid), dim=1)
        result = []
        for stride, stage, gate, project, ref in zip(STRIDES, self.stages, self.gates, self.residuals, rgb):
            x = stage(x)
            coverage = F.avg_pool2d(valid, stride).to(ref.dtype)
            gain = gate(torch.cat((ref, x, coverage), dim=1)).sigmoid() * coverage
            result.append(project(x) * gain)
        return result


class G28(nn.Module):
    def __init__(self, detector, channels, hw):
        super().__init__()
        self.detector = detector
        self.hw = tuple(hw)
        self.ir = MaskedPyramid(channels)
        self.depth = MaskedPyramid(channels)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def backbone_parameters(self):
        return self.detector.backbone.dinov3.parameters()

    def _rgb(self, x):
        if any(n % 32 for n in x.shape[-2:]) or (not self.training and x.shape[-2:] != self.hw):
            raise ValueError(f"Input {tuple(x.shape[-2:])} incompatible with eval size {self.hw}")
        return (x[:, :3].float().contiguous() - self.mean) / self.std

    def rgb_only(self, x, targets=None):
        return self.detector(self._rgb(x), targets)

    def forward(self, x, targets=None):
        if x.ndim != 4 or x.size(1) != 7:
            raise ValueError("Expected BCHW [R,G,B,IR,depth,ir_valid,depth_valid]")
        rgb = self.detector.backbone(self._rgb(x))
        ir = self.ir(x[:, 3:4], x[:, 5:6], rgb)
        depth = self.depth(x[:, 4:5], x[:, 6:7], rgb)
        fused = [a + b + c for a, b, c in zip(rgb, ir, depth)]
        return self.detector.decoder(self.detector.encoder(fused), targets)


def build(root: Path, checkpoint: Path, hw=(864, 1536)):
    root = Path(root).resolve()
    if len(hw) != 2 or any(n <= 0 or n % 32 for n in hw):
        raise ValueError("Height and width must be positive multiples of 32")
    module = _official(root)
    base = yaml.safe_load((root / "configs/base/deimv2.yml").read_text(encoding="utf8"))
    config = "configs/deimv2/deimv2_dinov3_l_coco.yml"
    large = yaml.safe_load((root / config).read_text(encoding="utf8"))
    enc = {**base["HybridEncoder"], **large["HybridEncoder"]}
    dec = {**base["DEIMTransformer"], **large["DEIMTransformer"]}
    # The detector checkpoint contains all backbone weights. Skip the vendor's
    # separate bare DINO checkpoint loader and its scratch initialization notice.
    opts = {**large["DINOv3STAs"], "weights_path": None}
    with redirect_stdout(io.StringIO()):
        backbone = module("backbone.dinov3_adapter").DINOv3STAs(**opts)
    encoder = module("deim.hybrid_encoder").HybridEncoder(**enc, eval_spatial_size=list(hw))
    decoder = module("deim.deim_decoder").DEIMTransformer(
        **dec, num_classes=NUM_CLASSES, eval_spatial_size=list(hw))
    detector = module("deim.deim").DEIM(backbone, encoder, decoder)
    proof = _load_coco(detector, Path(checkpoint))
    net = G28(detector, enc["in_channels"], hw)

    criterion_cfg = dict(base["DEIMCriterion"])
    matcher_cfg = {**criterion_cfg.pop("matcher"), **large["DEIMCriterion"]["matcher"]}
    if matcher_cfg.pop("type") != "HungarianMatcher":
        raise ValueError("Unexpected matcher type")
    matcher = module("deim.matcher").HungarianMatcher(**matcher_cfg, use_focal_loss=base["use_focal_loss"])
    criterion = module("deim.deim_criterion").DEIMCriterion(
        matcher=matcher, num_classes=NUM_CLASSES, **criterion_cfg)
    proof.update(config=config, hw=list(hw), num_classes=NUM_CLASSES, backbone=opts["name"],
                 matcher=matcher_cfg, loss=criterion_cfg, fusion="zero residuals gated at strides 8/16/32",
                 trainable_params=sum(p.numel() for p in net.parameters() if p.requires_grad),
                 dinov3_params=sum(p.numel() for p in net.backbone_parameters()))
    return net, criterion, proof


def _fp32(value):
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {k: _fp32(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_fp32(v) for v in value)
    return value


def loss(criterion, output, targets, epoch):
    """Run assignment and all weighted main/auxiliary/denoising losses in FP32."""
    with torch.autocast(device_type=output["pred_logits"].device.type, enabled=False):
        terms = criterion(_fp32(output), _fp32(targets), epoch=epoch)
        return sum(terms.values())
