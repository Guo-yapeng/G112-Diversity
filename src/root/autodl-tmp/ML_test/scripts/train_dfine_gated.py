"""Compare shared and modality-specific gates on paired D-FINE-L training runs."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (32, 48, 64)


class AuxiliaryPyramid(nn.Module):
    """Encode one sensor and its validity mask at RGB feature strides 8, 16, 32."""

    def __init__(self):
        super().__init__()
        channels = (2, 16, 24, *WIDTHS)
        self.stages = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
                          nn.GroupNorm(8, b), nn.SiLU())
            for a, b in zip(channels, channels[1:])
        )

    def forward(self, value, valid):
        x = torch.cat((value * valid, valid), dim=1)
        outputs = []
        for level, stage in enumerate(self.stages):
            x = stage(x)
            if level >= 2:
                outputs.append(x)
        return outputs


class SensorFusion(nn.Module):
    def __init__(self, rgb_width, aux_width):
        super().__init__()
        self.ir_residual = nn.Conv2d(aux_width, rgb_width, 1, bias=False)
        self.depth_residual = nn.Conv2d(aux_width, rgb_width, 1, bias=False)
        # Small nonzero residuals preserve the RGB initialization and pass gradients.
        nn.init.normal_(self.ir_residual.weight, std=0.001)
        nn.init.normal_(self.depth_residual.weight, std=0.001)
        self.gates = nn.Conv2d(rgb_width + 2 * aux_width + 2, 2, 1)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)

    def forward(self, rgb, ir, depth, masks, variant):
        coverage = F.adaptive_avg_pool2d(masks, rgb.shape[-2:])
        logits = self.gates(torch.cat((rgb, ir, depth, coverage), dim=1))
        if variant == "shared":
            logits = logits.mean(dim=1, keepdim=True)
        weights = coverage * logits.sigmoid()
        return (rgb + weights[:, :1] * self.ir_residual(ir)
                + weights[:, 1:] * self.depth_residual(depth))


class GatedDFine(nn.Module):
    def __init__(self, detector, variant):
        super().__init__()
        self.detector = detector
        self.variant = variant
        self.ir = AuxiliaryPyramid()
        self.depth = AuxiliaryPyramid()
        widths = [detector.backbone._out_channels[i] for i in detector.backbone.return_idx]
        if len(widths) != len(WIDTHS):
            raise ValueError(f"Expected P3/P4/P5 backbone outputs, got {widths}")
        self.fusion = nn.ModuleList(SensorFusion(rgb, aux) for rgb, aux in zip(widths, WIDTHS))

    def forward(self, image, targets=None):
        rgb = self.detector.backbone(image[:, :3])
        # Cache channels are RGB, IR, depth, depth-valid, IR-valid.
        ir = self.ir(image[:, 3:4], image[:, 6:7])
        depth = self.depth(image[:, 4:5], image[:, 5:6])
        masks = image[:, [6, 5]]
        features = [layer(r, i, d, masks, self.variant)
                    for layer, r, i, d in zip(self.fusion, rgb, ir, depth)]
        return self.detector.decoder(self.detector.encoder(features), targets)


def project_trainer():
    # Some AI Studio snapshots keep the original training helpers in run bundles.
    for helper in ("probe_training.py", "ablation_data.py", "smoke_a.py"):
        if not any((Path(folder) / helper).is_file() for folder in sys.path):
            matches = sorted((ROOT / "runs").rglob(helper), key=lambda p: (len(p.parts), str(p)))
            if matches:
                sys.path.append(str(matches[0].parent))
    large = ROOT / "runs/localization_followup"
    if (large / "train_dfine_large.py").is_file():
        sys.path.append(str(large))
        import train_dfine_large as trainer
    else:
        import train_dfine_short as trainer
    return trainer


def fold_names(folder, split):
    names = (folder / (split + ".txt")).read_text(encoding="utf-8-sig").splitlines()
    names = [name.strip() for name in names if name.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Invalid {split} split in {folder}")
    return names


def atomic_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def rng_state():
    name, values, index, cached, gaussian = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, values.tolist(), index, cached, gaussian),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    name, values, *tail = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), *tail))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def resume_identity(args, train, val, labels):
    digest = hashlib.sha256()
    for name in train + val:
        digest.update(hashlib.sha256((labels / Path(name).with_suffix(".txt")).read_bytes()).digest())
    return dict(train=train, val=val, labels_sha256=digest.hexdigest(), size=list(args.size),
                variant=args.variant, batch=args.batch, lr=args.lr, smoke=args.smoke,
                freeze_epochs=min(3, args.epochs - 1),
                pretrained_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())


def save_best(trainer, path, epoch, best, settings, ema):
    trainer.save_checkpoint(path, dict(epoch=epoch, score=best, config=settings, model=ema.ema.state_dict()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=Path)
    parser.add_argument("--variant", choices=("legacy", "shared", "split", "roi"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Offline D-FINE-L obj2coco weights")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", nargs=2, type=int, metavar=("H", "W"), default=(576, 1024))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--smoke", action="store_true", help="One optimizer step and two validation images")
    parser.add_argument("--resume-enabled", action="store_true",
                        help="Save full epoch checkpoints and resume from --out/last.pt")
    args = parser.parse_args()
    if min(args.size) < 160 or any(value % 32 for value in args.size):
        parser.error("Use height and width divisible by 32, each at least 160")
    if args.batch < 2 or args.epochs < 1 or args.lr <= 0:
        parser.error("Batch must be at least two, epochs and learning rate must be positive")
    train = fold_names(args.fold, "train")
    val = fold_names(args.fold, "val")
    if set(train).intersection(val):
        raise ValueError("Image names overlap between train and val")
    if args.smoke:
        sampler = random.Random(42)
        train = sampler.sample(train, min(args.batch, len(train)))
        val = sampler.sample(val, min(2, len(val)))
        args.epochs = 1
    args.out.mkdir(parents=True, exist_ok=True)
    labels = ROOT / "datasets/train/labels"
    last = args.out / "last.pt"
    best_path = args.out / "best.pt"
    if args.resume_enabled:
        lock = (args.out / "resume.lock").open("a+b")
        if sys.platform == "win32":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = resume_identity(args, train, val, labels)
        manifest = args.out / "resume_config.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != identity:
                raise ValueError("Fold, labels, initialization or training settings differ from this run")
        elif any((args.out / name).exists() for name in ("config.json", "history.json", "best.pt", "last.pt")):
            raise ValueError("Existing run has no resume identity")
        else:
            atomic_json(manifest, identity)
        if not last.exists() and (best_path.exists() or (args.out / "history.json").exists()):
            raise FileNotFoundError(f"Missing checkpoint for the existing run: {last}")
        random.seed(42)
        np.random.seed(42)
    elif any(args.out.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {args.out}")

    trainer = project_trainer()
    trainer.cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    config_file = trainer.VENDOR / "configs/dfine/objects365/dfine_hgnetv2_l_obj2coco.yml"
    cfg = trainer.YAMLConfig(str(config_file), num_classes=12, remap_mscoco_category=False,
                             eval_spatial_size=list(args.size), HGNetv2={"pretrained": False, "freeze_at": -1})
    detector = cfg.model
    trainer.load_pretraining(detector, args.checkpoint)
    # Same-length cached anchors can still represent a different aspect ratio.
    with torch.no_grad():
        anchors, valid = detector.decoder._generate_anchors()
        detector.decoder.anchors.copy_(anchors)
        detector.decoder.valid_mask.copy_(valid)
    if args.variant in ("legacy", "roi"):
        model = trainer.MultimodalDFine(detector)
        if args.variant == "roi":
            from dfine_roi_060 import RoICriterion, RoIDFine
            model = RoIDFine(model)
    else:
        model = GatedDFine(detector, args.variant)
    model.cuda()
    criterion, postprocess = cfg.criterion.cuda(), cfg.postprocessor.cuda()
    if args.variant == "roi":
        criterion = RoICriterion(criterion)
    optimizer = torch.optim.AdamW(
        [{"params": model.detector.backbone.parameters(), "lr": args.lr / 10},
         {"params": [param for name, param in model.named_parameters()
                     if not name.startswith("detector.backbone.")]}],
        lr=args.lr, weight_decay=0.000125)
    ema = trainer.ModelEMA(model)
    validation = trainer.FoldImages(val, tuple(args.size))
    from score_grouped_060 import ground_truth, load_predictions, score
    with redirect_stdout(io.StringIO()):
        gt = ground_truth(val, ROOT)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if not args.resume_enabled:
        settings.pop("resume_enabled")
    settings.update(seed=42, train_images=len(train), val_images=len(val))
    history, best, best_epoch = [], -1.0, 0
    if args.resume_enabled and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state.get("version") != 1 or state["identity"] != identity:
            raise ValueError("Incompatible last.pt")
        history = state["history"]
        completed = state["epoch"]
        if completed > args.epochs or [row["epoch"] for row in history] != list(range(1, completed + 1)):
            raise ValueError("Checkpoint history does not match requested epoch range")
        best, best_epoch = state["best_score"], state["best_epoch"]
        if not args.smoke:
            winner = max(history, key=lambda row: row["mAP50_95"])
            if (winner["epoch"], winner["mAP50_95"]) != (best_epoch, best):
                raise ValueError("Checkpoint best epoch differs from its validation history")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema.ema.load_state_dict(state["ema"])
        ema.updates = state["ema_updates"]
        if ema.updates != completed * math.ceil(len(train) / args.batch):
            raise ValueError("Checkpoint EMA update count differs from completed training steps")
        criterion.load_state_dict(state["criterion"])
        postprocess.load_state_dict(state["postprocess"])
        restore_rng(state["rng"])
        del state
        # last.pt is committed before best.pt, so a newly won epoch can repair an interrupted write.
        if best_epoch == completed:
            save_best(trainer, best_path, best_epoch, best, settings, ema)
        elif not args.smoke:
            saved_best = torch.load(best_path, map_location="cpu", weights_only=True)
            if saved_best["epoch"] != best_epoch or saved_best["score"] != best:
                raise ValueError("best.pt does not match last.pt")
            del saved_best
        atomic_json(args.out / "history.json", history)
        print(f"RESUMED epoch={completed} best_epoch={best_epoch} ema_updates={ema.updates}", flush=True)
    atomic_json(args.out / "config.json", settings)
    if len(history) < args.epochs:
        data = trainer.FoldImages(train, tuple(args.size), labels)
    for epoch in range(len(history) + 1, args.epochs + 1):
        loss = trainer.train_epoch(model, criterion, optimizer, ema, data, epoch, args)
        # The project exporter uses normalized (1, 1) output sizes. Direct resizing
        # keeps cx,cy,w,h normalized for any input aspect ratio; no padding to undo.
        trainer.export(ema.ema.eval(), postprocess, validation, args.out / "clean", args.batch)
        with redirect_stdout(io.StringIO()):
            metrics = score(gt, load_predictions(gt, args.out / "clean"), list(gt.imgs))
        row = dict(epoch=epoch, loss=loss, mAP50_95=metrics["map"], mAP50=metrics["ap50"],
                   AP75=metrics["ap75"], AP90=metrics["ap90"])
        if args.smoke:
            row["purpose"] = "pipeline verification only"
            if args.variant == "legacy":
                # The original adapter zero-initializes its residual projection.
                tracked = {"residual": model.adapters[0].residual}
            elif args.variant == "roi":
                tracked = {"roi_delta": model.roi.delta}
            else:
                tracked = {"ir_stem": model.ir.stages[0][0], "depth_stem": model.depth.stages[0][0],
                           "gate": model.fusion[0].gates}
            for key, module in tracked.items():
                norm = module.weight.grad.detach().norm()
                if not (torch.isfinite(norm) and norm > 0):
                    raise FloatingPointError(f"Invalid {key} gradient: {norm.item()}")
                row[key + "_grad"] = norm.item()
        elif row["mAP50_95"] > best:
            best = row["mAP50_95"]
            best_epoch = epoch
        history.append(row)
        if args.resume_enabled:
            if not math.isfinite(row["mAP50_95"]):
                raise ValueError("Nonfinite validation mAP")
            trainer.save_checkpoint(last, dict(version=1, epoch=epoch, config=settings, identity=identity,
                                    history=history, best_epoch=best_epoch, best_score=best,
                                    model=model.state_dict(), ema=ema.ema.state_dict(), ema_updates=ema.updates,
                                    optimizer=optimizer.state_dict(), criterion=criterion.state_dict(),
                                    postprocess=postprocess.state_dict(), rng=rng_state()))
        if epoch == best_epoch:
            save_best(trainer, best_path, epoch, best, settings, ema)
        atomic_json(args.out / "history.json", history)
        print(json.dumps(row), flush=True)
    if not args.smoke:
        state = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
        ema.ema.load_state_dict(state["model"])
        trainer.export(ema.ema.eval(), postprocess, validation, args.out / "best_clean", args.batch)


if __name__ == "__main__":
    main()
