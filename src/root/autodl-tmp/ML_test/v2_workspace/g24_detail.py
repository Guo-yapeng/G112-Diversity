"""Isolated G24 prototype. The input contract is the internal GatedDFine order."""
import torch
from torch import nn
from torch.nn import functional as F


class DetailBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Conv2d(4 * (128 + 24 + 24), 64, 1, bias=False)
        self.project = nn.Conv2d(64, 512, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, rgb, ir, depth, masks):
        ir_valid, depth_valid = F.avg_pool2d(masks, 4, 4).chunk(2, dim=1)
        fine = torch.cat((rgb, ir * ir_valid, depth * depth_valid), dim=1)
        return self.project(F.silu(self.reduce(F.pixel_unshuffle(fine, 2))))


def auxiliary(pyramid, value, valid):
    x = torch.cat((value * valid, valid), dim=1)
    levels = []
    for index, stage in enumerate(pyramid.stages):
        x = stage(x)
        if index >= 1:
            levels.append(x)
    return levels


class DetailGatedDFine(nn.Module):
    """Wrap an already constructed split-gate L model, keeping its shared key names."""
    def __init__(self, gated):
        super().__init__()
        backbone = gated.detector.backbone
        if (gated.variant != 'split' or list(backbone.return_idx) != [1, 2, 3]
                or list(backbone._out_channels) != [128, 512, 1024, 2048]):
            raise ValueError('Expected D-FINE-L HGNetv2-B4 with split gates')
        self.detector = gated.detector
        self.ir, self.depth = gated.ir, gated.depth
        self.fusion, self.variant = gated.fusion, gated.variant
        self.detail = DetailBranch()
        # This instance now owns the source modules. Do not reuse the old wrapper.
        backbone.return_idx = [0, 1, 2, 3]

    def forward(self, image, targets=None):
        rgb = self.detector.backbone(image[:, :3])
        masks = image[:, [6, 5]]
        ir = auxiliary(self.ir, image[:, 3:4], masks[:, :1])
        depth = auxiliary(self.depth, image[:, 4:5], masks[:, 1:])
        features = [layer(rgb[i], ir[i], depth[i], masks, self.variant)
                    for i, layer in enumerate(self.fusion, 1)]
        features[0] = features[0] + self.detail(rgb[0], ir[0], depth[0], masks)
        return self.detector.decoder(self.detector.encoder(features), targets)
