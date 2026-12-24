"""G03. Offline COCO Faster R-CNN v2, validity-masked IR/depth residuals and small P2 anchors."""
import copy
import torch
from torch import nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.anchor_utils import AnchorGenerator
from v2_entry import require,sha

H,W=864,1536
SIZES=((16,32),(64,),(128,),(256,),(512,))
# Source COCO rows, first row is background. Empty rows get independent classifier weights.
COCO=((0,),(1,),(9,),tuple(range(16,26)),(15,62),(13,),(2,),(3,),(37,),(10,),(),(),(2,4))


class SensorStem(nn.Module):
    def __init__(self,rgb):
        super().__init__()
        self.rgb=rgb
        self.aux=nn.Conv2d(4,64,7,stride=2,padding=3,bias=False)
        nn.init.zeros_(self.aux.weight)

    def forward(self,x):
        mask=x[:,5:7]
        extra=torch.cat(((x[:,3:5]-.5)*mask*4,mask),1)
        return self.rgb(x[:,:3])+self.aux(extra)


class SmallHead(nn.Module):
    def __init__(self,prior):
        super().__init__()
        self.original=prior
        self.tiny_cls=copy.deepcopy(prior.cls_logits)
        self.tiny_box=copy.deepcopy(prior.bbox_pred)

    def forward(self,levels):
        logits,boxes=[],[]
        for i,x in enumerate(levels):
            f=self.original.conv(x)
            a,b=self.original.cls_logits(f),self.original.bbox_pred(f)
            if not i:
                # TorchVision anchors are ordered by aspect ratio, then size.
                a=torch.stack([self.tiny_cls(f),a],2).flatten(1,2)
                b=torch.stack([self.tiny_box(f).unflatten(1,(3,4)),b.unflatten(1,(3,4))],2).flatten(1,3)
            logits.append(a.float())
            boxes.append(b.float())
        return logits,boxes


class Predictor(FastRCNNPredictor):
    def forward(self,x):
        a,b=super().forward(x)
        return a.float(),b.float()


@torch.no_grad()
def build(path,digest):
    require(sha(path)==digest,'Changed COCO weights')
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,num_classes=91,
             min_size=H,max_size=W,box_score_thresh=.001,box_nms_thresh=.6,box_detections_per_img=100,
             rpn_pre_nms_top_n_train=2000,rpn_post_nms_top_n_train=1500,
             rpn_pre_nms_top_n_test=1600,rpn_post_nms_top_n_test=1000)
    net.load_state_dict(state,strict=True)
    require(all(torch.equal(t,state[k]) and torch.isfinite(t).all() for k,t in net.state_dict().items()),'Weight transfer')
    net.backbone.body.conv1=SensorStem(net.backbone.body.conv1)
    rpn=net.rpn
    rpn.head=SmallHead(rpn.head)
    rpn.anchor_generator=AnchorGenerator(SIZES,((.5,1.,2.),)*5)
    require(rpn.anchor_generator.num_anchors_per_location()==[6,3,3,3,3],'P2 anchor count')
    old=net.roi_heads.box_predictor
    new=Predictor(old.cls_score.in_features,13)
    cats=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta['categories']
    used=[i for i,c in enumerate(cats) if i and c!='N/A']
    for j,source in enumerate(COCO):
        ids=list(source or used)
        for part in ('weight','bias'):
            orig=getattr(old.cls_score,part)
            out=getattr(new.cls_score,part)
            out[j].copy_(orig[ids].mean(0))
            if not source and part=='weight':
                out[j].add_(torch.randn_like(out[j])*.005)
            prev=getattr(old.bbox_pred,part).unflatten(0,(91,4))
            getattr(new.bbox_pred,part)[j*4:j*4+4].copy_(prev[ids].mean(0))
    net.roi_heads.box_predictor=new
    return Detector(net)


class Detector(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.det=net
        self.register_buffer('mean',torch.tensor(net.transform.image_mean)[None,:,None,None])
        self.register_buffer('std',torch.tensor(net.transform.image_std)[None,:,None,None])

    def train(self,mode=True):
        super().train(mode)
        if mode:
            for layer in self.modules():
                if isinstance(layer,nn.BatchNorm2d):
                    layer.eval()
        return self

    def forward(self,x,targets=None):
        require(x.shape[1:]==(7,H,W),'Expected v2 seven-channel 1536x864')
        # All v2 inputs are already aligned, normalized and divisible by 32.
        pixels=torch.cat(((x[:,:3]-self.mean)/self.std,x[:,3:]),dim=1)
        images=ImageList(pixels,[(H,W)]*len(x))
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.training):
            features=self.det.backbone(pixels)
            proposals,loss_rpn=self.det.rpn(images,features,targets)
            detections,loss_roi=self.det.roi_heads(features,proposals,images.image_sizes,targets)
        return {**loss_rpn,**loss_roi} if self.training else detections


def targets(items):
    result=[]
    for t in items:
        a=t['boxes']
        xy,half=a[:,:2],a[:,2:]/2
        box=torch.cat([xy-half,xy+half],1).clamp(0,1)*a.new_tensor([W,H,W,H])
        labels=t['labels']+1
        require(len(labels) and ((box[:,2:]-box[:,:2])>0).all() and
                ((labels>=1)&(labels<=12)).all(),'Malformed v2 box')
        result.append(dict(labels=labels.cuda(non_blocking=True),boxes=box.cuda(non_blocking=True)))
    return result


def decode(items):
    for t in items:
        box=t['boxes'].float()
        lo,hi=box[:,:2],box[:,2:]
        xywh=torch.cat([.5*(lo+hi),hi-lo],1)/box.new_tensor([W,H,W,H])
        rows=torch.cat([(t['labels']-1)[:,None],xywh,t['scores'][:,None]],1).cpu().tolist()
        require(len(rows)<=100 and all(0<=p[0]<12 and 0<p[3]<=1 and 0<p[4]<=1 and
                0<=p[5]<=1 for p in rows),'Invalid Faster R-CNN detections')
        for row in rows:
            row[0]=int(row[0])
        yield rows
