from __future__ import annotations

import copy
from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn import Conv2d, build_plugin_layer, caffe2_xavier_init
from mmseg.models.builder import HEADS, build_loss


@HEADS.register_module()
class LitePixelSegHead(nn.Module):
    """Lightweight semantic segmentation head based on pixel decoder."""

    def __init__(
        self,
        in_channels: Sequence[int],
        feat_channels: int,
        out_channels: int,
        num_classes: int = 5,
        scheme: int = 2,
        pixel_decoder: Dict | None = None,
        ignore_index: int = 255,
        loss_decode: Dict = dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        align_corners: bool = False,
        init_cfg=None,
        **kwargs,
    ):
        super().__init__()

        if pixel_decoder is None:
            raise ValueError('LitePixelSegHead requires `pixel_decoder` config.')

        # Keep attributes used by this repo's MTL inference code.
        self.scheme = scheme
        self.num_classes = num_classes
        self.align_corners = align_corners
        self.ignore_index = ignore_index

        # Build pixel decoder (plugin layer in this repo).
        pd_cfg = copy.deepcopy(pixel_decoder)
        # Robustness: some configs may pass `stride` by mistake.
        if 'stride' in pd_cfg and 'strides' not in pd_cfg:
            pd_cfg['strides'] = pd_cfg.pop('stride')
        pd_cfg.update(in_channels=list(in_channels), feat_channels=feat_channels, out_channels=out_channels)
        self.pixel_decoder = build_plugin_layer(pd_cfg)[1]

        # Very light classifier. We classify from mask_feature (high-res fused feature).
        self.cls_seg = Conv2d(out_channels, num_classes, kernel_size=1, stride=1, padding=0)

        self.loss_decode = build_loss(loss_decode)

    def init_weights(self):
        # Follow Mask2FormerHead init style.
        self.pixel_decoder.init_weights()
        caffe2_xavier_init(self.cls_seg, bias=0)

    def forward(self, encoder, neck_feats, backbone_feats, img_metas=None):
        # Pixel decoder returns:
        #   mask_feature: (B, out_channels, H, W)  (high-res fused)
        #   multi_scale_features: list of (B, feat_channels, h_i, w_i)
        mask_feature, _ = self.pixel_decoder(encoder, neck_feats, backbone_feats)
        seg_logit = self.cls_seg(mask_feature)
        return seg_logit

    def _loss(self, seg_logit: torch.Tensor, seg_label: torch.Tensor) -> Dict[str, torch.Tensor]:
        # seg_label from mmseg pipeline is typically (B,1,H,W)
        if seg_label.dim() == 4 and seg_label.size(1) == 1:
            seg_label = seg_label.squeeze(1)

        if seg_logit.shape[-2:] != seg_label.shape[-2:]:
            seg_logit = F.interpolate(
                seg_logit,
                size=seg_label.shape[-2:],
                mode='bilinear',
                align_corners=self.align_corners,
            )
        loss = self.loss_decode(seg_logit, seg_label, ignore_index=self.ignore_index)
        return {'loss_seg': loss}

    # ---- Interfaces expected by models.multi.MTL ----
    def forward_train(self, neck_feats, backbone_feats, img_metas, gt_semantic_seg, shared_encoder):
        seg_logit = self.forward(shared_encoder, neck_feats, backbone_feats, img_metas)
        return self._loss(seg_logit, gt_semantic_seg)

    def forward_test(self, neck_feats, backbone_feats, img_metas, shared_encoder):
        return self.forward(shared_encoder, neck_feats, backbone_feats, img_metas)
