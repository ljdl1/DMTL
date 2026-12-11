from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from mmcv.runner import BaseModule
from mmcv.cnn import build_plugin_layer

from mmcls.models import GlobalAveragePooling, LinearClsHead, HEADS


@HEADS.register_module()
class FusedSlvlClsHead(LinearClsHead):
    """Backbone pooled token + shared-encoder pooled token."""

    def __init__(
        self,
        *args,
        pixel_decoder: Dict | None = None,
        fuse_norm: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if pixel_decoder is None:
            raise ValueError('FusedSlvlClsHead requires `pixel_decoder` config.')

        self.avg_pool = GlobalAveragePooling()
        self.pixel_decoder = pixel_decoder
        self._init_pixel_decoder()

        # project encoder token (C_enc) -> in_channels
        enc_c = getattr(self.pixel_decoder, 'feat_channels', None)
        if enc_c is None:
            # fall back to config value
            enc_c = int(pixel_decoder.get('feat_channels', 256))
        self.enc_proj = nn.Linear(enc_c, self.in_channels)
        self.fuse_norm = nn.LayerNorm(self.in_channels) if fuse_norm else None

    def _init_pixel_decoder(self):
        if not isinstance(self.pixel_decoder, BaseModule):
            self.pixel_decoder = build_plugin_layer(self.pixel_decoder)[1]

    def _pool_backbone(self, backbone_feature: List[torch.Tensor]) -> torch.Tensor:
        token = self.avg_pool(tuple(backbone_feature))
        if isinstance(token, (tuple, list)):
            token = token[-1]
        return token

    def _pool_shared_encoder(self, neck_feature: List[torch.Tensor], shared_encoder) -> torch.Tensor:
        # pixel_decoder returns a list of encoded feature maps (low->high resolution)
        mlvl_feats = self.pixel_decoder(shared_encoder, neck_feature)
        pooled = self.avg_pool(tuple(mlvl_feats))
        if isinstance(pooled, (tuple, list)):
            token = sum(pooled) / len(pooled)
        else:
            token = pooled
        return token

    def forward_train(self, neck_feature, backbone_feature, gt_label, shared_encoder, **kwargs):
        bb = self._pool_backbone(backbone_feature)
        enc = self._pool_shared_encoder(neck_feature, shared_encoder)
        fused = bb + self.enc_proj(enc)
        if self.fuse_norm is not None:
            fused = self.fuse_norm(fused)
        cls_score = self.fc(fused)
        losses = self.loss(cls_score, gt_label)
        return losses

    def simple_test(self, neck_feature, backbone_feature, shared_encoder, softmax=True, post_process=True):
        bb = self._pool_backbone(backbone_feature)
        enc = self._pool_shared_encoder(neck_feature, shared_encoder)
        fused = bb + self.enc_proj(enc)
        if self.fuse_norm is not None:
            fused = self.fuse_norm(fused)
        return super().simple_test(fused, softmax, post_process)
