from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.models.builder import HEADS, build_loss


def _best_gn_groups(channels: int, max_groups: int = 32) -> int:
    """Pick a valid GroupNorm groups number for given channels."""
    g = min(max_groups, channels)
    while g > 1:
        if channels % g == 0:
            return g
        g -= 1
    return 1


class DWConvGNAct(nn.Module):
    """Depthwise-separable 3x3 conv + GN + ReLU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        act: str = "relu",
    ):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(_best_gn_groups(out_ch), out_ch)
        if act == "relu":
            self.act = nn.ReLU(inplace=True)
        elif act == "silu":
            self.act = nn.SiLU(inplace=True)
        else:
            raise ValueError(f"Unsupported act={act}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.gn(x)
        x = self.act(x)
        return x


class Conv1x1GNAct(nn.Module):
    """1x1 conv + GN + ReLU."""

    def __init__(self, in_ch: int, out_ch: int, act: str = "relu"):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(_best_gn_groups(out_ch), out_ch)
        if act == "relu":
            self.act = nn.ReLU(inplace=True)
        elif act == "silu":
            self.act = nn.SiLU(inplace=True)
        else:
            raise ValueError(f"Unsupported act={act}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.conv(x)))


@HEADS.register_module()
class LiteLRASPPHead(nn.Module):
    def __init__(
        self,
        in_channels: Sequence[int],
        num_classes: int,
        low_in_index: int = 0,
        high_in_index: int = -1,
        low_channels: int = 64,
        high_channels: int = 128,
        fusion_channels: int = 128,
        dilation: int = 2,
        dropout: float = 0.1,
        ignore_index: int = 255,
        loss_decode: Dict = dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0),
        align_corners: bool = False,
        init_cfg=None,
        **kwargs,
    ):
        super().__init__()
        # keep attributes used by the repo's MTL inference
        self.align_corners = align_corners
        self.ignore_index = ignore_index
        self.num_classes = num_classes

        # indices
        self.in_channels = list(in_channels)
        self.low_in_index = low_in_index
        self.high_in_index = high_in_index

        # projections
        self.low_proj = Conv1x1GNAct(self.in_channels[self.low_in_index], low_channels)
        self.high_proj = Conv1x1GNAct(self.in_channels[self.high_in_index], high_channels)

        # LR-ASPP high branch: depthwise atrous conv + lightweight gate
        self.high_aspp = DWConvGNAct(
            high_channels,
            high_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(high_channels, high_channels, 1, bias=True),
            nn.Sigmoid(),
        )

        # fuse
        self.fuse = nn.Sequential(
            DWConvGNAct(low_channels + high_channels, fusion_channels, kernel_size=3, padding=1),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(fusion_channels, num_classes, kernel_size=1),
        )

        self.loss_decode = build_loss(loss_decode)

    def forward(self, neck_feats, backbone_feats, img_metas=None, shared_encoder=None):
        # we keep `neck_feats`/`shared_encoder` in signature for compatibility, but do not use them.
        low = backbone_feats[self.low_in_index]
        high = backbone_feats[self.high_in_index]

        low = self.low_proj(low)
        high = self.high_proj(high)
        high = self.high_aspp(high)
        high = high * self.gate(high)

        high_up = F.interpolate(
            high,
            size=low.shape[-2:],
            mode="bilinear",
            align_corners=self.align_corners,
        )
        x = torch.cat([low, high_up], dim=1)
        logits = self.fuse(x)
        return logits

    def _loss(self, seg_logit: torch.Tensor, seg_label: torch.Tensor) -> Dict[str, torch.Tensor]:
        # seg_label in this repo comes from mmseg pipeline (B,1,H,W)
        if seg_label.dim() == 4 and seg_label.size(1) == 1:
            seg_label = seg_label.squeeze(1)
        # resize logits to gt size (training crops could differ)
        if seg_logit.shape[-2:] != seg_label.shape[-2:]:
            seg_logit = F.interpolate(
                seg_logit,
                size=seg_label.shape[-2:],
                mode="bilinear",
                align_corners=self.align_corners,
            )
        loss = self.loss_decode(seg_logit, seg_label, ignore_index=self.ignore_index)
        return {"loss_seg": loss}

    def forward_train(self, neck_feats, backbone_feats, img_metas, gt_semantic_seg, shared_encoder=None):
        seg_logit = self.forward(neck_feats, backbone_feats, img_metas, shared_encoder)
        return self._loss(seg_logit, gt_semantic_seg)

    def forward_test(self, neck_feats, backbone_feats, img_metas, shared_encoder=None):
        return self.forward(neck_feats, backbone_feats, img_metas, shared_encoder)
