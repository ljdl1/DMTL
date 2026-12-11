from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn import PLUGIN_LAYERS, ConvModule, normal_init
from mmcv.cnn.bricks.transformer import build_positional_encoding
from mmcv.runner import BaseModule

from mmdet.core.anchor import MlvlPointGenerator


@PLUGIN_LAYERS.register_module()
class MlvlDetPixelDecoder(BaseModule):
    """Encode P3..P5 with shared encoder; fuse to enhance P2.

    Inputs
    ------
    encoder:
        The shared deformable-attn encoder (DetrTransformerEncoder).
    neck_feats:
        List[Tensor] in order [P2, P3, P4, P5], each (B, C=feat_channels, Hi, Wi).

    Outputs
    -------
    out_feats:
        List[Tensor] in order [P2, P3, P4, P5], all with C=feat_channels.
    """

    def __init__(
        self,
        num_encoder_levels: int = 3,
        strides=(8, 16, 32, 64),
        feat_channels: int = 256,
        norm_cfg=dict(type='GN', num_groups=32),
        act_cfg=dict(type='ReLU'),
        positional_encoding=dict(type='SinePositionalEncoding', num_feats=128, normalize=True),
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.strides = list(strides)
        self.num_encoder_levels = int(num_encoder_levels)
        self.feat_channels = int(feat_channels)
        self.postional_encoding = build_positional_encoding(positional_encoding)
        self.level_encoding = nn.Embedding(self.num_encoder_levels, self.feat_channels)
        self.point_generator = MlvlPointGenerator(self.strides)

        # One-step top-down fusion to get enhanced P2 (stride 8)
        # P2 <- P2 + upsample(P3_encoded)
        self.p2_fuse = ConvModule(
            self.feat_channels,
            self.feat_channels,
            kernel_size=3,
            padding=1,
            bias=(norm_cfg is None),
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

    def init_weights(self):
        normal_init(self.level_encoding, mean=0, std=1)
        self.p2_fuse.init_weights()

    def forward(self, encoder, neck_feats: List[torch.Tensor]) -> List[torch.Tensor]:
        assert isinstance(neck_feats, (list, tuple))
        num_input_levels = len(neck_feats)
        assert num_input_levels >= self.num_encoder_levels

        batch_size = neck_feats[0].shape[0]
        encoder_input_list = []
        padding_mask_list = []
        level_positional_encoding_list = []
        spatial_shapes = []
        reference_points_list = []

        # Encode from low resolution to higher resolution: P5 -> P4 -> P3
        for i in range(self.num_encoder_levels):
            level_idx = num_input_levels - i - 1
            feat = neck_feats[level_idx]
            h, w = feat.shape[-2:]

            # no padding
            padding_mask = feat.new_zeros((batch_size, h, w), dtype=torch.bool)
            pos_embed = self.postional_encoding(padding_mask)
            level_embed = self.level_encoding.weight[i]
            level_pos_embed = level_embed.view(1, -1, 1, 1) + pos_embed

            # reference points normalized by image scale in feature coords
            reference_points = self.point_generator.single_level_grid_priors(
                (h, w), level_idx, device=feat.device
            )
            factor = feat.new_tensor([[w, h]]) * self.strides[level_idx]
            reference_points = reference_points / factor

            encoder_input_list.append(feat.flatten(2).permute(2, 0, 1))
            padding_mask_list.append(padding_mask.flatten(1))
            level_positional_encoding_list.append(level_pos_embed.flatten(2).permute(2, 0, 1))
            spatial_shapes.append((h, w))
            reference_points_list.append(reference_points)

        padding_masks = torch.cat(padding_mask_list, dim=1)
        encoder_inputs = torch.cat(encoder_input_list, dim=0)
        level_positional_encodings = torch.cat(level_positional_encoding_list, dim=0)

        device = encoder_inputs.device
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=device)
        level_start_index = torch.cat(
            (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
        )
        reference_points = torch.cat(reference_points_list, dim=0)
        reference_points = reference_points[None, :, None].repeat(batch_size, 1, self.num_encoder_levels, 1)
        valid_radios = reference_points.new_ones((batch_size, self.num_encoder_levels, 2))

        memory = encoder(
            query=encoder_inputs,
            key=None,
            value=None,
            query_pos=level_positional_encodings,
            key_pos=None,
            attn_masks=None,
            key_padding_mask=None,
            query_key_padding_mask=padding_masks,
            spatial_shapes=spatial_shapes,
            reference_points=reference_points,
            level_start_index=level_start_index,
            valid_radios=valid_radios,
        )
        memory = memory.permute(1, 2, 0)  # (B, C, total_tokens)

        num_query_per_level = [int(h * w) for (h, w) in spatial_shapes.tolist()]
        outs = torch.split(memory, num_query_per_level, dim=-1)

        # outs order: [P5, P4, P3] (low->high)
        encoded = [
            x.reshape(batch_size, -1, spatial_shapes[i][0], spatial_shapes[i][1])
            for i, x in enumerate(outs)
        ]

        # Reorder to [P3, P4, P5]
        p5, p4, p3 = encoded[0], encoded[1], encoded[2]
        # Residual keep local details
        p3 = p3 + neck_feats[1]
        p4 = p4 + neck_feats[2]
        p5 = p5 + neck_feats[3]

        # Enhance P2 using encoded P3
        p2 = neck_feats[0] + F.interpolate(p3, size=neck_feats[0].shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.p2_fuse(p2)

        return [p2, p3, p4, p5]
