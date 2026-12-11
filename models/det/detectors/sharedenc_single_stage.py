"""Standalone detector that matches the multi-task model's detection branch.

Why this file exists
--------------------
Your MTL model has an extra module `shared_encoder` (Deformable-Attn encoder)
whose output is injected into a lightweight dense head via a small pixel-decoder
(e.g. `MlvlDetPixelDecoder` inside `LiteATSSHead`).

This detector lets you train that exact det pipeline with **pure MMDetection**
(training script: `tools/train_det.py` in this repo), without any multi-task
wrappers, sampling strategies, or MTL-specific dataloader formats.

It simply:
  backbone -> neck -> bbox_head (and passes `shared_encoder` into bbox_head)

The resulting checkpoint contains keys:
  backbone.*, neck.*, shared_encoder.*, bbox_head.*
which can be loaded into your MTL model with `strict=False`.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from mmcv.cnn.bricks.transformer import build_transformer_layer_sequence

from mmdet.models.builder import DETECTORS
from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.core import bbox2result


@DETECTORS.register_module()
class SharedEncSingleStageDetector(SingleStageDetector):
    """Single-stage detector + an extra shared deformable-attn encoder.

    Notes
    -----
    * `shared_encoder` is built by MMCV's transformer layer-sequence builder.
    * During train/test, we pass it to bbox_head via kwarg `shared_encoder=...`.
      Your lite dense heads (e.g., LiteATSSHead) already accept this kwarg.
    """

    def __init__(self,
                 backbone,
                 neck,
                 shared_encoder=None,
                 bbox_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        # build standard components first
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            pretrained=pretrained,
            init_cfg=init_cfg,
        )
        self.shared_encoder = None
        if shared_encoder is not None:
            self.shared_encoder = build_transformer_layer_sequence(shared_encoder)

    def forward_train(
        self,
        img: torch.Tensor,
        img_metas: List[dict],
        gt_bboxes: List[torch.Tensor],
        gt_labels: List[torch.Tensor],
        gt_bboxes_ignore: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ):
        x = self.extract_feat(img)
        losses = self.bbox_head.forward_train(
            x,
            img_metas,
            gt_bboxes,
            gt_labels,
            gt_bboxes_ignore=gt_bboxes_ignore,
            shared_encoder=self.shared_encoder,
            **kwargs,
        )
        return losses

    def simple_test(self, img, img_metas, rescale=False, **kwargs):
        x = self.extract_feat(img)
        # Many MMDet dense heads return (bboxes, labels) per image.
        results = self.bbox_head.simple_test(
            x,
            img_metas,
            rescale=rescale,
            shared_encoder=self.shared_encoder,
            **kwargs,
        )
        # If the head already returns bbox_results, keep it.
        if len(results) > 0 and isinstance(results[0], list):
            return results
        # Otherwise convert list[(bboxes, labels)] -> bbox_results
        bbox_results = [
            bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in results
        ]
        return bbox_results
