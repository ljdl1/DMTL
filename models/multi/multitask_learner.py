import warnings
from collections import OrderedDict

import copy
import inspect

import numpy as np
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

import mmcv
from mmcv.runner import BaseModule, auto_fp16
from mmcv.cnn.bricks.transformer import (build_transformer_layer_sequence,
                                         MultiScaleDeformableAttention)
from mmcv.cnn import MODELS

from mmcls.models.utils.augment import Augments
from mmdet.core import bbox2result
from mmseg.core import add_prefix
from mmseg.ops import resize

from mmdet.core.visualization import color_val_matplotlib

from mtl.model.build import build_backbone, build_neck, build_head
from mtl.distill.losses import kd_kl_div_logits, kd_kl_div_seg, feature_mse, feature_cosine


supported_tasks = ('cls', 'det', 'seg')


@MODELS.register_module()
class MTL(BaseModule):
    PALETTE = None
    def __init__(self,
                 backbone,
                 neck,
                 shared_encoder,
                 cls_head=None,
                 bbox_head=None,
                 seg_head=None,
                 distill=None,
                 task_weight=None,
                 train_cfg=None,
                 test_cfg=None,
                 init_cfg=None):
        super(MTL, self).__init__(init_cfg)
        self.backbone = build_backbone(backbone)
        self.neck = build_neck(neck)
        self.shared_encoder = build_transformer_layer_sequence(shared_encoder)

        self.task_weight = dict(cls=1, det=1, seg=1)
        if task_weight is not None:
            assert isinstance(task_weight, dict)
            self.task_weight.update(task_weight)

        # ------------------------------------------------------------
        # Task weighting controls
        # NOTE:
        #  - "Dynamic task weight" is implemented by Hook updating self.task_weight.
        #  - Whether the model actually applies task_weight is controlled by
        #    self.use_task_weight (can be toggled by Hook via config).
        #  - "Task uncertainty" uses Kendall-style homoscedastic uncertainty.
        #    The parameters are created unconditionally so you can enable/disable
        #    uncertainty weighting purely via hook parameters.
        # ------------------------------------------------------------
        self.use_task_weight = True
        self.use_uncertainty_weight = False
        self.task_map = {t: i for i, t in enumerate(supported_tasks)}
        # log(sigma^2) for each task (cls/det/seg)
        self.task_log_vars = nn.Parameter(torch.zeros(len(supported_tasks)), requires_grad=True)

        # ---------------- Uncertainty weighting: prior + clamp ----------------
        # We treat `task_log_vars` as a *delta* around a prior derived from
        # `task_weight`. This keeps the DS+UW run from drifting into a very
        # different weighting regime than your Baseline (e.g. seg weight blowing up).
        #
        # Effective weight used in train_step:
        #   w_i = 0.5 * exp(-(task_log_vars[i] + task_log_var_bias[i]))
        #
        # So if task_log_vars == 0, the effective w_i equals the baseline task_weight.
        prior_w = torch.tensor(
            [float(self.task_weight['cls']), float(self.task_weight['det']), float(self.task_weight['seg'])],
            dtype=torch.float32
        )
        prior_log_var = -torch.log((2.0 * prior_w).clamp(min=1e-6))
        self.register_buffer('task_log_var_bias', prior_log_var)

        # Clamp ranges on the *effective* log_var (after adding bias).
        # Tune these if needed.
        self.uncertainty_log_var_clamp = dict(
            cls=(-2.0, 1.5),   # weight in ~[0.11, 3.7]
            det=(-1.5, 0.4),   # weight in ~[0.34, 2.2]  (prevents "lazy det")
            seg=(1.2, 2.2),    # weight in ~[0.055, 0.15] (keeps seg near 0.1)
        )

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        cls_augments_cfg = train_cfg['cls'].get('augments', None)
        if cls_augments_cfg is not None:
            self.cls_augments = Augments(cls_augments_cfg)
        bbox_head.update(train_cfg=train_cfg['det'])
        bbox_head.update(test_cfg=test_cfg['det'])
        # seg_head.update(train_cfg=train_cfg['seg'])
        # seg_head.update(test_cfg=test_cfg['seg'])
        self.task_pretrain = self.train_cfg.get('task_pretrain', None)

        self.cls_head = build_head(cls_head, 'mmcls')
        self.bbox_head = build_head(bbox_head, 'mmdet')
        self.seg_head = build_head(seg_head, 'mmseg')


        # ------------------------------
        # Knowledge distillation (optional)
        # ------------------------------
        self.distill_cfg = distill
        self.distill_enabled = isinstance(distill, dict) and distill.get('enabled', True)
        if self.distill_enabled:
            self._init_distill(distill)


    def init_weights(self) -> None:
        super(MTL, self).init_weights()
        # init_weights defined in MultiScaleDeformableAttention
        for layer in self.shared_encoder.layers:
            for attn in layer.attentions:
                if isinstance(attn, MultiScaleDeformableAttention):
                    attn.init_weights()

    # ------------------------------
    # Distillation helpers
    # ------------------------------
    def _init_distill(self, distill: dict):
        """Initialize distillation configs.

        Expected distill dict keys:
            teacher_cfg: str
            teacher_ckpt: str
            temperature: float
            weights: dict(cls=..., seg=..., feat=...)
            feat_loss: 'mse'|'cosine'
        """
        self.teacher_cfg_path = distill.get('teacher_cfg')
        self.teacher_ckpt_path = distill.get('teacher_ckpt')
        if not self.teacher_cfg_path or not self.teacher_ckpt_path:
            raise ValueError('distill requires `teacher_cfg` and `teacher_ckpt`.')

        self.distill_temperature = float(distill.get('temperature', 4.0))

        weights = distill.get('weights', {})
        if not isinstance(weights, dict):
            weights = {}
        self.distill_w_cls = float(weights.get('cls', distill.get('w_cls', 0.0)))
        self.distill_w_seg = float(weights.get('seg', distill.get('w_seg', 0.0)))
        self.distill_w_feat = float(weights.get('feat', distill.get('w_feat', 0.0)))

        self.distill_feat_loss = str(distill.get('feat_loss', 'mse')).lower()
        if self.distill_feat_loss not in ('mse', 'cosine'):
            raise ValueError(f'Unknown feat_loss: {self.distill_feat_loss}')

        # Keep teacher out of state_dict by storing it directly in __dict__.
        self.__dict__['_teacher'] = None
        self.__dict__['_teacher_device'] = None

    @torch.no_grad()
    def _build_teacher(self):
        from mmcv import Config
        from mmcv.runner import load_checkpoint
        import copy

        cfg = Config.fromfile(self.teacher_cfg_path)
        mcfg = copy.deepcopy(cfg.model)
        if isinstance(mcfg, dict):
            mcfg.pop('distill', None)
            # Make sure teacher won't use task_pretrain (we never call it anyway)
            if 'train_cfg' in mcfg and isinstance(mcfg['train_cfg'], dict):
                mcfg['train_cfg'] = copy.deepcopy(mcfg['train_cfg'])
                mcfg['train_cfg']['task_pretrain'] = None

        teacher = MODELS.build(mcfg)
        load_checkpoint(teacher, self.teacher_ckpt_path, map_location='cpu', strict=False)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        return teacher

    def _get_teacher(self, device: torch.device):
        teacher = self.__dict__.get('_teacher', None)
        if teacher is None:
            teacher = self._build_teacher()
            self.__dict__['_teacher'] = teacher
            self.__dict__['_teacher_device'] = None

        if self.__dict__.get('_teacher_device', None) != device:
            teacher = teacher.to(device)
            teacher.eval()
            self.__dict__['_teacher'] = teacher
            self.__dict__['_teacher_device'] = device
        return teacher

    def _feat_kd(self, s_feats, t_feats):
        if self.distill_feat_loss == 'cosine':
            return feature_cosine(s_feats, t_feats)
        return feature_mse(s_feats, t_feats)

    def _get_cls_logits(self, cls_head, neck_feature, backbone_feature, shared_encoder):
        """Get raw classification logits (before softmax) for KD."""
        if hasattr(cls_head, 'simple_test'):
            try:
                return cls_head.simple_test(
                    neck_feature,
                    backbone_feature,
                    shared_encoder=shared_encoder,
                    softmax=False,
                    post_process=False,
                )
            except TypeError:
                try:
                    return cls_head.simple_test(neck_feature, backbone_feature, shared_encoder, False, False)
                except Exception:
                    pass

        if hasattr(cls_head, 'forward_encoder'):
            x = cls_head.forward_encoder(shared_encoder, neck_feature, backbone_feature)
        else:
            x = neck_feature
        out = cls_head(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out

    def extract_feat(self, img):
        """Directly extract features from the backbone+neck."""
        backbone_feature = self.backbone(img)
        neck_feature = self.neck(backbone_feature[-3:])
        return neck_feature, backbone_feature

    def forward_train(self, task: str, *args, **kwargs):
        assert task in supported_tasks
        return getattr(self, f'forward_train_{task}')(*args, **kwargs)

    def forward_test(self,
                     task: 'str, List[str]',
                     img: 'Tensor, List[Tensor]',
                     img_metas: list,
                     *args,
                     **kwargs):
        if isinstance(task, list):
            task = list(set(task))
            if len(task) == 1:
                task = task[0]
            else:
                raise NotImplementedError(
                    'The current implementation only '
                    'support same task in a batch')
        if isinstance(img, list):
            num_augs = len(img)
            if num_augs != 1:
                raise NotImplementedError(
                    'The current implementation does not support TTA ')
            img = img[0]
        if isinstance(img_metas[0], list):
            img_metas = img_metas[0]
        return self.simple_test(task, img, img_metas, *args, **kwargs)

    def simple_test(self, task: 'str', *args, **kwargs):
        assert task in supported_tasks
        return getattr(self, f'simple_test_{task}')(*args, **kwargs)

    def forward_train_cls(self, img, gt_label, **kwargs):
        if getattr(self, 'cls_augments', None) is not None:
            img, gt_label = self.cls_augments(img, gt_label)
        neck_feature, backbone_feature = self.extract_feat(img)
        losses = dict()
        loss = self.cls_head.forward_train(
            neck_feature, backbone_feature, gt_label, self.shared_encoder)
        losses.update(loss)
        
        # ---- distillation (optional) ----
        if getattr(self, 'distill_enabled', False) and (self.distill_w_cls > 0 or self.distill_w_feat > 0):
            teacher = self._get_teacher(img.device)
            with torch.no_grad():
                t_neck, t_backbone = teacher.extract_feat(img)
                t_logits = self._get_cls_logits(teacher.cls_head, t_neck, t_backbone, teacher.shared_encoder)
            s_logits = self._get_cls_logits(self.cls_head, neck_feature, backbone_feature, self.shared_encoder)
            if self.distill_w_cls > 0:
                losses['loss_kd_cls'] = kd_kl_div_logits(s_logits, t_logits, temperature=self.distill_temperature) * self.distill_w_cls
            if self.distill_w_feat > 0:
                losses['loss_kd_feat'] = self._feat_kd(neck_feature, t_neck) * self.distill_w_feat
        return losses

    def forward_train_det(self, img, img_metas, gt_bboxes, gt_labels,
                          gt_bboxes_ignore=None):
        batch_input_shape = tuple(img[0].size()[-2:])
        for img_meta in img_metas:
            img_meta['batch_input_shape'] = batch_input_shape
        x = self.extract_feat(img)[0]
        losses = self.bbox_head.forward_train(x, img_metas, gt_bboxes,
                                              gt_labels, gt_bboxes_ignore,
                                              self.shared_encoder)
        
        # ---- distillation (optional): feature KD only for DET ----
        if getattr(self, 'distill_enabled', False) and getattr(self, 'distill_w_feat', 0) > 0:
            teacher = self._get_teacher(img.device)
            with torch.no_grad():
                t_neck = teacher.extract_feat(img)[0]
            losses['loss_kd_feat'] = self._feat_kd(x, t_neck) * self.distill_w_feat
        return losses

    def forward_train_seg(self, img, img_metas, gt_semantic_seg):
        neck_feature, backbone_feature = self.extract_feat(img)
        losses = dict()
        loss_decode = self.seg_head.forward_train(
            neck_feature, backbone_feature, img_metas,
            gt_semantic_seg, self.shared_encoder)
        losses.update(add_prefix(loss_decode, 'seg'))
        
        # ---- distillation (optional) ----
        if getattr(self, 'distill_enabled', False) and (self.distill_w_seg > 0 or self.distill_w_feat > 0):
            teacher = self._get_teacher(img.device)
            # student / teacher seg logits
            s_seg_logit = self.seg_head.forward_test(neck_feature, backbone_feature, img_metas, self.shared_encoder)
            with torch.no_grad():
                t_neck, t_backbone = teacher.extract_feat(img)
                t_seg_logit = teacher.seg_head.forward_test(t_neck, t_backbone, img_metas, teacher.shared_encoder)
            if self.distill_w_seg > 0:
                losses['loss_kd_seg'] = kd_kl_div_seg(s_seg_logit, t_seg_logit, temperature=self.distill_temperature) * self.distill_w_seg
            if self.distill_w_feat > 0:
                losses['loss_kd_feat'] = self._feat_kd(neck_feature, t_neck) * self.distill_w_feat
        return losses

    def simple_test_cls(self, img, img_metas=None, **kwargs):
        """Test without augmentation."""
        neck_feature, backbone_feature = self.extract_feat(img)
        res = self.cls_head.simple_test(
            neck_feature, backbone_feature,
            shared_encoder=self.shared_encoder, **kwargs)
        return res

    def simple_test_det(self, img, img_metas, rescale=False):
        batch_size = len(img_metas)
        for img_id in range(batch_size):
            img_metas[img_id]['batch_input_shape'] = tuple(img.size()[-2:])
        feat = self.extract_feat(img)[0]
        results_list = self.bbox_head.simple_test(
            feat, img_metas, rescale=rescale,
            shared_encoder=self.shared_encoder)
        bbox_results = [
            bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in results_list
        ]
        return bbox_results

    def whole_inference_seg(self, img, img_meta, rescale):
        neck_feature, backbone_feature = self.extract_feat(img)
        seg_logit = self.seg_head.forward_test(
            neck_feature, backbone_feature, img_meta, self.shared_encoder)
        seg_logit = resize(
            input=seg_logit,
            size=img.shape[2:],
            mode='bilinear',
            align_corners=self.seg_head.align_corners)
        if rescale:
            # support dynamic shape for onnx
            if torch.onnx.is_in_onnx_export():
                size = img.shape[2:]
            else:
                # remove padding area
                resize_shape = img_meta[0]['img_shape'][:2]
                seg_logit = seg_logit[:, :, :resize_shape[0], :resize_shape[1]]
                size = img_meta[0]['ori_shape'][:2]
            seg_logit = resize(
                seg_logit,
                size=size,
                mode='bilinear',
                align_corners=self.seg_head.align_corners,
                warning=False)
        return seg_logit

    def inference_seg(self, img, img_meta, rescale):
        assert self.test_cfg['seg'].mode in ['whole']
        ori_shape = img_meta[0]['ori_shape']
        assert all(_['ori_shape'] == ori_shape for _ in img_meta)
        if self.test_cfg['seg'].mode == 'whole':
            seg_logit = self.whole_inference_seg(img, img_meta, rescale)
        else:
            raise NotImplementedError
        output = F.softmax(seg_logit, dim=1)
        flip = img_meta[0]['flip']
        if flip:
            flip_direction = img_meta[0]['flip_direction']
            assert flip_direction in ['horizontal', 'vertical']
            if flip_direction == 'horizontal':
                output = output.flip(dims=(3, ))
            elif flip_direction == 'vertical':
                output = output.flip(dims=(2, ))

        return output

    def simple_test_seg(self, img, img_meta, rescale=True):
        seg_logit = self.inference_seg(img, img_meta, rescale)
        seg_pred = seg_logit.argmax(dim=1)
        if torch.onnx.is_in_onnx_export():
            # our inference backend only support 4D output
            seg_pred = seg_pred.unsqueeze(0)
            return seg_pred
        seg_pred = seg_pred.cpu().numpy()
        # unravel batch dim
        seg_pred = list(seg_pred)
        return seg_pred

    def train_step(self, data, optimizer):
        losses = self(**data)
        loss, log_vars = self._parse_losses(losses)

        task = data.get('task', None)
        dataset_name = data.get('dataset_name', None)

        # Keep a copy of the *unweighted* loss/logs for Hook (dynamic sampling)
        raw_loss = loss.detach().clone()
        raw_log_vars = log_vars.copy()

        log_vars = add_prefix(log_vars, f'{task}.{dataset_name}')
        raw_log_vars = add_prefix(raw_log_vars, f'{task}.{dataset_name}')

        prefix = f'{task}.{dataset_name}'

        # 1) Uncertainty weighting (Kendall CVPR'18)
        #    Loss = 0.5 * exp(-s) * L + 0.5 * s, where s = log(sigma^2)
        if self.use_uncertainty_weight and hasattr(self, 'task_log_vars'):
            idx = self.task_map.get(task, None)
            if idx is not None:
                # `task_log_vars` is a delta around `task_log_var_bias`
                log_var_delta = self.task_log_vars[idx]
                log_var = log_var_delta + self.task_log_var_bias[idx]

                # clamp (effective log_var)
                clamp_min, clamp_max = self.uncertainty_log_var_clamp.get(task, (-2.0, 2.0))
                log_var = torch.clamp(log_var, min=clamp_min, max=clamp_max)

                loss = 0.5 * torch.exp(-log_var) * loss + 0.5 * log_var

                # diagnostics (do NOT scale by other weights)
                log_vars[f'{prefix}.uncertainty.log_var'] = float(log_var.detach().cpu())
                log_vars[f'{prefix}.uncertainty.log_var_delta'] = float(log_var_delta.detach().cpu())
                log_vars[f'{prefix}.uncertainty.weight'] = float((0.5 * torch.exp(-log_var)).detach().cpu())

        # 2) Task weight (static or dynamic). This is disabled when uncertainty is enabled.
        if (not self.use_uncertainty_weight) and self.use_task_weight and hasattr(self, 'task_weight'):
            weight = float(self.task_weight.get(task, 1.0))
            loss = loss * weight

            # Only scale actual loss terms; keep diagnostics intact
            scaled = {}
            for k, v in log_vars.items():
                if '.loss' in k:
                    scaled[k] = v * weight
                else:
                    scaled[k] = v
            scaled[f'{prefix}.task_weight'] = weight
            log_vars = scaled

        outputs = dict(
            loss=loss,
            log_vars=log_vars, 
            num_samples=len(data['img_metas']),
            raw_loss=raw_loss,
            raw_log_vars=raw_log_vars,
            task=task,
            dataset_name=dataset_name,
        )

        return outputs

    def val_step(self, data, optimizer=None):
        losses = self(**data)
        loss, log_vars = self._parse_losses(losses)

        task = data.get('task', None)
        dataset_name = data.get('dataset_name', None)
        log_vars = add_prefix(log_vars, f'{task}.{dataset_name}')

        outputs = dict(
            loss=loss, log_vars=log_vars, num_samples=len(data['img_metas']))

        return outputs

    @auto_fp16(apply_to=('img',))
    def forward(self, task, img, img_metas, return_loss=True,
                dataset_name=None, **kwargs):
        if torch.onnx.is_in_onnx_export():
            assert len(img_metas) == 1
            return self.onnx_export(img[0], img_metas[0])

        if return_loss:
            return self.forward_train(
                task=task, img=img, img_metas=img_metas, **kwargs)
        else:
            return self.forward_test(
                task=task, img=img, img_metas=img_metas, **kwargs)

    def _parse_losses(self, losses):
        log_vars = OrderedDict()
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars[loss_name] = loss_value.mean()
            elif isinstance(loss_value, list):
                log_vars[loss_name] = sum(_loss.mean() for _loss in loss_value)
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')

        loss = sum(_value for _key, _value in log_vars.items()
                   if 'loss' in _key)

        # If the loss_vars has different length, GPUs will wait infinitely
        if dist.is_available() and dist.is_initialized():
            log_var_length = torch.tensor(len(log_vars), device=loss.device)
            dist.all_reduce(log_var_length)
            message = (f'rank {dist.get_rank()}' +
                       f' len(log_vars): {len(log_vars)}' + ' keys: ' +
                       ','.join(log_vars.keys()))
            assert log_var_length == len(log_vars) * dist.get_world_size(), \
                'loss log variables are different across GPUs!\n' + message

        log_vars['loss'] = loss
        for loss_name, loss_value in log_vars.items():
            # reduce loss when distributed training
            if dist.is_available() and dist.is_initialized():
                loss_value = loss_value.data.clone()
                dist.all_reduce(loss_value.div_(dist.get_world_size()))
            log_vars[loss_name] = loss_value.item()

        return loss, log_vars

    def load_task_pretrain(self):

        def get_mapped_name(name: str) -> str:
            new_name = name
            if new_name.startswith('bbox_head.transformer.encoder'):
                new_name = new_name.replace('bbox_head.transformer.encoder',
                                            'shared_encoder')
            return new_name

        def mapping_state_dict(state_dict: OrderedDict) -> OrderedDict:
            out = OrderedDict()
            for name, param in state_dict.items():
                new_name = get_mapped_name(name)
                assert new_name not in out, f'{name}-->{new_name}'
                out[new_name] = param
            return out

        def delete_neck_convs_bias(state_dict: OrderedDict) -> OrderedDict:
            out = OrderedDict()
            for name, param in state_dict.items():
                if name.startswith('neck') and name.endswith('conv.bias'):
                    continue
                out[name] = param
            return out

        if self.task_pretrain is None:
            print('#######################################\n'
                  'You did not set task_pretrain, hence it is skipped.'
                  '#######################################\n')
            return

        rule = self.task_pretrain.get('rule', None)
        pretrainded = self.task_pretrain['pretrained']
        # dm: -> dino_mmdet
        sd = torch.load(pretrainded)
        if 'state_dict' in sd:
            sd = sd['state_dict']
        if rule == 'dino_mmdet':
            sd = delete_neck_convs_bias(sd)
            sd = mapping_state_dict(sd)
        
        # ---- shape-safe load (skip or slice mismatched keys) ----
        model_sd = self.state_dict()
        new_sd = OrderedDict()
        skipped = []

        for k, v in sd.items():
            if k not in model_sd:
                continue

            tgt = model_sd[k]
            if v.shape == tgt.shape:
                new_sd[k] = v
                continue

            # 1) query_embed: [600,256] -> [300,256]
            if k.endswith('bbox_head.transformer.query_embed.weight') and v.ndim == 2:
                if v.shape[1] == tgt.shape[1] and v.shape[0] >= tgt.shape[0]:
                    new_sd[k] = v[:tgt.shape[0], :].contiguous()
                    continue

            # 2) shared_encoder FFN weights/bias: slice to smaller
            if k.startswith('shared_encoder'):
                if v.ndim == 2:
                    # slice both dims if needed
                    h = min(v.shape[0], tgt.shape[0])
                    w = min(v.shape[1], tgt.shape[1])
                    new_sd[k] = v[:h, :w].contiguous()
                    continue
                elif v.ndim == 1:
                    n = min(v.shape[0], tgt.shape[0])
                    new_sd[k] = v[:n].contiguous()
                    continue

            skipped.append((k, tuple(v.shape), tuple(tgt.shape)))

        incompatiblekeys = self.load_state_dict(new_sd, strict=False)
        print('#######################################')
        print(f'load task pretrain (shape-safe), rule:{rule}')
        print(f'ckpt path: {pretrainded}')
        print(f'incompatiblekeys: {incompatiblekeys}')
        if len(skipped) > 0:
            print('skipped (shape mismatch) examples:', skipped[:20])
        print('#######################################')


        # incompatiblekeys = self.load_state_dict(sd, strict=False)
        # print('#######################################\n'
        #       f'load task pretrain of rule:{rule}\n'
        #       f'ckpt path: {pretrainded}\n'
        #       f'incompatiblekeys: {incompatiblekeys}\n'
        #       '#######################################\n')

    def show_result(self, img, pred, *args, **kwargs):
        if 'pred_class' in pred:  # cls
            return self.show_cls_result(img, pred, *args, **kwargs)
        elif isinstance(pred, list):
            if len(pred) > 1 or isinstance(pred[0], list):
                pred = pred[0] if isinstance(pred[0], list) else pred
                kwargs = {k: v for k, v in kwargs.items() if v is not None}
                kwargs['show_with_gt'] = 'annotation' in kwargs
                return self.show_det_result(img, pred, *args, **kwargs)
            elif pred[0].ndim > 1:
                return self.show_seg_result(img, pred, *args, **kwargs)
            else:
                return self.show_cls_result(img, pred, *args, **kwargs)
        else:
            raise ValueError()

    def show_cls_result(self,
                        img,
                        result,
                        **kwargs):
        if isinstance(result, list):
            result = result[0]
        if isinstance(result, dict):
            assert 'pred_class' in result
            result = result['pred_class']
        # print(np.argmax(result))

    def show_det_result(self,
                        img,
                        result,
                        score_thr=0.3,
                        bbox_color=(255, 110, 110),
                        text_color='black',
                        # text_color=(72, 101, 241),
                        mask_color=None,
                        thickness=2,
                        font_size=15,
                        win_name='',
                        show=False,
                        wait_time=0,
                        out_file=None,
                        show_with_gt=True,
                        annotation=None):
        """Draw `result` over `img`.

        Args:
            img (str or Tensor): The image to be displayed.
            result (Tensor or tuple): The results to draw over `img`
                bbox_result or (bbox_result, segm_result).
            score_thr (float, optional): Minimum score of bboxes to be shown.
                Default: 0.3.
            bbox_color (str or tuple(int) or :obj:`Color`):Color of bbox lines.
               The tuple of color should be in BGR order. Default: 'green'
            text_color (str or tuple(int) or :obj:`Color`):Color of texts.
               The tuple of color should be in BGR order. Default: 'green'
            mask_color (None or str or tuple(int) or :obj:`Color`):
               Color of masks. The tuple of color should be in BGR order.
               Default: None
            thickness (int): Thickness of lines. Default: 2
            font_size (int): Font size of texts. Default: 13
            win_name (str): The window name. Default: ''
            wait_time (float): Value of waitKey param.
                Default: 0.
            show (bool): Whether to show the image.
                Default: False.
            out_file (str or None): The filename to write the image.
                Default: None.

        Returns:
            img (Tensor): Only if not `show` or `out_file`
        """
        img = mmcv.imread(img)
        img = img.copy()
        if isinstance(result, tuple):
            bbox_result, segm_result = result
            if isinstance(segm_result, tuple):
                segm_result = segm_result[0]  # ms rcnn
        else:
            bbox_result, segm_result = result, None
        bboxes = np.vstack(bbox_result)
        labels = [
            np.full(bbox.shape[0], i, dtype=np.int32)
            for i, bbox in enumerate(bbox_result)
        ]
        labels = np.concatenate(labels)
        # draw segmentation masks
        segms = None
        if segm_result is not None and len(labels) > 0:  # non empty
            segms = mmcv.concat_list(segm_result)
            if isinstance(segms[0], torch.Tensor):
                segms = torch.stack(segms, dim=0).detach().cpu().numpy()
            else:
                segms = np.stack(segms, axis=0)
        # if out_file specified, do not show image in window
        if out_file is not None:
            show = False
        # draw bounding boxes  # Modified by LQY
        kwargs = dict(class_names=self.CLASSES['dior'],
                      score_thr=score_thr,
                      thickness=thickness,
                      font_size=font_size,
                      win_name=win_name,
                      show=show,
                      wait_time=wait_time,
                      out_file=out_file)
        if not show_with_gt:
            args = [img, bboxes, labels, segms]
            kwargs["bbox_color"] = bbox_color
            kwargs["text_color"] = text_color
            kwargs["mask_color"] = mask_color
            imshow_results = imshow_det_bboxes
        else:
            args = [img, annotation, result]
            det_color = tuple([v for v in bbox_color[::-1]])
            kwargs["det_bbox_color"] = det_color
            kwargs["det_text_color"] = 'black'
            kwargs["det_mask_color"] = det_color
            gt_color = tuple([v * 255 for v in (0.09,0.78,1)[::-1]])
            kwargs["gt_bbox_color"] = gt_color
            kwargs["gt_text_color"] = gt_color
            kwargs["gt_mask_color"] = gt_color
            kwargs["face_alpha"] = 0.9
            imshow_results = imshow_gt_det_bboxes
        img = imshow_results(*args, **kwargs)

        if not (show or out_file):
            return img

    def show_seg_result(self,
                        img,
                        result,
                        palette=None,
                        win_name='',
                        show=False,
                        wait_time=0,
                        out_file=None,
                        **kwargs):
        """Draw `result` over `img`.

        Args:
            img (str or Tensor): The image to be displayed.
            result (Tensor): The semantic segmentation results to draw over
                `img`.
            palette (list[list[int]]] | np.ndarray | None): The palette of
                segmentation map. If None is given, random palette will be
                generated. Default: None
            win_name (str): The window name.
            wait_time (int): Value of waitKey param.
                Default: 0.
            show (bool): Whether to show the image.
                Default: False.
            out_file (str or None): The filename to write the image.
                Default: None.

        Returns:
            img (Tensor): Only if not `show` or `out_file`
        """
        opacity = 1
        """
        opacity(float): Opacity of painted segmentation map.
                Default 0.5.
                Must be in (0, 1] range.
        """

        CLASSES = self.CLASSES['potsdam']

        img = mmcv.imread(img)
        img = img.copy()
        seg = result[0]
        if 5 in seg:
            seg += (seg == 5).astype(seg.dtype) * -5
        if palette is None:
            if self.PALETTE is None:
                # Get random state before set seed,
                # and restore random state later.
                # It will prevent loss of randomness, as the palette
                # may be different in each iteration if not specified.
                # See: https://github.com/open-mmlab/mmdetection/issues/5844
                state = np.random.get_state()
                np.random.seed(42)
                # random palette
                palette = np.random.randint(
                    0, 255, size=(len(CLASSES), 3))
                np.random.set_state(state)
            else:
                palette = self.PALETTE
        palette = np.array(palette)
        assert palette.shape[0] == len(CLASSES)
        assert palette.shape[1] == 3
        assert len(palette.shape) == 2
        assert 0 < opacity <= 1.0
        color_seg = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
        for label, color in enumerate(palette):
            color_seg[seg == label, :] = color
        # convert to BGR
        color_seg = color_seg[..., ::-1]

        img = img * (1 - opacity) + color_seg * opacity
        img = img.astype(np.uint8)
        # if out_file specified, do not show image in window
        if out_file is not None:
            show = False

        if show:
            mmcv.imshow(img, win_name, wait_time)
        if out_file is not None:
            mmcv.imwrite(img, out_file)

        if not (show or out_file):
            warnings.warn('show==False and out_file is not specified, only '
                          'result image will be returned')
            return img


def imshow_det_bboxes(img,
                      bboxes,
                      labels,
                      segms=None,
                      class_names=None,
                      score_thr=0,
                      bbox_color='green',
                      text_color='green',
                      mask_color=None,
                      thickness=2,
                      font_size=13,
                      win_name='',
                      show=True,
                      wait_time=0,
                      out_file=None,
                      with_text=True,
                      face_color='black',
                      face_alpha=0.4):  # Modified by LQY
    """Draw bboxes and class labels (with scores) on an image.

    Args:
        img (str or ndarray): The image to be displayed.
        bboxes (ndarray): Bounding boxes (with scores), shaped (n, 4) or
            (n, 5).
        labels (ndarray): Labels of bboxes.
        segms (ndarray or None): Masks, shaped (n,h,w) or None
        class_names (list[str]): Names of each classes.
        score_thr (float): Minimum score of bboxes to be shown.  Default: 0
        bbox_color (str or tuple(int) or :obj:`Color`):Color of bbox lines.
           The tuple of color should be in BGR order. Default: 'green'
        text_color (str or tuple(int) or :obj:`Color`):Color of texts.
           The tuple of color should be in BGR order. Default: 'green'
        mask_color (str or tuple(int) or :obj:`Color`, optional):
           Color of masks. The tuple of color should be in BGR order.
           Default: None
        thickness (int): Thickness of lines. Default: 2
        font_size (int): Font size of texts. Default: 13
        show (bool): Whether to show the image. Default: True
        win_name (str): The window name. Default: ''
        wait_time (float): Value of waitKey param. Default: 0.
        out_file (str, optional): The filename to write the image.
            Default: None

    Returns:
        ndarray: The image with bboxes drawn on it.
    """

    myfont = fm.FontProperties(family='serif')

    assert bboxes.ndim == 2, \
        f' bboxes ndim should be 2, but its ndim is {bboxes.ndim}.'
    assert labels.ndim == 1, \
        f' labels ndim should be 1, but its ndim is {labels.ndim}.'
    assert bboxes.shape[0] == labels.shape[0], \
        'bboxes.shape[0] and labels.shape[0] should have the same length.'
    assert bboxes.shape[1] == 4 or bboxes.shape[1] == 5, \
        f' bboxes.shape[1] should be 4 or 5, but its {bboxes.shape[1]}.'
    img = mmcv.imread(img).astype(np.uint8)

    if score_thr > 0:
        assert bboxes.shape[1] == 5
        scores = bboxes[:, -1]
        inds = scores > score_thr
        bboxes = bboxes[inds, :]
        labels = labels[inds]
        if segms is not None:
            segms = segms[inds, ...]

    mask_colors = []
    if labels.shape[0] > 0:
        if mask_color is None:
            # Get random state before set seed, and restore random state later.
            # Prevent loss of randomness.
            # See: https://github.com/open-mmlab/mmdetection/issues/5844
            state = np.random.get_state()
            # random color
            np.random.seed(42)
            mask_colors = [
                np.random.randint(0, 256, (1, 3), dtype=np.uint8)
                for _ in range(max(labels) + 1)
            ]
            np.random.set_state(state)
        else:
            # specify  color
            mask_colors = [
                np.array(mmcv.color_val(mask_color)[::-1], dtype=np.uint8)
            ] * (
                max(labels) + 1)

    bbox_color = color_val_matplotlib(bbox_color)
    text_color = color_val_matplotlib(text_color)
    # text_color = (0,0,0)

    img = mmcv.bgr2rgb(img)
    width, height = img.shape[1], img.shape[0]
    img = np.ascontiguousarray(img)

    fig = plt.figure(win_name, frameon=False)
    plt.title(win_name)
    canvas = fig.canvas
    dpi = fig.get_dpi()
    # add a small EPS to avoid precision lost due to matplotlib's truncation
    # (https://github.com/matplotlib/matplotlib/issues/15363)
    EPS = 1e-2
    fig.set_size_inches((width + EPS) / dpi, (height + EPS) / dpi)

    # remove white edges by set subplot margin
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax = plt.gca()
    ax.axis('off')

    polygons = []
    color = []
    for i, (bbox, label) in enumerate(zip(bboxes, labels)):
        bbox_int = bbox.astype(np.int32)
        poly = [[bbox_int[0], bbox_int[1]], [bbox_int[0], bbox_int[3]],
                [bbox_int[2], bbox_int[3]], [bbox_int[2], bbox_int[1]]]
        np_poly = np.array(poly).reshape((4, 2))
        polygons.append(Polygon(np_poly))
        color.append(bbox_color)
        label_text = class_names[
            label] if class_names is not None else f'class {label}'
        if len(bbox) > 4:
            label_text += f'|{bbox[-1]:.02f}'
        if with_text:
            ax.text(
                bbox_int[0],
                # bbox_int[1],
                bbox_int[1],
                f'{label_text}',
                bbox={
                    'facecolor': face_color,
                    'alpha': face_alpha,
                    'pad': 0.7,
                    'edgecolor': 'none'
                },
                color=text_color,
                fontsize=font_size,
                verticalalignment='bottom',
                horizontalalignment='left',
                fontproperties = myfont)
        if segms is not None:
            color_mask = mask_colors[labels[i]]
            mask = segms[i].astype(bool)
            img[mask] = img[mask] * 0.5 + color_mask * 0.5

    plt.imshow(img)

    p = PatchCollection(
        polygons, facecolor='none', edgecolors=color, linewidths=thickness)
    ax.add_collection(p)

    stream, _ = canvas.print_to_buffer()
    buffer = np.frombuffer(stream, dtype='uint8')
    img_rgba = buffer.reshape(height, width, 4)
    rgb, alpha = np.split(img_rgba, [3], axis=2)
    img = rgb.astype('uint8')
    img = mmcv.rgb2bgr(img)

    if show:
        # We do not use cv2 for display because in some cases, opencv will
        # conflict with Qt, it will output a warning: Current thread
        # is not the object's thread. You can refer to
        # https://github.com/opencv/opencv-python/issues/46 for details
        if wait_time == 0:
            plt.show()
        else:
            plt.show(block=False)
            plt.pause(wait_time)
    if out_file is not None:
        mmcv.imwrite(img, out_file)

    plt.close()

    return img


def imshow_gt_det_bboxes(img,
                         annotation,
                         result,
                         class_names=None,
                         score_thr=0,
                         gt_bbox_color=(255, 102, 61),
                         gt_text_color=(255, 102, 61),
                         gt_mask_color=(255, 102, 61),
                         det_bbox_color=(72, 101, 241),
                         det_text_color=(72, 101, 241),
                         det_mask_color=(72, 101, 241),
                         thickness=2,
                         font_size=13,
                         win_name='',
                         show=True,
                         wait_time=0,
                         out_file=None,
                         face_color='black',
                         face_alpha=0.4):
    """General visualization GT and result function.

    Args:
      img (str or ndarray): The image to be displayed.)
      annotation (dict): Ground truth annotations where contain keys of
          'gt_bboxes' and 'gt_labels' or 'gt_masks'
      result (tuple[list] or list): The detection result, can be either
          (bbox, segm) or just bbox.
      class_names (list[str]): Names of each classes.
      score_thr (float): Minimum score of bboxes to be shown.  Default: 0
      gt_bbox_color (str or tuple(int) or :obj:`Color`):Color of bbox lines.
           The tuple of color should be in BGR order. Default: (255, 102, 61)
      gt_text_color (str or tuple(int) or :obj:`Color`):Color of texts.
           The tuple of color should be in BGR order. Default: (255, 102, 61)
      gt_mask_color (str or tuple(int) or :obj:`Color`, optional):
           Color of masks. The tuple of color should be in BGR order.
           Default: (255, 102, 61)
      det_bbox_color (str or tuple(int) or :obj:`Color`):Color of bbox lines.
           The tuple of color should be in BGR order. Default: (72, 101, 241)
      det_text_color (str or tuple(int) or :obj:`Color`):Color of texts.
           The tuple of color should be in BGR order. Default: (72, 101, 241)
      det_mask_color (str or tuple(int) or :obj:`Color`, optional):
           Color of masks. The tuple of color should be in BGR order.
           Default: (72, 101, 241)
      thickness (int): Thickness of lines. Default: 2
      font_size (int): Font size of texts. Default: 13
      win_name (str): The window name. Default: ''
      show (bool): Whether to show the image. Default: True
      wait_time (float): Value of waitKey param. Default: 0.
      out_file (str, optional): The filename to write the image.
         Default: None

    Returns:
        ndarray: The image with bboxes or masks drawn on it.
    """
    assert 'gt_bboxes' in annotation
    assert 'gt_labels' in annotation
    assert isinstance(
        result,
        (tuple, list)), f'Expected tuple or list, but get {type(result)}'

    gt_masks = annotation.get('gt_masks', None)
    if gt_masks is not None:
        gt_masks = mask2ndarray(gt_masks)

    img = mmcv.imread(img)

    img = imshow_det_bboxes(
        img,
        annotation['gt_bboxes'],
        annotation['gt_labels'],
        gt_masks,
        class_names=class_names,
        bbox_color=gt_bbox_color,
        text_color=gt_text_color,
        mask_color=gt_mask_color,
        thickness=thickness,
        font_size=font_size,
        win_name=win_name,
        show=False,
        with_text=False)

    if isinstance(result, tuple):
        bbox_result, segm_result = result
        if isinstance(segm_result, tuple):
            segm_result = segm_result[0]  # ms rcnn
    else:
        bbox_result, segm_result = result, None

    bboxes = np.vstack(bbox_result)
    labels = [
        np.full(bbox.shape[0], i, dtype=np.int32)
        for i, bbox in enumerate(bbox_result)
    ]
    labels = np.concatenate(labels)

    segms = None
    if segm_result is not None and len(labels) > 0:  # non empty
        segms = mmcv.concat_list(segm_result)
        segms = mask_util.decode(segms)
        segms = segms.transpose(2, 0, 1)

    # img = imshow_gt_det_bboxes(
    img = imshow_det_bboxes(
        img,
        bboxes,
        labels,
        segms=segms,
        class_names=class_names,
        score_thr=score_thr,
        bbox_color=det_bbox_color,
        text_color=det_text_color,
        mask_color=det_mask_color,
        thickness=thickness,
        font_size=font_size,
        win_name=win_name,
        show=show,
        wait_time=wait_time,
        out_file=out_file,
        face_color=tuple([v / 255.0 for v in det_bbox_color[::-1]] + [1.]),
        face_alpha=face_alpha)
    return img


if __name__ == '__main__':
    from mmcv import Config
    config = Config.fromfile('configs/multi/DINO-MTL_swin-t-p4-w7_1x1.py')
    model = MTL(**config.model)