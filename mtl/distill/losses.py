from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F


def kd_kl_div_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
    reduction: str = "batchmean",
) -> torch.Tensor:
    """KL(student || teacher) on logits with temperature.

    Args:
        student_logits: (B, C) or (..., C)
        teacher_logits: same shape as student_logits
        temperature: KD temperature
        reduction: passed to torch.nn.functional.kl_div

    Returns:
        scalar tensor loss
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"logits shape mismatch: {student_logits.shape} vs {teacher_logits.shape}")
    t = float(temperature)
    # KLDiv expects log-prob input
    s_logp = F.log_softmax(student_logits / t, dim=-1)
    t_p = F.softmax(teacher_logits / t, dim=-1)
    loss = F.kl_div(s_logp, t_p, reduction=reduction) * (t * t)
    return loss


def kd_kl_div_seg(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
    reduction: str = "batchmean",
) -> torch.Tensor:
    """Dense KD on segmentation logits.

    If spatial size differs, teacher logits are resized to student spatial size.
    """
    if student_logits.dim() != 4 or teacher_logits.dim() != 4:
        raise ValueError("seg logits must be 4D (B,C,H,W)")
    if student_logits.size(1) != teacher_logits.size(1):
        raise ValueError(f"num_classes mismatch: {student_logits.size(1)} vs {teacher_logits.size(1)}")

    if student_logits.shape[-2:] != teacher_logits.shape[-2:]:
        teacher_logits = F.interpolate(
            teacher_logits, size=student_logits.shape[-2:], mode="bilinear", align_corners=False
        )

    t = float(temperature)
    # (B,C,H,W) -> (B*H*W, C)
    s = student_logits.permute(0, 2, 3, 1).reshape(-1, student_logits.size(1))
    te = teacher_logits.permute(0, 2, 3, 1).reshape(-1, teacher_logits.size(1))
    return kd_kl_div_logits(s, te, temperature=t, reduction=reduction)


def _as_list(x):
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def feature_mse(
    student_feats: Union[torch.Tensor, Sequence[torch.Tensor]],
    teacher_feats: Union[torch.Tensor, Sequence[torch.Tensor]],
    reduction: str = "mean",
) -> torch.Tensor:
    """MSE distillation for one tensor or a list of tensors."""
    s_list = _as_list(student_feats)
    t_list = _as_list(teacher_feats)
    if len(s_list) != len(t_list):
        raise ValueError(f"feature list length mismatch: {len(s_list)} vs {len(t_list)}")
    losses = []
    for s, t in zip(s_list, t_list):
        if s.shape != t.shape:
            raise ValueError(f"feature shape mismatch: {s.shape} vs {t.shape}")
        losses.append(F.mse_loss(s, t, reduction=reduction))
    return torch.stack(losses).mean()


def feature_cosine(
    student_feats: Union[torch.Tensor, Sequence[torch.Tensor]],
    teacher_feats: Union[torch.Tensor, Sequence[torch.Tensor]],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Cosine distillation for one tensor or a list of tensors."""
    s_list = _as_list(student_feats)
    t_list = _as_list(teacher_feats)
    if len(s_list) != len(t_list):
        raise ValueError(f"feature list length mismatch: {len(s_list)} vs {len(t_list)}")
    losses = []
    for s, t in zip(s_list, t_list):
        if s.shape != t.shape:
            raise ValueError(f"feature shape mismatch: {s.shape} vs {t.shape}")
        s2 = s.reshape(s.size(0), -1)
        t2 = t.reshape(t.size(0), -1)
        s2 = s2 / (s2.norm(dim=1, keepdim=True) + eps)
        t2 = t2 / (t2.norm(dim=1, keepdim=True) + eps)
        losses.append(1.0 - (s2 * t2).sum(dim=1).mean())
    return torch.stack(losses).mean()
