from __future__ import annotations
from typing import Tuple
import numpy as np


def box_iou(box1: np.ndarray, box2: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    if box1.size == 0 or box2.size == 0:
        return np.zeros((box1.shape[0], box2.shape[0]), dtype=np.float32)

    box1 = box1.astype(np.float32)
    box2 = box2.astype(np.float32)

    inter_x1 = np.maximum(box1[:, None, 0], box2[None, :, 0])
    inter_y1 = np.maximum(box1[:, None, 1], box2[None, :, 1])
    inter_x2 = np.minimum(box1[:, None, 2], box2[None, :, 2])
    inter_y2 = np.minimum(box1[:, None, 3], box2[None, :, 3])
    inter_w = np.maximum(inter_x2 - inter_x1, 0.0)
    inter_h = np.maximum(inter_y2 - inter_y1, 0.0)
    inter = inter_w * inter_h

    area1 = (box1[:, 2] - box1[:, 0]).clip(min=0) * (box1[:, 3] - box1[:, 1]).clip(min=0)
    area2 = (box2[:, 2] - box2[:, 0]).clip(min=0) * (box2[:, 3] - box2[:, 1]).clip(min=0)

    union = area1[:, None] + area2[None, :] - inter + eps
    return inter / union


def _result_to_detections(result) -> np.ndarray:
    if isinstance(result, tuple):
        result = result[0]

    if isinstance(result, list):
        dets = []
        for cls_idx, b in enumerate(result):
            if b is None:
                continue
            b = np.asarray(b)
            if b.size == 0:
                continue
            if b.shape[1] < 5:
                raise ValueError(f'Unexpected bbox result shape {b.shape}, expected Nx5.')
            boxes = b[:, :4]
            conf = b[:, 4:5]
            cls = np.full((b.shape[0], 1), cls_idx, dtype=np.float32)
            dets.append(np.concatenate([boxes, conf, cls], axis=1))
        if dets:
            return np.concatenate(dets, axis=0)
        return np.zeros((0, 6), dtype=np.float32)

    result = np.asarray(result)
    if result.ndim != 2:
        raise ValueError(f'Unexpected result ndim={result.ndim}.')
    if result.shape[1] >= 6:
        return result[:, :6].astype(np.float32)
    if result.shape[1] == 5:
        raise ValueError(
            'Got an Nx5 array result without class labels; '
            'expected mmdet standard `list[num_classes]`.'
        )
    raise ValueError(f'Unexpected result shape {result.shape}.')


def process_batch(detections: np.ndarray, labels: np.ndarray, iou_thr: float) -> np.ndarray:
    n = detections.shape[0]
    correct = np.zeros((n, 1), dtype=bool)
    if n == 0 or labels.size == 0:
        return correct

    iou = box_iou(labels[:, 1:], detections[:, :4])  # (M, N)
    same_cls = labels[:, 0:1] == detections[:, 5][None, :]
    candidates = np.where((iou >= iou_thr) & same_cls)

    if candidates[0].size == 0:
        return correct

    matches = np.concatenate(
        [np.stack(candidates, axis=1).astype(np.float32), iou[candidates][:, None]],
        axis=1,
    )

    matches = matches[matches[:, 2].argsort()[::-1]]
    matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
    matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
    correct[matches[:, 1].astype(int)] = True
    return correct


def yolo_mean_precision_recall(dataset, results, iou_thr: float = 0.5) -> Tuple[float, float]:
    if len(results) != len(dataset):
        raise ValueError(f'Results length ({len(results)}) != dataset length ({len(dataset)}).')

    tps, confs, pcls, tcls = [], [], [], []

    for i in range(len(dataset)):
        det = _result_to_detections(results[i])

        ann = dataset.get_ann_info(i)
        gt_boxes = np.asarray(ann.get('bboxes', np.zeros((0, 4))), dtype=np.float32)
        gt_labels = np.asarray(ann.get('labels', np.zeros((0,))), dtype=np.float32)
        if gt_boxes.size:
            labels = np.concatenate([gt_labels[:, None], gt_boxes], axis=1)
        else:
            labels = np.zeros((0, 5), dtype=np.float32)

        correct = process_batch(det, labels, float(iou_thr))
        tps.append(correct.astype(np.uint8))
        confs.append(det[:, 4] if det.size else np.zeros((0,), dtype=np.float32))
        pcls.append(det[:, 5] if det.size else np.zeros((0,), dtype=np.float32))
        tcls.append(labels[:, 0] if labels.size else np.zeros((0,), dtype=np.float32))

    tp = np.concatenate(tps, axis=0) if tps else np.zeros((0, 1), dtype=np.uint8)
    conf = np.concatenate(confs, axis=0) if confs else np.zeros((0,), dtype=np.float32)
    pred_cls = np.concatenate(pcls, axis=0) if pcls else np.zeros((0,), dtype=np.float32)
    target_cls = np.concatenate(tcls, axis=0) if tcls else np.zeros((0,), dtype=np.float32)

    if target_cls.size == 0:
        return 0.0, 0.0

    if conf.size:
        order = np.argsort(-conf)
        tp = tp[order]
        conf = conf[order]
        pred_cls = pred_cls[order]

    unique_classes, nt = np.unique(target_cls.astype(np.int64), return_counts=True)
    nc = unique_classes.shape[0]

    px = np.linspace(0.0, 1.0, 1000)
    p = np.zeros((nc, px.size), dtype=np.float32)
    r = np.zeros((nc, px.size), dtype=np.float32)

    eps = 1e-16
    for ci, c in enumerate(unique_classes):
        i = pred_cls.astype(np.int64) == int(c)
        n_l = int(nt[ci])
        n_p = int(i.sum())
        if n_p == 0:
            continue

        tpc = tp[i].cumsum(0).astype(np.float32)
        fpc = (1 - tp[i]).cumsum(0).astype(np.float32)

        recall_curve = tpc[:, 0] / (n_l + eps)
        precision_curve = tpc[:, 0] / (tpc[:, 0] + fpc[:, 0] + eps)

        conf_c = conf[i]
        r[ci] = np.interp(-px, -conf_c, recall_curve, left=0.0)
        p[ci] = np.interp(-px, -conf_c, precision_curve, left=1.0)

    f1 = 2 * p * r / (p + r + eps)
    best_i = int(np.nanargmax(f1.mean(0)))
    mp = float(p[:, best_i].mean())
    mr = float(r[:, best_i].mean())
    return mp, mr
