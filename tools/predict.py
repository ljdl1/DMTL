import argparse
import os
import os.path as osp
import time
from copy import deepcopy
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch
import mmcv
from mmcv import Config, ConfigDict, DictAction
from mmcv.cnn import MODELS
from mmcv.runner import load_checkpoint
from mmcv.parallel import DataContainer

import sys

# Optional but strongly recommended for fast & crisp drawing/writing
try:
    import cv2
    _HAS_CV2 = True
    cv2.setUseOptimized(True)
except Exception:
    cv2 = None
    _HAS_CV2 = False

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# -------------------------
# FAST PNG WRITE SETTINGS
# -------------------------
# Smaller = faster, larger file. 0~9 in OpenCV. 1 is a good tradeoff.
FAST_PNG_COMPRESSION = 1


def imwrite_fast(path: str, img: np.ndarray):
    """Fast image writer.
    - For PNG: cv2.imwrite with low compression is much faster than default.
    - Otherwise fallback to mmcv.imwrite.
    """
    ext = osp.splitext(path)[1].lower()
    if _HAS_CV2 and ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, int(FAST_PNG_COMPRESSION)]
        ok = cv2.imwrite(path, img, params)
        if not ok:
            mmcv.imwrite(img, path)
    else:
        mmcv.imwrite(img, path)


# -----------------------------------------------------------------------------
# iSAID vivid segmentation palette (override at OUTPUT time; does NOT touch configs)
# -----------------------------------------------------------------------------
ISAID_CLASSES = (
    'background', 'ship', 'storage_tank', 'baseball_diamond',
    'tennis_court', 'basketball_court', 'ground_track_field',
    'bridge', 'large_vehicle', 'small_vehicle', 'helicopter',
    'swimming_pool', 'roundabout', 'soccer_ball_field',
    'plane', 'harbor'
)

# RGB palette: index -> (R,G,B)
ISAID_VIVID_PALETTE_RGB = [
    (255, 255, 255),  # 0 background: white
    (255,   0,   0),  # 1 ship
    (  0, 255, 204),  # 2 storage_tank
    (255,   0, 102),  # 3 baseball_diamond
    (  0, 255, 102),  # 4 tennis_court
    (255,   0, 204),  # 5 basketball_court
    (  0, 255,   0),  # 6 ground_track_field
    (204,   0, 255),  # 7 bridge
    (102, 255,   0),  # 8 large_vehicle
    (102,   0, 255),  # 9 small_vehicle
    (204, 255,   0),  # 10 helicopter
    (  0,   0, 255),  # 11 swimming_pool
    (255, 204,   0),  # 12 roundabout
    (  0, 102, 255),  # 13 soccer_ball_field
    (255, 102,   0),  # 14 plane
    (  0, 204, 255),  # 15 harbor
]

# -----------------------------------------------------------------------------
# VisDrone2019 classes & colors (your COCO first-10 in THIS exact order)
# IMPORTANT: you provided these tuples in RGB.
# OpenCV drawing uses BGR, so we will convert RGB->BGR when drawing.
# -----------------------------------------------------------------------------
VISDRONE2019_CLASSES = (
    'pedestrian', 'people', 'bicycle', 'car',
    'van', 'truck', 'tricycle', 'awning-tricycle',
    'bus', 'motor'
)

# RGB (as you wrote)
VISDRONE_COCO10_COLORS_RGB = [
    (220, 20, 60),
    (119, 11, 32),
    (0, 0, 142),
    (0, 0, 230),     # car should look BLUE (RGB blue)
    (106, 0, 228),
    (0, 60, 100),
    (0, 80, 100),
    (0, 0, 70),
    (0, 0, 192),
    (250, 170, 30),
]


def rgb_to_bgr(c):
    return (int(c[2]), int(c[1]), int(c[0]))


def get_project_root():
    script_dir = Path(__file__).resolve().parent
    candidates = [script_dir, script_dir.parent, script_dir.parent.parent]
    for c in candidates:
        if (c / "configs").exists() and (c / "models").exists():
            return c
    return script_dir.parent


PROJECT_ROOT = get_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# register custom modules
import models.multi  # noqa: F401
from mmdet.utils import replace_cfg_vals, setup_multi_processes, update_data_root  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="MTL inference (det=VisDrone, seg=iSAID, cls=RESISC) with seg overlay+mask."
    )
    parser.add_argument("config", help="config file path (.py)")
    parser.add_argument("checkpoint", help="checkpoint file path (.pth)")

    parser.add_argument("--input", "-i", required=True,
                        help="single image path OR a folder containing images")
    parser.add_argument("--recursive", action="store_true",
                        help="if --input is a folder, search images recursively")

    parser.add_argument("--tasks", nargs="+", type=str,
                        choices=["cls", "det", "seg"], default=["cls", "det", "seg"],
                        help="tasks to run")

    parser.add_argument("--device", type=str, default="auto",
                        help="auto | cpu | cuda:0 | cuda:1 ...")
    parser.add_argument("--gpu-id", type=int, default=0,
                        help="used when --device=auto (default cuda:<gpu-id>)")

    parser.add_argument("--amp", action="store_true",
                        help="enable AMP for cls only (det/seg forced FP32 due to ms_deform_attn fp16 unsupported)")
    parser.add_argument("--amp-all", action="store_true",
                        help="force AMP for all tasks (may crash if mmcv ops don't support fp16)")

    parser.add_argument("--tf32", action="store_true",
                        help="enable TF32 on Ampere+ for faster FP32 matmul/cudnn")

    parser.add_argument("--cfg-options", nargs="+", action=DictAction,
                        help="override config, key=value format")

    parser.add_argument("--score-thr", type=float, default=0.3,
                        help="score threshold for det visualization (higher => fewer boxes => faster drawing)")
    parser.add_argument("--seg-opacity", type=float, default=0.5,
                        help="opacity for seg overlay, (0,1]")

    parser.add_argument("--topk", type=int, default=5,
                        help="top-k classes in cls txt output")

    parser.add_argument("--results-dir", type=str, default="results",
                        help="results folder name under project root")

    return parser.parse_args()


def list_images(input_path: str, recursive: bool):
    p = Path(input_path)
    if p.is_file():
        if p.suffix.lower() not in IMG_EXTS:
            raise ValueError(f"Input is a file but not an image: {p}")
        return [str(p)]

    if not p.is_dir():
        raise FileNotFoundError(f"--input not found: {p}")

    if recursive:
        files = [x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in IMG_EXTS]
    else:
        files = [x for x in p.glob("*") if x.is_file() and x.suffix.lower() in IMG_EXTS]

    return [str(x) for x in sorted(files, key=lambda x: str(x))]


def ensure_dir(path: str):
    mmcv.mkdir_or_exist(path)
    return path


def select_device(device_arg: str, gpu_id: int):
    device_arg = (device_arg or "auto").lower()
    if device_arg == "auto":
        if torch.cuda.is_available():
            return f"cuda:{gpu_id}"
        return "cpu"
    if device_arg.startswith("cuda"):
        if not torch.cuda.is_available():
            print("[Warn] CUDA not available, fallback to CPU.")
            return "cpu"
        return device_arg
    return "cpu"


def ensure_loaded_data_cfg(cfg: Config):
    if not hasattr(cfg, "data") or cfg.data is None:
        raise KeyError("Config has no 'data' field.")

    need_load = False
    for ds in cfg.data.keys():
        entry = cfg.data[ds]
        if isinstance(entry, (dict, ConfigDict)):
            c = entry.get("config", None)
            if isinstance(c, (str, os.PathLike)):
                need_load = True
                break

    if need_load:
        from mtl.data.build import load_data_cfg
        load_data_cfg(cfg)
    else:
        for ds in cfg.data.keys():
            if not isinstance(cfg.data[ds], ConfigDict):
                cfg.data[ds] = ConfigDict(cfg.data[ds])
            c = cfg.data[ds].get("config", None)
            if isinstance(c, dict) and not isinstance(c, ConfigDict):
                cfg.data[ds].config = ConfigDict(c)


def build_task_to_dataset(cfg):
    task_to_ds = {}
    for ds_name in cfg.data.keys():
        task = cfg.data[ds_name].task
        task_to_ds[task] = ds_name
    return task_to_ds


def build_pipelines(cfg, task_to_ds):
    from mmcls.datasets.pipelines import Compose as ClsCompose
    from mmdet.datasets.pipelines import Compose as DetCompose
    from mmseg.datasets.pipelines import Compose as SegCompose

    pipelines = {}
    for task, ds in task_to_ds.items():
        if task == "cls":
            Compose = ClsCompose
        elif task == "det":
            Compose = DetCompose
        elif task == "seg":
            Compose = SegCompose
        else:
            continue

        test_cfg = cfg.data[ds].config.data.get("test", None)
        if test_cfg is None:
            test_cfg = cfg.data[ds].config.data.get("val", None)
        if test_cfg is None or "pipeline" not in test_cfg:
            raise KeyError(f"Cannot find test/val pipeline for dataset '{ds}' (task={task})")

        pipe = Compose(deepcopy(test_cfg["pipeline"]))

        # remove LoadImageFromFile to avoid reading image multiple times
        if hasattr(pipe, "transforms") and len(pipe.transforms) > 0:
            t0 = pipe.transforms[0]
            if t0.__class__.__name__ in ("LoadImageFromFile", "LoadImageFromFileNet", "LoadImageFromWebcam"):
                pipe.transforms.pop(0)

        pipelines[task] = pipe

    return pipelines


def false_collate_fn(pipeline_out: dict):
    img = pipeline_out.get("img", None)
    if img is None:
        raise KeyError("Pipeline output has no key 'img'")

    if isinstance(img, DataContainer):
        img = img.data

    if isinstance(img, list):
        pipeline_out["img"] = [x.unsqueeze(0) for x in img]
    else:
        pipeline_out["img"] = [img.unsqueeze(0)]

    img_metas = pipeline_out.get("img_metas", None)
    if img_metas is None:
        raise KeyError("Pipeline output has no key 'img_metas'")

    if isinstance(img_metas, list):
        pipeline_out["img_metas"] = [m.data if hasattr(m, "data") else m for m in img_metas]
    else:
        pipeline_out["img_metas"] = [img_metas.data if hasattr(img_metas, "data") else img_metas]

    return pipeline_out


def move_batch_to_device(batch: dict, model: torch.nn.Module):
    device = next(model.parameters()).device
    img = batch.get("img", None)
    if img is None:
        return batch

    if isinstance(img, DataContainer):
        img = img.data

    if isinstance(img, list):
        new_img = []
        for x in img:
            if isinstance(x, DataContainer):
                x = x.data
            if torch.is_tensor(x):
                x = x.to(device=device, non_blocking=True)
            new_img.append(x)
        batch["img"] = new_img
    else:
        if torch.is_tensor(img):
            batch["img"] = img.to(device=device, non_blocking=True)

    return batch


@contextmanager
def autocast_ctx(enabled: bool):
    if enabled and torch.cuda.is_available():
        with torch.cuda.amp.autocast(enabled=True):
            yield
    else:
        yield


def build_model(cfg, checkpoint_path, device_str: str):
    if hasattr(cfg.model, "train_cfg") and isinstance(cfg.model.train_cfg, dict):
        cfg.model.train_cfg = {k: {} for k in cfg.model.train_cfg.keys()}

    model = MODELS.build(cfg.model)
    model.eval()

    checkpoint = load_checkpoint(model, checkpoint_path, map_location="cpu")
    if "meta" in checkpoint and "CLASSES" in checkpoint["meta"]:
        model.CLASSES = checkpoint["meta"]["CLASSES"]

    model.to(torch.device(device_str))
    return model


def parse_cls_scores(cls_out):
    out = cls_out
    if isinstance(out, list):
        out = out[0]
    if isinstance(out, dict):
        if "pred_class" in out:
            out = out["pred_class"]
        else:
            out = list(out.values())[0]
    if torch.is_tensor(out):
        out = out.detach().cpu().numpy()
    return np.asarray(out)


def get_seg_classes_from_cfg(cfg, seg_ds_name: str):
    for sp in ["test", "val", "train"]:
        d = cfg.data[seg_ds_name].config.data.get(sp, None)
        if isinstance(d, dict):
            if "classes" in d and d["classes"] is not None:
                return tuple(d["classes"])
            if "dataset_kwargs" in d and isinstance(d["dataset_kwargs"], dict):
                if "classes" in d["dataset_kwargs"] and d["dataset_kwargs"]["classes"] is not None:
                    return tuple(d["dataset_kwargs"]["classes"])
    return None


def get_seg_ignore_index_from_cfg(cfg, seg_ds_name: str, default: int = 255):
    for sp in ["test", "val", "train"]:
        d = cfg.data[seg_ds_name].config.data.get(sp, None)
        if isinstance(d, dict):
            if "ignore_index" in d and d["ignore_index"] is not None:
                return int(d["ignore_index"])
            if "dataset_kwargs" in d and isinstance(d["dataset_kwargs"], dict):
                if "ignore_index" in d["dataset_kwargs"] and d["dataset_kwargs"]["ignore_index"] is not None:
                    return int(d["dataset_kwargs"]["ignore_index"])
    return int(default)


def get_seg_palette_for_output(cfg, seg_ds_name: str):
    classes = get_seg_classes_from_cfg(cfg, seg_ds_name)
    if classes is not None and tuple(classes) == tuple(ISAID_CLASSES):
        return ISAID_VIVID_PALETTE_RGB
    for sp in ["test", "val", "train"]:
        d = cfg.data[seg_ds_name].config.data.get(sp, None)
        if isinstance(d, dict):
            if "palette" in d and d["palette"] is not None:
                return d["palette"]
            if "dataset_kwargs" in d and isinstance(d["dataset_kwargs"], dict) and "palette" in d["dataset_kwargs"]:
                return d["dataset_kwargs"]["palette"]
    # fallback
    return [
        (0, 0, 0), (0, 0, 63), (0, 63, 63), (0, 63, 0),
        (0, 63, 127), (0, 63, 191), (0, 63, 255),
        (0, 127, 63), (0, 127, 127), (0, 0, 127),
        (0, 0, 191), (0, 0, 255), (0, 191, 127),
        (0, 127, 191), (0, 127, 255), (0, 100, 155)
    ]


def render_seg_rgb(seg_map: np.ndarray, palette_rgb, ignore_index: int = 255):
    seg = np.asarray(seg_map).astype(np.int32)
    if ignore_index is not None:
        seg = seg.copy()
        seg[seg == int(ignore_index)] = 0
    palette = np.asarray(palette_rgb, dtype=np.uint8)
    seg[(seg < 0) | (seg >= len(palette))] = 0
    return palette[seg]  # RGB


def draw_seg_overlay(img_bgr_uint8, seg_map, palette_rgb, opacity=0.5, ignore_index: int = 255):
    assert 0 < opacity <= 1.0
    color_rgb = render_seg_rgb(seg_map, palette_rgb, ignore_index=ignore_index)
    color_bgr = color_rgb[..., ::-1].astype(np.float32)
    img = img_bgr_uint8.astype(np.float32)

    seg = np.asarray(seg_map).astype(np.int32)
    if ignore_index is not None:
        seg = seg.copy()
        seg[seg == int(ignore_index)] = 0

    fg = seg > 0
    out = img.copy()
    out[fg] = img[fg] * (1 - opacity) + color_bgr[fg] * opacity
    return np.clip(out, 0, 255).astype(np.uint8)


def save_seg_mask(seg_map: np.ndarray, palette_rgb, out_file: str, ignore_index: int = 255):
    mask_rgb = render_seg_rgb(seg_map, palette_rgb, ignore_index=ignore_index)
    mask_bgr = mask_rgb[..., ::-1]
    imwrite_fast(out_file, mask_bgr)


def _split_bbox_result(det_out):
    if det_out is None:
        return None
    if isinstance(det_out, list) and len(det_out) > 0:
        first = det_out[0]
        if isinstance(first, tuple) and len(first) >= 1:
            return first[0]
        return first
    if isinstance(det_out, tuple) and len(det_out) >= 1:
        return det_out[0]
    return det_out


def det_visualize_and_save(img_bgr, det_out, class_names, out_file, score_thr=0.3):
    """
    Crisp detector visualization (cv2, no resampling):
    - bbox color per class: EXACT user RGB palette -> converted to BGR for cv2
    - label: "class: 56.1" (colon + space, percent scale, 1 decimal)
    - label placed INSIDE bbox top-left
    - label background: dark (semi-transparent) like mmdetection demo
    - label text: white
    """
    if not _HAS_CV2:
        imwrite_fast(out_file, img_bgr)
        return

    bbox_result = _split_bbox_result(det_out)
    if bbox_result is None or not isinstance(bbox_result, (list, tuple)):
        imwrite_fast(out_file, img_bgr)
        return

    out = img_bgr.copy()
    h, w = out.shape[:2]

    # bbox style
    thickness = 2

    # text style (mmdet-like, small & clear)
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    text_thickness = 1
    pad = 1

    # dark label background (semi-transparent)
    bg_color = (0, 0, 0)    # black
    bg_alpha = 0.7         # 0~1, larger => darker

    num_classes = min(len(bbox_result),
                      len(class_names) if class_names else len(bbox_result),
                      10)

    for cls_id in range(num_classes):
        b = bbox_result[cls_id]
        if b is None:
            continue
        b = np.asarray(b)
        if b.size == 0:
            continue

        # filter by score
        if b.shape[1] >= 5:
            b = b[b[:, 4] >= float(score_thr)]
            if b.size == 0:
                continue

        # bbox color: user RGB -> cv2 BGR
        color_bgr = rgb_to_bgr(VISDRONE_COCO10_COLORS_RGB[cls_id])
        cls_name = class_names[cls_id] if class_names and cls_id < len(class_names) else f"class_{cls_id}"

        for row in b:
            x1, y1, x2, y2 = row[:4]
            score = float(row[4]) if row.shape[0] >= 5 else 1.0

            x1i = int(max(0, min(w - 1, round(float(x1)))))
            y1i = int(max(0, min(h - 1, round(float(y1)))))
            x2i = int(max(0, min(w - 1, round(float(x2)))))
            y2i = int(max(0, min(h - 1, round(float(y2)))))

            # draw bbox
            cv2.rectangle(out, (x1i, y1i), (x2i, y2i), color_bgr,
                          thickness=thickness, lineType=cv2.LINE_AA)

            # label string: percent, 1 decimal, colon + space
            score_pct = score * 100.0
            label = f"{cls_name}: {score_pct:.1f}"

            (tw, th), base = cv2.getTextSize(label, font_face, font_scale, text_thickness)

            # label box INSIDE bbox top-left
            x0 = x1i
            y0 = y1i

            # label box size
            box_w = tw + pad * 2
            box_h = th + base + pad * 2

            x1_bg = min(w, x0 + box_w)
            y1_bg = min(h, y0 + box_h)

            # If bbox is too narrow, still clamp inside image
            if x1_bg <= x0 or y1_bg <= y0:
                continue

            # Semi-transparent dark background on ROI
            roi = out[y0:y1_bg, x0:x1_bg]
            dark = np.zeros_like(roi, dtype=np.uint8)
            dark[:] = bg_color
            # out = dark*alpha + roi*(1-alpha)
            roi_blend = cv2.addWeighted(dark, bg_alpha, roi, 1.0 - bg_alpha, 0.0)
            out[y0:y1_bg, x0:x1_bg] = roi_blend

            # Put white text on top (inside the dark box)
            text_x = x0 + pad
            text_y = y0 + pad + th  # baseline-ish
            cv2.putText(out, label, (text_x, text_y),
                        font_face, font_scale, (255, 255, 255),
                        thickness=text_thickness, lineType=cv2.LINE_AA)

    imwrite_fast(out_file, out)



def make_pipeline_inputs(image_path: str, img_bgr_uint8: np.ndarray):
    filename = str(image_path)
    return dict(
        img_info=dict(filename=osp.basename(filename)),
        ori_filename=osp.basename(filename),
        filename=filename,
        img=img_bgr_uint8,
        img_shape=img_bgr_uint8.shape,
        ori_shape=img_bgr_uint8.shape,
        img_fields=["img"],
        img_prefix=None
    )


@torch.inference_mode()
def run_one_image(model, pipelines, tasks, task_to_ds, cfg,
                  image_path: str, results_root: str,
                  det_score_thr=0.3, seg_opacity=0.5, topk=5,
                  amp_enabled=False, amp_all=False):
    p = Path(image_path)
    stem = p.stem
    ext = p.suffix.lower()

    # keep your existing behavior: one folder per image stem
    img_out_dir = ensure_dir(osp.join(results_root, stem))

    det_out_path = osp.join(img_out_dir, f"{stem}_det_output{ext}")
    seg_out_path = osp.join(img_out_dir, f"{stem}_seg_output{ext}")
    seg_mask_out_path = osp.join(img_out_dir, f"{stem}_seg_output_mask{ext}")
    cls_out_path = osp.join(img_out_dir, f"{stem}_cls_output.txt")

    ori_img = mmcv.imread(str(image_path))  # BGR uint8

    timing = {"total": 0.0, "cls": None, "det": None, "seg": None}
    use_cuda = next(model.parameters()).is_cuda
    if use_cuda:
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    base_inputs = make_pipeline_inputs(str(image_path), ori_img)

    def amp_for(task_name: str) -> bool:
        if not amp_enabled:
            return False
        if amp_all:
            return True
        return task_name == "cls"

    # CLS
    if "cls" in tasks:
        if use_cuda:
            torch.cuda.synchronize()
        ts = time.perf_counter()

        data_in = deepcopy(base_inputs)
        data_in["img"] = ori_img.copy()
        out = pipelines["cls"](data_in)
        out = false_collate_fn(out)
        out = move_batch_to_device(out, model)

        with autocast_ctx(amp_for("cls")):
            cls_out = model.forward_test("cls", **out)

        scores = parse_cls_scores(cls_out)
        cls_ds = task_to_ds.get("cls", "resisc")
        class_names = None
        if hasattr(model, "CLASSES") and isinstance(model.CLASSES, dict):
            class_names = model.CLASSES.get(cls_ds, None)
        if class_names is None:
            class_names = [f"class_{i}" for i in range(scores.shape[0])]

        topk_ = min(int(topk), scores.shape[0])
        idx = np.argsort(scores)[::-1]

        lines = [
            f"image: {p.name}",
            f"top1: {class_names[int(idx[0])]}  score={float(scores[idx[0]]):.6f}",
            "",
            f"top{topk_}:"
        ]
        for r in range(topk_):
            i = int(idx[r])
            lines.append(f"{r+1:02d}. {class_names[i]}  score={float(scores[i]):.6f}")

        with open(cls_out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if use_cuda:
            torch.cuda.synchronize()
        timing["cls"] = time.perf_counter() - ts

    # SEG
    if "seg" in tasks:
        if use_cuda:
            torch.cuda.synchronize()
        ts = time.perf_counter()

        data_in = deepcopy(base_inputs)
        data_in["img"] = ori_img.copy()
        out = pipelines["seg"](data_in)
        out = false_collate_fn(out)
        out = move_batch_to_device(out, model)

        try:
            with autocast_ctx(amp_for("seg")):
                seg_out = model.forward_test("seg", **out)
        except RuntimeError as e:
            msg = str(e)
            if "ms_deform_attn_forward_cuda" in msg and "Half" in msg:
                print("[Warn] seg FP16 not supported by your mmcv ops; fallback to FP32 for seg.")
                with autocast_ctx(False):
                    seg_out = model.forward_test("seg", **out)
            else:
                raise

        seg_map = seg_out[0] if isinstance(seg_out, list) else seg_out
        seg_map = np.asarray(seg_map)

        seg_ds = task_to_ds.get("seg", "isaid")
        palette = get_seg_palette_for_output(cfg, seg_ds)
        ignore_index = get_seg_ignore_index_from_cfg(cfg, seg_ds, default=255)

        overlay = draw_seg_overlay(ori_img, seg_map, palette, opacity=seg_opacity, ignore_index=ignore_index)
        imwrite_fast(seg_out_path, overlay)
        save_seg_mask(seg_map, palette, seg_mask_out_path, ignore_index=ignore_index)

        if use_cuda:
            torch.cuda.synchronize()
        timing["seg"] = time.perf_counter() - ts

    # DET
    if "det" in tasks:
        if use_cuda:
            torch.cuda.synchronize()
        ts = time.perf_counter()

        data_in = deepcopy(base_inputs)
        data_in["img"] = ori_img.copy()
        out = pipelines["det"](data_in)
        out = false_collate_fn(out)
        out = move_batch_to_device(out, model)

        try:
            with autocast_ctx(amp_for("det")):
                det_out = model.forward_test("det", rescale=True, **out)
        except RuntimeError as e:
            msg = str(e)
            if "ms_deform_attn_forward_cuda" in msg and "Half" in msg:
                print("[Warn] det FP16 not supported by your mmcv ops; fallback to FP32 for det.")
                with autocast_ctx(False):
                    det_out = model.forward_test("det", rescale=True, **out)
            else:
                raise

        class_names = list(VISDRONE2019_CLASSES)
        det_visualize_and_save(ori_img, det_out, class_names, det_out_path, score_thr=det_score_thr)

        if use_cuda:
            torch.cuda.synchronize()
        timing["det"] = time.perf_counter() - ts

    if use_cuda:
        torch.cuda.synchronize()
    timing["total"] = time.perf_counter() - t0
    return timing, img_out_dir


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg = replace_cfg_vals(cfg)
    update_data_root(cfg)

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    setup_multi_processes(cfg)

    device_str = select_device(args.device, args.gpu_id)
    use_cuda = device_str.startswith("cuda")

    if use_cuda and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if cfg.get("cudnn_benchmark", False) and use_cuda:
        torch.backends.cudnn.benchmark = True

    # avoid loading pretrained during inference
    if "pretrained" in cfg.model:
        cfg.model.pretrained = None
    elif "backbone" in cfg.model and isinstance(cfg.model.backbone, dict) and "init_cfg" in cfg.model.backbone:
        cfg.model.backbone.init_cfg = None

    ensure_loaded_data_cfg(cfg)

    task_to_ds = build_task_to_dataset(cfg)
    pipelines = build_pipelines(cfg, task_to_ds)

    model = build_model(cfg, args.checkpoint, device_str)

    results_root = ensure_dir(str(PROJECT_ROOT / args.results_dir))

    image_paths = list_images(args.input, args.recursive)
    if len(image_paths) == 0:
        raise RuntimeError(f"No images found in: {args.input}")

    amp_enabled = bool((args.amp or args.amp_all) and use_cuda)
    amp_all = bool(args.amp_all and use_cuda)

    print(f"[Project] {PROJECT_ROOT}")
    print(f"[Device ] {device_str} | AMP={'ON' if amp_enabled else 'OFF'} | AMP_ALL={'ON' if amp_all else 'OFF'} | TF32={'ON' if (use_cuda and args.tf32) else 'OFF'}")
    print(f"[Tasks  ] {args.tasks}")
    print(f"[Input  ] {args.input}  (found {len(image_paths)} images)")
    print(f"[Output ] {results_root}")
    print(f"[IO     ] FAST_PNG_COMPRESSION={FAST_PNG_COMPRESSION} (lower=>faster, larger files)")
    print("-" * 70)

    all_total = []
    for idx, img_path in enumerate(image_paths, 1):
        timing, saved_dir = run_one_image(
            model=model,
            pipelines=pipelines,
            tasks=args.tasks,
            task_to_ds=task_to_ds,
            cfg=cfg,
            image_path=img_path,
            results_root=results_root,
            det_score_thr=args.score_thr,
            seg_opacity=args.seg_opacity,
            topk=args.topk,
            amp_enabled=amp_enabled,
            amp_all=amp_all
        )

        all_total.append(timing["total"])
        parts = []
        for t in ["cls", "det", "seg"]:
            if timing[t] is not None:
                parts.append(f"{t}={timing[t]*1000:.1f}ms")
        parts_str = ", ".join(parts) if parts else "no task ran?"

        print(f"[{idx:04d}/{len(image_paths):04d}] {osp.basename(img_path)}")
        print(f"  time: total={timing['total']*1000:.1f}ms, {parts_str}")
        print(f"  saved to: {saved_dir}")
        print("-" * 70)

    all_total = np.asarray(all_total, dtype=np.float64)
    avg = float(all_total.mean()) if all_total.size else 0.0
    p50 = float(np.percentile(all_total, 50)) if all_total.size else 0.0
    p90 = float(np.percentile(all_total, 90)) if all_total.size else 0.0

    print("Done.")
    print(f"Images: {len(image_paths)}")
    print(f"Avg total time/image: {avg*1000:.1f}ms | P50: {p50*1000:.1f}ms | P90: {p90*1000:.1f}ms")
    print(f"Results root: {results_root}")


if __name__ == "__main__":
    main()
