from pathlib import Path
import importlib
import numpy as np

import torch
from torch import Tensor
import torchvision.transforms as T

import mmcv
from mmcv import Config, imread
from mmdet.models import build_backbone

from draw_featmap import draw_featmap



CFG_PATH = "work_dirs/dmtl-det/dmtl-det.py"
CKPT_PATH = "work_dirs/dmtl-det/best_visdrone_bbox_mAP_iter_100000.pth"
IMG_ROOT = "data/VisDrone2019/img_dir/test"
OUTPUT_DIR = "work_dirs/heatmaps/dmtl-det"
RECURSIVE = True
KEEP_RELATIVE_SUBDIR = True
TOPK = 20
CELL_SIZE = 256
DEVICE = "cuda:0"


def import_custom_imports(cfg: Config):
    ci = cfg.get("custom_imports", None)
    if not ci:
        return
    imports = ci.get("imports", None)
    if not imports:
        return
    if isinstance(imports, str):
        imports = [imports]
    for m in imports:
        importlib.import_module(m)


def get_mean_std_from_cfg(cfg: Config):
    inc = cfg.get("img_norm_cfg", None)
    if isinstance(inc, dict) and "mean" in inc and "std" in inc:
        return inc["mean"], inc["std"]
    return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def preprocess_image(img: np.ndarray, mean: list, std: list, device: torch.device) -> Tensor:
    img = np.float32(img)
    if float(np.max(mean)) <= 1.5:
        img = img / 255.0

    preprocessing = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])
    return preprocessing(img.copy()).unsqueeze(0).to(device)


def select_sub_fig(whole_fig, index, cell=CELL_SIZE):
    h, w, _ = whole_fig.shape
    num_h, num_w = int(h / cell), int(w / cell)
    assert index < num_h * num_w
    index_0 = index // num_w
    index_1 = index % num_w
    return whole_fig[index_0 * cell: (index_0 + 1) * cell,
                     index_1 * cell: (index_1 + 1) * cell]


def compute_arrangement(topk: int):
    cols = 5
    rows = int(np.ceil(topk / cols))
    return (rows, cols)


@torch.no_grad()
def get_one_img_featmap(model, image, mean, std, device, topk=20):
    input_tensor = preprocess_image(image, mean=mean, std=std, device=device)
    feat = model(input_tensor)

    out_feat_maps = []
    arrangement = compute_arrangement(topk)

    if not isinstance(feat, (list, tuple)):
        feat = [feat]

    for lvl in range(len(feat)):
        lvl_feat_map_list = []

        drawn_img = draw_featmap(
            feat[lvl][0],
            image,
            channel_reduction=None,
            topk=topk,
            arrangement=arrangement,
            resize_shape=(CELL_SIZE, CELL_SIZE),
            with_text=False,
        )
        lvl_feat_map_list.append(drawn_img)

        for k in range(topk):
            lvl_feat_map_list.append(select_sub_fig(drawn_img, k, cell=CELL_SIZE))

        out_feat_maps.append(lvl_feat_map_list)

    return out_feat_maps


def guess_backbone_prefix(state_dict: dict):
    keys = list(state_dict.keys())
    norm_keys = []
    for k in keys:
        norm_keys.append(k[len("module."):] if k.startswith("module.") else k)

    from collections import Counter
    c = Counter()
    for k in norm_keys:
        idx = k.find("backbone.")
        if idx != -1:
            c[k[:idx]] += 1
    if not c:
        return None
    return c.most_common(1)[0][0]


def extract_backbone_state_dict(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)

    prefix = guess_backbone_prefix(sd)
    if prefix is None:
        raise RuntimeError("checkpoint find no 'backbone.'")

    out = {}
    for k, v in sd.items():
        kk = k[len("module."):] if k.startswith("module.") else k
        if kk.startswith(prefix + "backbone."):
            out[kk[len(prefix + "backbone."):]] = v
    return out


def iter_images(img_root: str, recursive: bool = True):
    root = Path(img_root)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    it = root.rglob("*") if recursive else root.glob("*")
    for p in it:
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def save_featmaps(featmaps, img_path: Path, img_root: Path, out_root: Path):
    img_path = Path(img_path)
    if KEEP_RELATIVE_SUBDIR:
        rel_parent = img_path.parent.relative_to(img_root)
        folder_path = out_root / rel_parent / img_path.stem
    else:
        folder_path = out_root / img_path.stem

    folder_path.mkdir(parents=True, exist_ok=True)

    for lvl, lvl_featmaps in enumerate(featmaps):
        for k, featmap in enumerate(lvl_featmaps):
            out_path = folder_path / f"level_{lvl}_num_{k}.png"
            mmcv.imwrite(featmap[:, :, ::-1], str(out_path))


if __name__ == "__main__":
    device = torch.device(DEVICE if (DEVICE != "cpu" and torch.cuda.is_available()) else "cpu")
    print(f"[INFO] device = {device}")

    cfg = Config.fromfile(CFG_PATH)
    print(f"[INFO] custom_imports = {cfg.get('custom_imports', None)}")
    import_custom_imports(cfg)

    # build backbone
    backbone_cfg = cfg.model.backbone
    backbone = build_backbone(backbone_cfg)
    if backbone is None:
        raise RuntimeError("build_backbone = None")
    backbone.to(device).eval()
    print(f"[INFO] backbone = {backbone.__class__.__name__}")

    # load backbone weights
    bb_sd = extract_backbone_state_dict(CKPT_PATH)
    ret = backbone.load_state_dict(bb_sd, strict=False)
    print(f"[INFO] load_state_dict = {ret}")

    mean, std = get_mean_std_from_cfg(cfg)

    img_root = Path(IMG_ROOT)
    out_root = Path(OUTPUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] IMG_ROOT = {img_root}")
    print(f"[INFO] OUTPUT_DIR = {out_root}")
    print(f"[INFO] RECURSIVE = {RECURSIVE}, KEEP_RELATIVE_SUBDIR = {KEEP_RELATIVE_SUBDIR}")

    paths = list(iter_images(str(img_root), recursive=RECURSIVE))
    print(f"[INFO] num_images = {len(paths)}")

    for idx, p in enumerate(paths):
        img = imread(str(p))  # BGR
        featmaps = get_one_img_featmap(backbone, img, mean, std, device, topk=TOPK)
        save_featmaps(featmaps, p, img_root, out_root)

        if (idx + 1) % 50 == 0:
            print(f"[INFO] processed {idx+1}/{len(paths)}")
