# tools/convert_isaid_labels_to_color.py
# -*- coding: utf-8 -*-
import argparse
import os
import os.path as osp
from pathlib import Path

import numpy as np

# Try PIL first (best for paletted PNG / indexed images)
try:
    from PIL import Image
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

# Fallback to cv2 if PIL not available
try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert iSAID single-channel label maps to vivid RGB color masks."
    )
    parser.add_argument("--input", "-i", required=True,
                        help="Input label file OR folder containing label files.")
    parser.add_argument("--output", "-o", required=True,
                        help="Output folder to save colored masks. Will be created if not exists.")
    parser.add_argument("--recursive", action="store_true",
                        help="If input is a folder, search recursively.")
    parser.add_argument("--ignore-index", type=int, default=255,
                        help="Ignore index value in label map (default: 255). Will be treated as background.")
    parser.add_argument("--suffix", type=str, default="",
                        help="Optional suffix added before extension in output filename. "
                             "E.g. '_color' -> xxx_color.png. Default '' keeps same name.")
    parser.add_argument("--force-png", action="store_true",
                        help="Force output extension to .png (recommended).")
    parser.add_argument("--verbose", action="store_true",
                        help="Print more logs.")
    return parser.parse_args()


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def list_label_files(input_path: str, recursive: bool):
    p = Path(input_path)
    if p.is_file():
        return [p]

    if not p.is_dir():
        raise FileNotFoundError(f"Input path not found: {p}")

    if recursive:
        files = [x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in IMG_EXTS]
    else:
        files = [x for x in p.glob("*") if x.is_file() and x.suffix.lower() in IMG_EXTS]

    return sorted(files, key=lambda x: str(x))


def read_label_as_index_map(path: Path) -> np.ndarray:
    """
    Read label image as an index map (H, W), dtype int32.
    Supports:
      - Grayscale L/16-bit
      - Paletted PNG (mode P): returns indices directly
      - If accidentally RGB: will convert to grayscale (best effort)
    """
    if PIL_AVAILABLE:
        with Image.open(path) as im:
            # For paletted PNG, np.array(im) gives indices (0..255)
            arr = np.array(im)
            # Some formats may give (H,W,3) if already converted to RGB; fallback to grayscale
            if arr.ndim == 3:
                # Best-effort: take first channel (common when label was stored as RGB but actually indexed)
                arr = arr[:, :, 0]
            return arr.astype(np.int32)

    if CV2_AVAILABLE:
        # cv2 reads paletted PNG as BGR sometimes; use unchanged.
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise RuntimeError(f"Failed to read: {path}")
        if arr.ndim == 3:
            # Take first channel as best effort
            arr = arr[:, :, 0]
        return arr.astype(np.int32)

    raise RuntimeError("Neither PIL nor cv2 is available to read images.")


def index_map_to_rgb(label: np.ndarray, palette_rgb, ignore_index: int = 255) -> np.ndarray:
    """
    label: (H,W) int
    returns rgb: (H,W,3) uint8
    Rules:
      - ignore_index -> background (0)
      - out-of-range -> background (0)
    """
    label = np.asarray(label).astype(np.int32)

    # Treat ignore as background
    if ignore_index is not None:
        label = label.copy()
        label[label == int(ignore_index)] = 0

    palette = np.asarray(palette_rgb, dtype=np.uint8)

    # clamp invalid ids to 0
    invalid = (label < 0) | (label >= len(palette))
    if np.any(invalid):
        label = label.copy()
        label[invalid] = 0

    rgb = palette[label]  # (H,W,3)
    return rgb.astype(np.uint8)


def save_rgb(path: Path, rgb: np.ndarray):
    """
    Save RGB uint8 image.
    Prefer PIL (writes correct RGB). cv2 expects BGR.
    """
    if PIL_AVAILABLE:
        Image.fromarray(rgb, mode="RGB").save(str(path))
        return

    if CV2_AVAILABLE:
        bgr = rgb[:, :, ::-1]
        cv2.imwrite(str(path), bgr)
        return

    raise RuntimeError("Neither PIL nor cv2 is available to write images.")


def build_output_path(in_file: Path, in_root: Path, out_root: Path,
                      suffix: str, force_png: bool) -> Path:
    rel = in_file.relative_to(in_root) if in_root.is_dir() else in_file.name
    rel = Path(rel)

    out_dir = out_root / rel.parent
    ensure_dir(str(out_dir))

    stem = rel.stem
    ext = ".png" if force_png else rel.suffix
    out_name = f"{stem}{suffix}{ext}"
    return out_dir / out_name


def main():
    args = parse_args()

    if not PIL_AVAILABLE and not CV2_AVAILABLE:
        raise RuntimeError("Need Pillow or OpenCV to run this script.")

    in_path = Path(args.input)
    out_root = Path(args.output)
    ensure_dir(str(out_root))

    files = list_label_files(args.input, args.recursive)
    if len(files) == 0:
        raise RuntimeError(f"No label files found in: {args.input}")

    in_root = in_path if in_path.is_dir() else in_path.parent

    palette = ISAID_VIVID_PALETTE_RGB
    ignore_index = args.ignore_index

    print(f"[Input ] {in_path}  (found {len(files)} files)")
    print(f"[Output] {out_root}")
    print(f"[Mode  ] recursive={args.recursive}, ignore_index={ignore_index}, suffix='{args.suffix}', force_png={args.force_png}")
    print("-" * 80)

    n_ok, n_fail = 0, 0

    for i, f in enumerate(files, 1):
        try:
            label = read_label_as_index_map(f)
            rgb = index_map_to_rgb(label, palette, ignore_index=ignore_index)
            out_file = build_output_path(f, in_root, out_root, args.suffix, args.force_png)
            save_rgb(out_file, rgb)
            n_ok += 1
            if args.verbose:
                print(f"[{i:05d}/{len(files):05d}] OK  {f} -> {out_file}")
        except Exception as e:
            n_fail += 1
            print(f"[{i:05d}/{len(files):05d}] FAIL {f} | {type(e).__name__}: {e}")

    print("-" * 80)
    print(f"Done. Success: {n_ok}, Failed: {n_fail}")
    print("Palette (index -> class -> RGB):")
    for idx, (cls_name, rgb) in enumerate(zip(ISAID_CLASSES, ISAID_VIVID_PALETTE_RGB)):
        print(f"  {idx:02d}  {cls_name:20s}  {tuple(rgb)}")


if __name__ == "__main__":
    main()
