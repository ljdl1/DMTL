import argparse
import logging
import os.path as osp
import sys
import warnings
from typing import Dict, List, Tuple

import torch

# -----------------------------------------------------------------------------
# 0) Ensure project root is in sys.path (tools/ -> project root)
# -----------------------------------------------------------------------------
PROJECT_ROOT = osp.abspath(osp.join(osp.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# -----------------------------------------------------------------------------
# 1) Hard quiet mode (suppress INFO logs even if libraries set their own handlers)
# -----------------------------------------------------------------------------
def _hard_quiet_mode(allow_info: bool, suppress_warnings: bool):
    """
    Make output extremely quiet:
    - disable INFO/DEBUG logs globally (unless allow_info=True)
    - set all known loggers/handlers >= WARNING
    - optionally filter noisy warnings
    """
    # Reset root logging config (force=True is available in Python>=3.8)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )

    if not allow_info:
        # Disable all logs with severity <= INFO (DEBUG + INFO)
        logging.disable(logging.INFO)
    else:
        logging.disable(logging.NOTSET)

    # Raise levels for common OpenMMLab loggers (and any existing logger handlers)
    for name in ["mmcv", "mmdet", "mmseg", "mmengine", "root"]:
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        for h in lg.handlers:
            h.setLevel(logging.WARNING)

    # Also try to elevate all existing loggers/handlers (some libs create their own)
    for name in list(logging.root.manager.loggerDict.keys()):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        for h in lg.handlers:
            h.setLevel(logging.WARNING)

    if suppress_warnings:
        # ptflops/mmcv flops_counter: repeated attrs warning
        warnings.filterwarnings(
            "ignore",
            message=r"variables __flops__ or __params__ are already defined.*",
            category=UserWarning,
        )
        # PyTorch/mmdet future warnings (do not affect FLOPs/Params results)
        warnings.filterwarnings(
            "ignore",
            message=r"__floordiv__ is deprecated.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"torch\.meshgrid: in an upcoming release.*",
            category=UserWarning,
        )


def _cleanup_ptflops_attrs(module: torch.nn.Module):
    """
    mmcv/ptflops will attach __flops__/__params__/__batch_counter__ to modules.
    When you call flops multiple times on same model, it becomes noisy and can interfere.
    Clean them before each run.
    """
    for m in module.modules():
        for attr in ["__flops__", "__params__", "__batch_counter__"]:
            if hasattr(m, attr):
                try:
                    delattr(m, attr)
                except Exception:
                    pass


def _try_import_mmcv_flops():
    """
    get_model_complexity_info location differs across mmcv versions.
    """
    try:
        from mmcv.cnn import get_model_complexity_info  # type: ignore
        return get_model_complexity_info
    except Exception:
        from mmcv.cnn.utils.flops_counter import get_model_complexity_info  # type: ignore
        return get_model_complexity_info


def _format_count(num: float) -> str:
    num = float(num)
    if num >= 1e9:
        return f"{num/1e9:.3f}B"
    if num >= 1e6:
        return f"{num/1e6:.3f}M"
    if num >= 1e3:
        return f"{num/1e3:.3f}K"
    return f"{num:.0f}"


def _format_flops(num: float) -> str:
    num = float(num)
    if num >= 1e9:
        return f"{num/1e9:.3f} GFLOPs"
    if num >= 1e6:
        return f"{num/1e6:.3f} MFLOPs"
    if num >= 1e3:
        return f"{num/1e3:.3f} KFLOPs"
    return f"{num:.0f} FLOPs"


def _parse_hw(s: str) -> Tuple[int, int]:
    """
    Parse input resolution:
    - "640" -> (640,640)
    - "640x800" -> (640,800)
    """
    s = s.lower().strip()
    if "x" in s:
        h, w = s.split("x", 1)
        return int(h), int(w)
    v = int(s)
    return v, v


def _build_img_metas(batch_size: int, h: int, w: int) -> List[Dict]:
    """
    Minimal img_metas for det/seg forward.
    """
    metas = []
    for _ in range(batch_size):
        metas.append(
            dict(
                ori_shape=(h, w, 3),
                img_shape=(h, w, 3),
                pad_shape=(h, w, 3),
                scale_factor=1.0,
                flip=False,
                flip_direction=None,
                batch_input_shape=(h, w),
            )
        )
    return metas


def _strip_pretrained_in_cfg(cfg_model: Dict):
    """
    To avoid downloading pretrained weights, remove backbone.pretrained/init_cfg by default.
    This does NOT affect FLOPs/Params (structure unchanged).
    """
    if isinstance(cfg_model, dict) and "backbone" in cfg_model and isinstance(cfg_model["backbone"], dict):
        bb = cfg_model["backbone"]
        bb.pop("pretrained", None)
        bb.pop("init_cfg", None)


# -----------------------------------------------------------------------------
# 2) FLOPs wrappers (count network forward, avoid heavy postprocess if possible)
# -----------------------------------------------------------------------------
class BBNeckWrapper(torch.nn.Module):
    """F_bbneck: only run backbone+neck (extract_feat)."""
    def __init__(self, mtl_model: torch.nn.Module):
        super().__init__()
        self.m = mtl_model

    def forward(self, img: torch.Tensor):
        neck_feat, backbone_feat = self.m.extract_feat(img)
        return neck_feat, backbone_feat


class ClsWrapper(torch.nn.Module):
    """F_task_full(cls): extract_feat + cls_head (no softmax/post_process)."""
    def __init__(self, mtl_model: torch.nn.Module):
        super().__init__()
        self.m = mtl_model

    def forward(self, img: torch.Tensor):
        neck_feat, backbone_feat = self.m.extract_feat(img)
        out = self.m.cls_head.simple_test(
            neck_feat,
            backbone_feat,
            shared_encoder=self.m.shared_encoder,
            softmax=False,
            post_process=False,
        )
        return out


class DetWrapper(torch.nn.Module):
    """F_task_full(det): extract_feat + bbox_head.forward (no decode/bbox2result)."""
    def __init__(self, mtl_model: torch.nn.Module):
        super().__init__()
        self.m = mtl_model

    def forward(self, img: torch.Tensor):
        b, _, h, w = img.shape
        img_metas = _build_img_metas(b, h, w)
        feats = self.m.extract_feat(img)[0]  # neck feats
        # Your repo's interface: forward(shared_encoder, feats, img_metas)
        outs = self.m.bbox_head.forward(self.m.shared_encoder, feats, img_metas)
        return outs


class SegWrapper(torch.nn.Module):
    """F_task_full(seg): extract_feat + seg_head.forward_test (logits)."""
    def __init__(self, mtl_model: torch.nn.Module):
        super().__init__()
        self.m = mtl_model

    def forward(self, img: torch.Tensor):
        b, _, h, w = img.shape
        img_metas = _build_img_metas(b, h, w)
        neck_feat, backbone_feat = self.m.extract_feat(img)
        seg_logit = self.m.seg_head.forward_test(
            neck_feat, backbone_feat, img_metas, self.m.shared_encoder
        )
        return seg_logit


def _compute_flops_params(
    wrapper: torch.nn.Module,
    input_hw: Tuple[int, int],
    device: torch.device,
) -> Tuple[float, float]:
    """
    Return numeric (flops, params) for wrapper.
    NOTE: params returned by flops_counter is "params involved in forward path",
          not necessarily the total params of the whole MTL model.
    """
    get_model_complexity_info = _try_import_mmcv_flops()
    h, w = input_hw
    wrapper = wrapper.to(device).eval()
    _cleanup_ptflops_attrs(wrapper)

    flops, params = get_model_complexity_info(
        wrapper,
        input_shape=(3, h, w),
        as_strings=False,
        print_per_layer_stat=False,
    )
    return float(flops), float(params)


# -----------------------------------------------------------------------------
# 3) CLI
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser("Get Params/FLOPs for this repo's MTL model")

    # ------------------- ### USER CHANGE ### -------------------
    parser.add_argument("config", help="Path to config (quote it if contains '&')")
    parser.add_argument("--checkpoint", default=None, help="Optional: checkpoint path")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 / cpu")

    # Quiet controls (default: very quiet)
    parser.add_argument("--allow-info", action="store_true",
                        help="Allow INFO logs (NOT recommended). Default: suppress INFO aggressively.")
    parser.add_argument("--no-suppress-warnings", action="store_true",
                        help="Do NOT filter noisy warnings. Default: filter common noisy warnings.")

    # init_weights control (default OFF to avoid mmcv init INFO spam)
    parser.add_argument("--do-init-weights", action="store_true",
                        help="Call model.init_weights(). Default: OFF (not needed for FLOPs/Params).")

    parser.add_argument("--keep-init-cfg", action="store_true",
                        help="Keep backbone init_cfg/pretrained (default strips to avoid downloads).")

    parser.add_argument("--count-nonzero", action="store_true",
                        help="If checkpoint is provided, count non-zero params (for sparsity reports).")

    # Input sizes (edit defaults if you want paper-specific settings)
    parser.add_argument("--cls-size", default="224", help="cls input size: 224 or 224x224")
    parser.add_argument("--det-size", default="640", help="det input size: 640 or 640x640")
    parser.add_argument("--seg-size", default="896", help="seg input size: 896 or 896x896, etc.")

    parser.add_argument("--tasks", nargs="+", default=["cls", "det", "seg"],
                        help="Tasks to compute: cls det seg (subset allowed)")

    # E[F] weights (override cfg.strategy.p)
    parser.add_argument("--p", nargs="+", type=float, default=None,
                        help="Override sampling weights, aligned with --tasks, e.g. --p 1 1 1")

    # Joint inference (share bb+neck once)
    parser.add_argument("--joint-size", default=None,
                        help="If set, compute F_joint(bbshare) at unified size, e.g. 640 or 640x640")
    parser.add_argument("--joint-tasks", nargs="+", default=["cls", "det", "seg"],
                        help="Tasks included in joint inference, default cls det seg")
    # ------------------- ### USER CHANGE ### -------------------

    return parser.parse_args()


# -----------------------------------------------------------------------------
# 4) Main
# -----------------------------------------------------------------------------
def main():
    args = parse_args()

    # Apply ultra-quiet mode FIRST (before importing OpenMMLab which may configure loggers)
    _hard_quiet_mode(
        allow_info=bool(args.allow_info),
        suppress_warnings=not bool(args.no_suppress_warnings),
    )

    # device fallback
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] CUDA not available, fall back to CPU (requested device={args.device})")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # Delayed imports (after quiet mode)
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmcv.cnn import MODELS
    from mmcv.runner import load_checkpoint

    from mmdet.utils import replace_cfg_vals
    from mtl.data.build import load_data_cfg

    # Apply quiet mode again (some libs reset handlers on import)
    _hard_quiet_mode(
        allow_info=bool(args.allow_info),
        suppress_warnings=not bool(args.no_suppress_warnings),
    )

    # 1) load cfg (aligned with your tools/train.py path)
    cfg = Config.fromfile(args.config)
    cfg = replace_cfg_vals(cfg)
    load_data_cfg(cfg)

    if cfg.get("custom_imports", None):
        import_modules_from_strings(**cfg.custom_imports)

    if not args.keep_init_cfg:
        _strip_pretrained_in_cfg(cfg.model)

    # 2) build model
    model = MODELS.build(cfg.model)

    # 3) IMPORTANT: default OFF to avoid init_weights INFO spam (and not needed for FLOPs/Params)
    if args.do_init_weights:
        # Even if allow_info=False, our hard quiet mode disables INFO, so it should stay quiet.
        model.init_weights()

    # 4) optional checkpoint
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, map_location="cpu", strict=False)

    model = model.to(device).eval()

    # 5) params (static)
    total_params_all = sum(p.numel() for p in model.parameters())
    total_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "=" * 80)
    print("MTL Params/FLOPs report")
    print("=" * 80)
    print(f"Config:      {args.config}")
    print(f"Checkpoint:  {args.checkpoint if args.checkpoint else '(None)'}")
    print(f"Device:      {device}")
    print("-" * 80)
    print(f"Params(trainable): {total_params_trainable:,}  ({_format_count(total_params_trainable)})")
    print(f"Params(all):       {total_params_all:,}        ({_format_count(total_params_all)})")

    # 6) non-zero params (only meaningful for unstructured pruning / sparsity)
    if args.count_nonzero and args.checkpoint:
        nonzero = 0
        total = 0
        with torch.no_grad():
            for p in model.parameters():
                t = p.detach()
                total += t.numel()
                nonzero += int((t != 0).sum().item())
        ratio = nonzero / max(total, 1)
        print(f"Non-zero Params:   {nonzero:,} / {total:,}  (ratio={ratio:.4f})")
        print("NOTE: non-zero only reflects sparsity. Dense Params/FLOPs remain unchanged unless structure changes.")
    print("-" * 80)

    # 7) sizes
    task_hw = {
        "cls": _parse_hw(args.cls_size),
        "det": _parse_hw(args.det_size),
        "seg": _parse_hw(args.seg_size),
    }

    wrapper_map = {
        "cls": ClsWrapper,
        "det": DetWrapper,
        "seg": SegWrapper,
    }

    results: Dict[str, Dict] = {}

    print("Single-task FLOPs (network forward, minimal postprocess):")
    for t in args.tasks:
        if t not in wrapper_map:
            raise ValueError(f"Unknown task: {t}. Expected one of: cls det seg")
        hw = task_hw[t]

        bb_flops, _ = _compute_flops_params(BBNeckWrapper(model), hw, device)
        full_flops, _ = _compute_flops_params(wrapper_map[t](model), hw, device)

        results[t] = dict(
            input_hw=hw,
            F_bbneck=bb_flops,
            F_task_full=full_flops,
            F_task_head_only=max(full_flops - bb_flops, 0.0),
        )

        print(
            f"  [{t}] input={hw[0]}x{hw[1]} | "
            f"F_task_full={_format_flops(full_flops)} | "
            f"F_bbneck={_format_flops(bb_flops)} | "
            f"F_head_only≈{_format_flops(results[t]['F_task_head_only'])}"
        )

    # 8) E[F]
    p = None
    if args.p is not None:
        if len(args.p) != len(args.tasks):
            raise ValueError("--p length must match --tasks length, e.g. tasks=cls det seg => --p 1 1 1")
        p = {t: float(w) for t, w in zip(args.tasks, args.p)}
    else:
        # try cfg.strategy.p (assume order [cls, det, seg] as in your config)
        if hasattr(cfg, "strategy") and isinstance(cfg.strategy, dict) and "p" in cfg.strategy:
            cfg_p = list(cfg.strategy["p"])
            if len(cfg_p) == 3:
                base_order = ["cls", "det", "seg"]
                p = {base_order[i]: float(cfg_p[i]) for i in range(3)}

    print("-" * 80)
    if p is not None:
        weights = [p.get(t, 0.0) for t in args.tasks]
        s = sum(weights)
        if s > 0:
            E = 0.0
            for t in args.tasks:
                E += (p.get(t, 0.0) / s) * results[t]["F_task_full"]
            print(f"E[F] (avg FLOPs per iter, normalized by sum(p) over tasks={args.tasks}): {_format_flops(E)}")
            print(f"  p used: { {t: p.get(t, 0.0) for t in args.tasks} }")
        else:
            print("E[F] skipped: sum(p)==0 for selected tasks")
    else:
        print("E[F] skipped: no sampling weights found (cfg.strategy.p missing) and --p not provided")

    # 9) F_joint(bbshare)
    print("-" * 80)
    if args.joint_size is not None:
        joint_hw = _parse_hw(args.joint_size)
        joint_tasks = args.joint_tasks

        print(f"Joint inference FLOPs with shared bb+neck once (F_joint(bbshare)), input={joint_hw[0]}x{joint_hw[1]}")
        print("  NOTE: This only de-duplicates bb+neck. shared_encoder is NOT de-duplicated.")

        joint_bb_flops, _ = _compute_flops_params(BBNeckWrapper(model), joint_hw, device)

        joint_full_sum = 0.0
        for t in joint_tasks:
            if t not in wrapper_map:
                raise ValueError(f"Unknown task in --joint-tasks: {t}")
            f, _ = _compute_flops_params(wrapper_map[t](model), joint_hw, device)
            joint_full_sum += f
            print(f"  [{t}] F_task_full@joint_size={_format_flops(f)}")

        N = len(joint_tasks)
        F_joint = joint_full_sum - (N - 1) * joint_bb_flops

        print(f"  F_bbneck@joint_size={_format_flops(joint_bb_flops)}")
        print(f"  Sum(F_task_full)={_format_flops(joint_full_sum)}")
        print(f"  F_joint(bbshare)=Sum - (N-1)*F_bbneck = {_format_flops(F_joint)}")
    else:
        print("F_joint(bbshare) skipped: provide --joint-size if you need a 'joint inference' metric")

    print("=" * 80)
    print("Done.\n")


if __name__ == "__main__":
    main()
