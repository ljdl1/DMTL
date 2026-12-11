import argparse
import os
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import mmcv
from mmcv import Config
from mmcv.cnn import MODELS
from mmcv.runner import load_checkpoint


def _match_any(name: str, patterns: List[str]) -> bool:
    return any(p in name for p in patterns)


def prune_model(
    model: nn.Module,
    amount: float,
    include: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None,
    verbose: bool = True,
):
    include = include or []
    exclude = exclude or []
    pruned = 0
    total = 0

    for name, module in model.named_modules():
        # Only prune Linear/Conv weights
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            continue

        # module name filtering
        if include and not _match_any(name, include):
            continue
        if exclude and _match_any(name, exclude):
            continue

        if hasattr(module, 'weight') and module.weight is not None:
            total += 1
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')  # make pruning permanent
            pruned += 1
            if verbose:
                print(f"[prune] {name}: pruned amount={amount}")

    print(f"[prune] done. pruned modules: {pruned}/{total}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='config file path')
    parser.add_argument('--checkpoint', required=True, help='checkpoint path')
    parser.add_argument('--amount', type=float, default=0.3, help='fraction of weights to prune per module')
    parser.add_argument('--output', required=True, help='output checkpoint path')
    parser.add_argument('--include', nargs='*', default=None, help='only prune modules whose names contain any of these strings')
    parser.add_argument('--exclude', nargs='*', default=None, help='do not prune modules whose names contain any of these strings')
    parser.add_argument('--no-init-weights', action='store_true', help='skip model.init_weights()')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    if not args.no_init_weights:
        model.init_weights()

    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)

    model.eval()
    prune_model(model, amount=args.amount, include=args.include, exclude=args.exclude)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    ckpt = dict(
        meta=dict(pruned=True, amount=args.amount, include=args.include, exclude=args.exclude),
        state_dict=model.state_dict(),
    )
    torch.save(ckpt, args.output)
    print(f"[prune] saved: {args.output}")


if __name__ == '__main__':
    main()
