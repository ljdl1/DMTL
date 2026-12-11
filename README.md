<div align="center">

## DMTL: Conflict-Aware Dynamic Multi-Task Learning for Unified UAV Scene Understanding

<strong>English</strong> · <a href="README_CN.md">简体中文</a>

</div>

## Abstract

Aerial images are often annotated for just one task, with either a scene label, object boxes, or a semantic mask. DMTL trains a single model on all three forms of supervision by drawing one task per update. Dynamic sampling adjusts how often each task is selected, adaptive weighting adjusts the active task's loss, and online gradient correction uses a memory of past task gradients to reduce conflicts in the shared parameters. The full model achieves 95.18% overall accuracy on NWPU-RESISC45, 45.1% AP50 on VisDrone2019-DET, and 71.51% mIoU on iSAID. DMTL-Lite reduces the parameter count from 62.49M to 37.15M and the computational cost from 179.68 to 82.78 GFLOPs.

## DMTL Framework

<div align="center">
  <img src="fig/framework.png" alt="DMTL architecture with a shared visual backbone, three task heads, and the sampling, weighting, and gradient-correction steps used during training" width="95%">
</div>

### Three Tasks on the Same Image

<div align="center">
  <img src="fig/multitask-predictions.jpg" width="95%" alt="Three examples from NWPU-RESISC45, VisDrone2019-DET, and iSAID, with the input and predicted scene class in the center, detection boxes on the left, and segmentation on the right">
  <br>
  DMTL classifies the three scenes as parking lot, bridge, and roundabout. Each row pairs the input and scene label in the center with detection boxes on the left and a segmentation overlay on the right.
</div>

## Visualization

<div align="center">
  <img src="fig/detection-comparison.jpg" width="95%" alt="Three VisDrone2019-DET scenes with outputs from RetinaNet, ATSS, YOLO11s, and DMTL">
  <br>
  Object detection on VisDrone2019-DET. Each column follows one scene from the original image to the four detectors' outputs.
</div>

<div align="center">
  <img src="fig/segmentation-comparison.png" width="95%" alt="Three iSAID images, their ground-truth masks, and predictions from FCN, DeepLabv3+, and DMTL">
  <br>
  Semantic segmentation on iSAID. The rows show the input, ground truth, FCN, DeepLabv3+, and DMTL, from top to bottom.
</div>

## Code Structure

```text
DMTL/
├── configs/
│   ├── _base_/           # Dataset definitions and transforms
│   ├── det/              # Detection configurations
│   └── multi/            # DMTL, DMTL-Lite, distillation, and single-task variants
├── models/
│   ├── det/
│   ├── multi/            # Shared model and task-specific heads
│   └── seg/
├── mtl/
│   ├── data/             # Multi-dataset loaders and task sampling
│   ├── distill/          # Distillation losses
│   └── runner/hooks/     # Loss weighting and online gradient projection
├── tools/
│   ├── train.py
│   ├── test.py
│   └── predict.py
├── fig/                  # Framework and prediction figures
└── requirement.txt
```

## Environment

The experiments used the following software versions.

- Python 3.8.20
- PyTorch 1.11.0 and torchvision 0.12.0
- CUDA 11.3
- MMCV-full 1.6.1
- MMClassification 0.25.0
- MMDetection 2.25.1
- MMSegmentation 0.28.0
- pycocotools 2.0.7

## Dataset Preparation

Place the three prepared datasets under `data/`. NWPU-RESISC45 uses one directory per scene class. VisDrone2019-DET uses COCO-format bounding-box annotations. iSAID uses image patches and single-channel class-index masks.

```text
data/
├── NWPU-RESISC45/
│   ├── train/<scene_class>/
│   ├── val/<scene_class>/
│   └── test/<scene_class>/
├── VisDrone2019/
│   ├── img_dir/{train,val,test}/
│   └── ann_dir/{train,val,test}.json
└── iSAID/
    ├── img_dir/{train,val}/
    └── ann_dir/{train,val}/
```

For an iSAID patch named `P0001_patch.png`, the corresponding mask is `P0001_patch_instance_color_RGB.png`. Background is 0, the 15 foreground classes are 1–15, and 255 marks pixels to ignore. To use a different data location, edit the paths in `configs/_base_/cls/resisc.py`, `configs/_base_/det/visdrone.py`, and `configs/_base_/seg/isaid.py`.

## Installation

Clone the repository and set up the Python environment.

```bash
git clone https://github.com/ljdl1/DMTL.git
cd DMTL
conda create -n dmtl python=3.8.20 -y
conda activate dmtl
```

Install the CUDA 11.3 build of PyTorch and the matching OpenMMLab packages.

```bash
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install openmim
mim install "mmcv-full==1.6.1"
mim install "mmcls==0.25.0"
mim install "mmdet==2.25.1"
mim install "mmsegmentation==0.28.0"
python -m pip install -r requirement.txt pycocotools==2.0.7
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Usage

### Configuration

| Model | Configuration |
| --- | --- |
| DMTL | `configs/multi/dmtl.py` |
| DMTL-Lite | `configs/multi/dmtl-lite.py` |
| DMTL-Lite with distillation | `configs/multi/dmtl-lite-distill.py` |

The training configurations initialize the Swin backbone from the checkpoint specified by `backbone_pretrained`. For detection-specific initialization, place the matching weights at `visdrone_pretrain/dino.pth` for DMTL or `visdrone_pretrain/dino_lite.pth` for DMTL-Lite and add `--load-task-pretrain` to the training command.

### Training

Train DMTL on one GPU from the repository root.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/multi/dmtl.py \
  --work-dir work_dirs/dmtl
```

To start distributed training on two GPUs, use the PyTorch launcher.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch --nproc_per_node=2 \
  tools/train.py configs/multi/dmtl.py --launcher pytorch \
  --work-dir work_dirs/dmtl-ddp --cfg-options find_unused_parameters=True
```

To train DMTL-Lite, first train the student on the task labels. For distillation, initialize the student from that run and supply the trained DMTL teacher.

```bash
python tools/train.py configs/multi/dmtl-lite.py --work-dir work_dirs/dmtl-lite

python tools/train.py configs/multi/dmtl-lite-distill.py \
  --work-dir work_dirs/dmtl-lite-kd \
  --cfg-options load_from=work_dirs/dmtl-lite/iter_180000.pth \
  model.distill.teacher_cfg=configs/multi/dmtl.py \
  model.distill.teacher_ckpt=work_dirs/dmtl/iter_180000.pth
```

### Evaluation

Evaluate a saved checkpoint on the configured validation splits. Select the configuration that matches the checkpoint's architecture.

```bash
config=configs/multi/dmtl.py
checkpoint=work_dirs/dmtl/iter_180000.pth

python tools/test.py "$config" "$checkpoint" --tasks cls --eval accuracy
python tools/test.py "$config" "$checkpoint" --tasks det --eval bbox
python tools/test.py "$config" "$checkpoint" --tasks seg --eval mIoU
```

### Inference

Run any combination of the three tasks on an image. Replace the example image path with your own.

```bash
python tools/predict.py configs/multi/dmtl.py work_dirs/dmtl/iter_180000.pth \
  --input /path/to/aerial-image.png --tasks cls det seg --device cuda:0 \
  --results-dir results
```

Each image gets its own output directory under `results/`, containing the scene-class scores, an image with detection boxes, a segmentation overlay, and a color mask. To process a directory of images, pass its path to `--input` and add `--recursive` to include subdirectories.

## Citation

```bibtex
@unpublished{luo2026dmtl,
  title  = {{DMTL}: Conflict-Aware Dynamic Multi-Task Learning for Unified {UAV} Scene Understanding},
  author = {Luo, Peidong and Ma, Zhixing and Zhao, Tianhong and Shen, Xiaole},
  year   = {2026},
  note   = {Manuscript}
}
```

## Acknowledgment

We thank the teams behind NWPU-RESISC45, VisDrone, and iSAID for making their datasets available to the research community.

## License

The original DMTL code is released under the [MIT License](LICENSE).
