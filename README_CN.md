<div align="center">

## DMTL：面向无人机统一场景理解的冲突感知动态多任务学习

<a href="README.md">English</a> · <strong>简体中文</strong>

</div>

## 摘要

遥感影像通常只具备一种任务标注，如场景类别、目标检测框或语义分割掩膜。DMTL 每次更新抽取一个任务，使同一模型能够利用三种监督信息联合训练。动态采样调节各任务参与训练的频率，自适应加权调节当前任务的损失权重，在线梯度校正则利用历史任务梯度缓解共享参数上的更新冲突。DMTL 在 NWPU-RESISC45 上的分类总体精度（OA）为 95.18%，在 VisDrone2019-DET 上的检测 AP50 为 45.1%，在 iSAID 上的分割 mIoU 为 71.51%。轻量模型 DMTL-Lite 将参数量从 62.49M 降至 37.15M，计算量从 179.68 GFLOPs 降至 82.78 GFLOPs。

## DMTL 框架

<div align="center">
  <img src="fig/framework.png" alt="DMTL 的共享视觉骨干、三个任务分支，以及训练阶段的任务采样、损失加权和梯度校正" width="95%">
</div>

### 同一幅影像上的三任务预测

<div align="center">
  <img src="fig/multitask-predictions.jpg" width="95%" alt="NWPU-RESISC45、VisDrone2019-DET 和 iSAID 的三个示例，每行中间为输入影像和预测场景类别，左侧为检测框，右侧为语义分割结果">
  <br>
  DMTL 将三个场景依次识别为停车场、桥梁和环岛。每行中间是输入影像与预测类别，左侧是目标检测框，右侧是语义分割叠加图。
</div>

## 结果可视化

<div align="center">
  <img src="fig/detection-comparison.jpg" width="95%" alt="VisDrone2019-DET 三个场景中 RetinaNet、ATSS、YOLO11s 和 DMTL 的检测结果">
  <br>
  VisDrone2019-DET 目标检测对比。每列对应同一场景，从上到下依次为原图和四种检测器的输出。
</div>

<div align="center">
  <img src="fig/segmentation-comparison.png" width="95%" alt="三幅 iSAID 影像、对应真值掩膜以及 FCN、DeepLabv3+ 和 DMTL 的预测结果">
  <br>
  iSAID 语义分割对比。从上到下依次为原图、真值掩膜及 FCN、DeepLabv3+、DMTL 的预测结果。
</div>

## 代码结构

```text
DMTL/
├── configs/
│   ├── _base_/           # 数据集定义与预处理
│   ├── det/              # 检测任务配置
│   └── multi/            # DMTL、DMTL-Lite、蒸馏及单任务模型配置
├── models/
│   ├── det/
│   ├── multi/            # 共享模型与任务专用预测头
│   └── seg/
├── mtl/
│   ├── data/             # 多数据集加载与任务采样
│   ├── distill/          # 蒸馏损失
│   └── runner/hooks/     # 损失加权与在线梯度投影
├── tools/
│   ├── train.py
│   ├── test.py
│   └── predict.py
├── fig/                  # 框架图与预测结果图
└── requirement.txt
```

## 运行环境

实验使用以下软件版本。

- Python 3.8.20
- PyTorch 1.11.0 和 torchvision 0.12.0
- CUDA 11.3
- MMCV-full 1.6.1
- MMClassification 0.25.0
- MMDetection 2.25.1
- MMSegmentation 0.28.0
- pycocotools 2.0.7

## 数据集准备

将准备好的三个数据集放在 `data/` 下。NWPU-RESISC45 按场景类别分别存放图像，VisDrone2019-DET 使用 COCO 格式的检测框标注，iSAID 使用配对的影像切块和单通道类别索引掩膜。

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

例如，iSAID 切块 `P0001_patch.png` 对应的掩膜为 `P0001_patch_instance_color_RGB.png`。标签 0 表示背景，1–15 表示前景类别，255 表示忽略像素。若数据存放在其他位置，请修改 `configs/_base_/cls/resisc.py`、`configs/_base_/det/visdrone.py` 和 `configs/_base_/seg/isaid.py` 中的路径。

## 安装

克隆仓库并创建 Python 环境。

```bash
git clone https://github.com/ljdl1/DMTL.git
cd DMTL
conda create -n dmtl python=3.8.20 -y
conda activate dmtl
```

安装适用于 CUDA 11.3 的 PyTorch 及对应版本的 OpenMMLab 组件。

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

## 使用方法

### 模型配置

| 模型 | 配置文件 |
| --- | --- |
| DMTL | `configs/multi/dmtl.py` |
| DMTL-Lite | `configs/multi/dmtl-lite.py` |
| DMTL-Lite 蒸馏训练 | `configs/multi/dmtl-lite-distill.py` |

训练配置通过 `backbone_pretrained` 指定的权重初始化 Swin 骨干。如需额外加载检测预训练权重，DMTL 使用 `visdrone_pretrain/dino.pth`，DMTL-Lite 使用 `visdrone_pretrain/dino_lite.pth`。将权重放在对应路径，并在训练命令中加入 `--load-task-pretrain`。

### 训练

在仓库根目录执行以下命令，使用单卡训练 DMTL。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/multi/dmtl.py \
  --work-dir work_dirs/dmtl
```

使用 PyTorch 启动器在两张 GPU 上进行分布式训练。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch --nproc_per_node=2 \
  tools/train.py configs/multi/dmtl.py --launcher pytorch \
  --work-dir work_dirs/dmtl-ddp --cfg-options find_unused_parameters=True
```

训练 DMTL-Lite 时，先使用任务标注训练学生模型。进行蒸馏时，以该学生的检查点作为起点，并指定已训练的 DMTL 作为教师。

```bash
python tools/train.py configs/multi/dmtl-lite.py --work-dir work_dirs/dmtl-lite

python tools/train.py configs/multi/dmtl-lite-distill.py \
  --work-dir work_dirs/dmtl-lite-kd \
  --cfg-options load_from=work_dirs/dmtl-lite/iter_180000.pth \
  model.distill.teacher_cfg=configs/multi/dmtl.py \
  model.distill.teacher_ckpt=work_dirs/dmtl/iter_180000.pth
```

### 评估

选择与检查点结构一致的配置，在配置文件指定的验证划分上分别评估三个任务。

```bash
config=configs/multi/dmtl.py
checkpoint=work_dirs/dmtl/iter_180000.pth

python tools/test.py "$config" "$checkpoint" --tasks cls --eval accuracy
python tools/test.py "$config" "$checkpoint" --tasks det --eval bbox
python tools/test.py "$config" "$checkpoint" --tasks seg --eval mIoU
```

### 推理

将示例路径换成自己的影像路径，在同一幅图上运行所需任务。

```bash
python tools/predict.py configs/multi/dmtl.py work_dirs/dmtl/iter_180000.pth \
  --input /path/to/aerial-image.png --tasks cls det seg --device cuda:0 \
  --results-dir results
```

每幅影像的输出保存在 `results/` 下以影像名命名的子目录中，包含场景分类得分、目标检测框图、分割叠加图和彩色掩膜。批量推理时，将 `--input` 指向图像目录。加入 `--recursive` 可同时处理子目录。

## 引用

```bibtex
@unpublished{luo2026dmtl,
  title  = {{DMTL}: Conflict-Aware Dynamic Multi-Task Learning for Unified {UAV} Scene Understanding},
  author = {Luo, Peidong and Ma, Zhixing and Zhao, Tianhong and Shen, Xiaole},
  year   = {2026},
  note   = {Manuscript}
}
```

## 致谢

感谢 NWPU-RESISC45、VisDrone 和 iSAID 团队向研究社区提供数据集。

## 许可证

DMTL 的原创代码采用 [MIT 许可证](LICENSE)。
