# DMTL

Conflict-aware dynamic multi-task learning for unified UAV scene understanding.

DMTL uses two MMCV runner hooks to train a shared model for scene classification, object detection, and semantic segmentation.

- [Dynamic task sampling and loss weighting](mtl/runner/hooks/adaptive_mtl_weight_hook.py) adjusts how often each task is selected and how much its loss contributes, using the task's recent loss history.
- [Online gradient projection](mtl/runner/hooks/online_pcgrad_optimizer_hook.py) projects a task's gradient on shared parameters when it conflicts with a stored gradient from another task.
