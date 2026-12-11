from copy import deepcopy
from torch.utils.data import Dataset
from mmcv.parallel import DataContainer


def _get_eval_iou_thr(eval_kwargs, default=0.5):
    if not isinstance(eval_kwargs, dict):
        return float(default)
    iou_thrs = eval_kwargs.get('iou_thrs', None)
    if iou_thrs is None:
        return float(default)
    if isinstance(iou_thrs, (list, tuple)) and len(iou_thrs):
        return float(iou_thrs[0])
    try:
        return float(iou_thrs)
    except Exception:
        return float(default)


class MultiEvalDatasets(Dataset):
    def __init__(self, dataset: Dataset):
        assert hasattr(dataset, 'task')
        self.dataset = dataset
        self.task = getattr(dataset, 'task')

    def __getitem__(self, item):
        data = self.dataset.__getitem__(item)
        img_metas = deepcopy(data['img_metas'])
        if isinstance(img_metas, list):
            img_metas = img_metas[0]
        data['task'] = DataContainer(
            self.task,
            stack=img_metas.stack,
            padding_value=img_metas.padding_value,
            cpu_only=img_metas.cpu_only,
            pad_dims=img_metas.pad_dims)
        return data

    def __len__(self):
        return len(self.dataset)

    def __repr__(self):
        return f'task: {self.task} ' + repr(self.dataset)

    def __getattr__(self, item):
        return getattr(self.dataset, item)

    def evaluate(self, results, logger=None, **kwargs):
        metric = self.dataset.evaluate(results, logger=logger, **kwargs)

        if self.task != 'det':
            return metric

        try:
            from mtl.utils.yolo_metrics import yolo_mean_precision_recall
            iou_thr = _get_eval_iou_thr(kwargs, default=0.5)
            mp, mr = yolo_mean_precision_recall(self.dataset, results, iou_thr=iou_thr)
            metric['Mean_Precision'] = mp
            metric['Mean_Recall'] = mr
        except Exception as e:
            import warnings
            warnings.warn(
                f'Failed to compute YOLO Mean_Precision/Mean_Recall: {type(e).__name__}: {e}')

        return metric
