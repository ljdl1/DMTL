_base_ = 'dmtl-lite.py'

model = dict(
    task_weight=dict(cls=1, det=1, seg=1),
    train_cfg=dict(
        cls=dict(
            augments=None
        )
    ),
    distill=dict(
        enabled=True,
        teacher_cfg='work_dirs/dmtl/dmtl.py',
        teacher_ckpt='work_dirs/dmtl/best_resisc_accuracy_top-1_visdrone_bbox_mAP_50_isaid_mFscore_iter_180000.pth',
        temperature=2.0,
        weights=dict(
            cls=0.30,
            seg=0.02,
            feat=0.00
        ),
        feat_loss='cosine',
    ),
)

optimizer = dict(lr=4e-5)
