_base_ = 'dmtl.py'

strategy = dict(
    _delete_=True,
    type='weighted_random',
    p=[1.0]
)

# data
data = dict(
    _delete_=True,
    isaid=dict(
        task='seg',
        config='configs/_base_/seg/isaid.py',
        data=dict(samples_per_gpu=2)))

# optimizer
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=8e-5,
    weight_decay=0.0001,
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),
            'query_embed': dict(decay_mult=0.0),
            'query_feat': dict(decay_mult=0.0),
            'level_embed': dict(decay_mult=0.0)}))

# learning policy
lr_config = dict(policy='step', step=[60000])
runner = dict(type='IterBasedRunner', max_iters=80000)
checkpoint_config = dict(interval=40000)
log_config = dict(interval=500)

# evaluation
evaluation = dict(
    _delete_=True,
    interval=10000,
    save_best={'isaid.mFscore': 100},
    seg=dict(
        metric=['mFscore', 'mIoU'],
        pre_eval=True,
        classwise=True))

custom_imports = dict(
    imports='models.multi',
    allow_failed_imports=False)
