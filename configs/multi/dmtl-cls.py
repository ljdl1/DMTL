_base_ = 'dmtl.py'
model = dict(task_weight=dict(cls=1))

strategy = dict(
    _delete_=True,
    type='weighted_random',
    p=[1.0]
)

# data
data = dict(
    _delete_=True,
    resisc=dict(
        task='cls',
        config='configs/_base_/cls/resisc.py',
        data=dict(samples_per_gpu=16)))

# optimizer
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=8e-5,
    weight_decay=0.0001,
    paramwise_cfg=dict(
        custom_keys={
            # 'backbone': dict(lr_mult=0.1),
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
    save_best={'resisc.accuracy_top-1': 1},
    cls=dict(metric='accuracy'))

custom_imports = dict(
    imports='models.multi',
    allow_failed_imports=False)
