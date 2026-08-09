"""E2 reproduction config: trimmed SimCC + CSPNeXt-m.

This is a reproduction notebook artifact. Copy it into the remote MMPose
tree under configs/body_2d_keypoint/rtmpose/coco/ before training.
Paper mapping: RTMPose paper section 3.1, Table 1 baseline (about 69.7 AP).
"""

_base_ = [
    '../../simcc/coco/'
    'simcc_mobilenetv2_wo-deconv-8xb64-210e_coco-256x192.py'
]

model = dict(
    backbone=dict(
        _scope_='mmdet',
        type='CSPNeXt',
        arch='P5',
        deepen_factor=0.67,
        widen_factor=0.75,
        out_indices=(4,),
        channel_attention=True,
        expand_ratio=0.5,
        act_cfg=dict(type='SiLU'),
        norm_cfg=dict(type='SyncBN'),
        # Section 3.1 baseline, before the UDP heatmap pre-training added in
        # section 3.2. The previous generic checkpoint path was verified to
        # be the UDP checkpoint and therefore must not be used for E2.
        init_cfg=None,
    ),
    head=dict(
        type='SimCCHead',
        in_channels=768,
        out_channels=17,
        input_size=(192, 256),
        in_featuremap_size=(6, 8),
        simcc_split_ratio=2.0,
        deconv_out_channels=None,
        loss=dict(type='KLDiscretLoss', use_target_weight=True),
        decoder=dict(
            type='SimCCLabel',
            input_size=(192, 256),
            sigma=6.0,
            simcc_split_ratio=2.0),
    ),
)

train_cfg = dict(by_epoch=True, max_epochs=210, val_interval=10)
train_dataloader = dict(batch_size=64)
val_dataloader = dict(dataset=dict(bbox_file=None))
test_dataloader = dict(dataset=dict(bbox_file=None))

# Keep the baseline optimizer/schedule inherited from the reference trimmed
# SimCC config: Adam, lr=5e-4, MultiStep at epochs 170 and 200.
