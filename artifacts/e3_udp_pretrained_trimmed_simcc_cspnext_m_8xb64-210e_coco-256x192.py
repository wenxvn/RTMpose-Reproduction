"""E3 reproduction config: E2 baseline plus UDP backbone pre-training.

Paper mapping: RTMPose paper section 3.2, 69.7 AP to 70.3 AP.
"""

_base_ = [
    './e2_trimmed_simcc_cspnext_m_8xb64-210e_coco-256x192.py'
]

model = dict(
    backbone=dict(
        init_cfg=dict(
            type='Pretrained',
            checkpoint=(
                '/home/zxw4090/hanxiao/CiGPose/mmpose/checkpoints/'
                'pretrained/cspnext-m_udp-aic-coco_210e-256x192-'
                'f2f7d6f6_20230130.pth'
            ),
            prefix='backbone.'),
    ),
)
