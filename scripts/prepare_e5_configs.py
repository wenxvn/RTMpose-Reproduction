#!/usr/bin/env python3
"""Build isolated E5 formal and two-stage smoke configs on the server."""

from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

from mmengine.config import Config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--e4d-config",
        default="work_dirs/e4d_adamw_nodecay_smoke_1ep_gpu2/effective_config.py",
    )
    parser.add_argument(
        "--official-config",
        default=(
            "configs/body_2d_keypoint/rtmpose/coco/"
            "rtmpose-m_8xb256-420e_coco-256x192.py"
        ),
    )
    parser.add_argument(
        "--formal-output",
        default="work_dirs/e5_two_stage_formal_210e/effective_config.py",
    )
    parser.add_argument(
        "--smoke-output",
        default="work_dirs/e5_two_stage_smoke_2ep_gpu0/effective_config.py",
    )
    return parser.parse_args()


def find_target_encoder(pipeline: list) -> dict:
    encoders = [
        step["encoder"]
        for step in pipeline
        if step.get("type") == "GenerateTarget"
    ]
    if len(encoders) != 1:
        raise ValueError(f"Expected one GenerateTarget, found {len(encoders)}")
    return deepcopy(encoders[0])


def replace_target_encoder(pipeline: list, encoder: dict) -> list:
    result = deepcopy(pipeline)
    replaced = 0
    for step in result:
        if step.get("type") == "GenerateTarget":
            step["encoder"] = deepcopy(encoder)
            replaced += 1
    if replaced != 1:
        raise ValueError(f"Expected one GenerateTarget, replaced {replaced}")
    return result


def pipeline_sigma(pipeline: list):
    return find_target_encoder(pipeline).get("sigma")


def switch_hook(config: Config) -> dict:
    matches = [
        hook
        for hook in config.custom_hooks
        if str(hook.get("type", "")).endswith("PipelineSwitchHook")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one PipelineSwitchHook, found {len(matches)}")
    return matches[0]


def configure_e5(base: Config, official: Config) -> Config:
    e4d_pipeline = base.train_dataloader.dataset.pipeline
    e4d_encoder = find_target_encoder(e4d_pipeline)
    if e4d_encoder.get("sigma") != 6.0:
        raise ValueError(f"E4d sigma is not 6.0: {e4d_encoder}")

    strong = replace_target_encoder(official.train_pipeline, e4d_encoder)
    weak = replace_target_encoder(official.train_pipeline_stage2, e4d_encoder)

    base.train_pipeline = strong
    base.train_pipeline_stage2 = weak
    base.train_dataloader.dataset.pipeline = deepcopy(strong)
    base.train_cfg = dict(by_epoch=True, max_epochs=210, val_interval=10)
    base.randomness.seed = 3407

    hooks = [
        deepcopy(hook)
        for hook in base.custom_hooks
        if not str(hook.get("type", "")).endswith("PipelineSwitchHook")
    ]
    hooks.append(
        dict(
            type="mmdet.PipelineSwitchHook",
            switch_epoch=180,
            switch_pipeline=deepcopy(weak),
        )
    )
    base.custom_hooks = hooks
    return base


def validate(config: Config, epochs: int, switch_epoch: int) -> None:
    assert config.train_cfg.max_epochs == epochs
    assert config.train_dataloader.batch_size == 64
    assert config.model.head.decoder.sigma == 6.0
    assert config.optim_wrapper.optimizer.type == "AdamW"
    assert config.optim_wrapper.optimizer.lr == 0.004
    assert config.optim_wrapper.optimizer.weight_decay == 0.05
    assert config.optim_wrapper.paramwise_cfg.norm_decay_mult == 0
    assert config.optim_wrapper.paramwise_cfg.bias_decay_mult == 0
    assert pipeline_sigma(config.train_pipeline) == 6.0
    assert pipeline_sigma(config.train_pipeline_stage2) == 6.0
    assert pipeline_sigma(config.train_dataloader.dataset.pipeline) == 6.0
    hook = switch_hook(config)
    assert hook.switch_epoch == switch_epoch
    assert pipeline_sigma(hook.switch_pipeline) == 6.0


def dump_new(config: Config, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing config: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    config.dump(str(path))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    args = parse_args()
    formal_path = Path(args.formal_output)
    smoke_path = Path(args.smoke_output)

    base = Config.fromfile(args.e4d_config)
    official = Config.fromfile(args.official_config)
    formal = configure_e5(base, official)
    formal.work_dir = str(formal_path.parent)
    validate(formal, epochs=210, switch_epoch=180)
    dump_new(formal, formal_path)

    smoke = Config.fromfile(str(formal_path))
    smoke.train_cfg.max_epochs = 2
    smoke.train_cfg.val_interval = 1
    switch_hook(smoke).switch_epoch = 1
    smoke.work_dir = str(smoke_path.parent)
    validate(smoke, epochs=2, switch_epoch=1)
    dump_new(smoke, smoke_path)

    for label, path, epochs, switch_epoch in (
        ("formal", formal_path, 210, 180),
        ("smoke", smoke_path, 2, 1),
    ):
        config = Config.fromfile(str(path))
        validate(config, epochs=epochs, switch_epoch=switch_epoch)
        print(
            f"{label}: path={path} sha256={sha256(path)} "
            f"epochs={epochs} switch_epoch={switch_epoch} "
            f"strong_sigma={pipeline_sigma(config.train_pipeline)} "
            f"weak_sigma={pipeline_sigma(config.train_pipeline_stage2)}"
        )


if __name__ == "__main__":
    main()
