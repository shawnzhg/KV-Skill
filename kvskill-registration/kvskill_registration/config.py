"""Typed dataclass configs, loaded from YAML with dotted.key=value CLI overrides."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BackboneConfig:
    model_name: str = "Qwen/Qwen3.5-4B"
    dtype: str = "bfloat16"
    device: str = "cuda"


@dataclass
class SkillConfig:
    depths: list = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0])
    d_s: int = 0


@dataclass
class InterfaceConfig:
    gate_bias_init: float = -2.0
    gain_init: float = 0.0
    read_fp32: bool = True
    init_ckpt: str = ""


@dataclass
class TaskConfig:
    name: str = "searchqa"
    data_dir: str = ""
    skill_md: str = ""
    max_skill_tokens: int = 512
    n_distractors: int = 12
    n_eval_distractors: int = 8
    distractor_path: str = "data/skills_dolly.json"
    max_context_chars: int = 6000
    eval_items: int = 120
    eval_hard_skill: bool = True
    eval_hard_max_new_tokens: int = 1024


@dataclass
class DataConfig:
    skills_path: str = ""
    max_skills: int = 0
    n_val: int = 8
    filler_min_sents: int = 0
    filler_max_sents: int = 6
    recite_instruction: str = (
        "Recite the skill you have loaded, verbatim. Output only the skill text."
    )


@dataclass
class TrainConfig:
    steps: int = 600
    lr: float = 5e-4
    weight_decay: float = 1e-4
    batch_skills: int = 4
    contrastive_weight: float = 1.0
    contrastive_margin: float = 1.5
    mag_weight: float = 0.0
    recite_weight: float = 0.0
    recite_batch: int = 2
    recite_max_skill_tokens: int = 512
    recite_contrastive_weight: float = 0.0
    kl_weight: float = 0.0
    task_wrong_source: str = "task"
    gen_eval_skills: int = 6
    gen_max_new_tokens: int = 100
    select_metric: str = "gen"
    eval_every: int = 50
    eval_skills: int = 8
    log_every: int = 10
    patience: int = 4
    seed: int = 0
    out_dir: str = "outputs/ext"
    max_new_tokens: int = 96


@dataclass
class Config:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    skill: SkillConfig = field(default_factory=SkillConfig)
    interface: InterfaceConfig = field(default_factory=InterfaceConfig)
    data: DataConfig = field(default_factory=DataConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _coerce(value: Any, target_type: Any) -> Any:
    if target_type is bool and isinstance(value, str):
        return value.lower() in ("1", "true", "yes")
    if target_type is str and isinstance(value, str):
        return os.path.expandvars(value)
    if target_type in (int, float, str):
        return target_type(value)
    return value


def _apply(cfg: Any, key: str, value: Any) -> None:
    head, _, rest = key.partition(".")
    if not hasattr(cfg, head):
        raise KeyError(f"Unknown config key: {head!r} on {type(cfg).__name__}")
    if rest:
        _apply(getattr(cfg, head), rest, value)
    else:
        f = {f.name: f for f in dataclasses.fields(cfg)}[head]
        ftype = f.type if isinstance(f.type, type) else type(getattr(cfg, head))
        setattr(cfg, head, _coerce(value, ftype))


def load_config(yaml_path: str | None = None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if yaml_path:
        raw = yaml.safe_load(Path(yaml_path).read_text()) or {}
        for section, entries in raw.items():
            if not hasattr(cfg, section):
                raise KeyError(f"Unknown config section: {section!r}")
            for k, v in (entries or {}).items():
                _apply(getattr(cfg, section), k, v)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must be dotted.key=value, got {ov!r}")
        key, _, value = ov.partition("=")
        _apply(cfg, key, yaml.safe_load(value))
    return cfg
