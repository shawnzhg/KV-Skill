"""SearchQA loading, matching SkillOpt/SoftSkill's protocol."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


ROOT = Path(os.environ.get("KVSKILL_ROOT", str(Path(__file__).resolve().parent.parent.parent)))
SPLIT_DIR = ROOT / "data" / "searchqa_split"

EXPECTED_COUNTS = {"train": 400, "val": 200, "test": 1400}


def _build_loader(split_dir: Path):
    from skillopt.envs.searchqa.dataloader import SearchQADataLoader

    dl = SearchQADataLoader(split_dir=str(split_dir), split_mode="split_dir")
    dl.setup({})
    return dl


@lru_cache(maxsize=1)
def _default_loader():
    return _build_loader(SPLIT_DIR)


def load_split(split: str, split_dir: Path | None = None) -> list[dict]:
    dl = _default_loader() if split_dir is None else _build_loader(Path(split_dir))
    items = {"train": dl.train_items, "val": dl.val_items, "test": dl.test_items}[split]
    return list(items)


_MAX_CONTEXT_CHARS = 6000


def _truncate_context(context: str, max_chars: int = _MAX_CONTEXT_CHARS) -> str:
    if len(context) <= max_chars:
        return context
    docs = context.split("[DOC]")
    result = ""
    for doc in docs:
        candidate = result + "[DOC]" + doc if result else doc
        if len(candidate) > max_chars:
            break
        result = candidate
    if not result:
        result = context[:max_chars] + "\n...[truncated]"
    return result


def build_system(skill_content: str = "") -> str:
    from skillopt.prompts import load_prompt

    skill_section = f"## Skill\n{skill_content.strip()}\n\n" if skill_content.strip() else ""
    return load_prompt("rollout_system", env="searchqa").format(skill_section=skill_section)


def build_user(item: dict) -> str:
    context = _truncate_context(item.get("context", ""))
    return f"## Context\n{context}\n\n## Question\n{item['question']}"


def build_messages(item: dict, skill_content: str = "") -> list[dict]:
    return [
        {"role": "system", "content": build_system(skill_content)},
        {"role": "user", "content": build_user(item)},
    ]
