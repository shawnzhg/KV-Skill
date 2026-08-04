"""DocVQA loading and prompt construction, matching SkillOpt's protocol."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


ROOT = Path(os.environ.get("KVSKILL_ROOT",
                           str(Path(__file__).resolve().parent.parent.parent)))
SPLIT_DIR = ROOT / "data" / "docvqa" / "splits"

EXPECTED_COUNTS = {"train": 107, "val": 53, "test": 374}


ANSWER_INSTRUCTION = "\n\nReturn the final answer inside <answer>...</answer>."


def _build_loader(split_dir: Path):
    from skillopt.envs.docvqa.dataloader import DocVQADataLoader

    dl = DocVQADataLoader(split_dir=str(split_dir), split_mode="split_dir")
    dl.setup({})
    return dl


@lru_cache(maxsize=1)
def _default_loader():
    return _build_loader(SPLIT_DIR)


def load_split(split: str, split_dir: Path | None = None) -> list[dict]:
    dl = _default_loader() if split_dir is None else _build_loader(Path(split_dir))
    items = {"train": dl.train_items, "val": dl.val_items, "test": dl.test_items}[split]
    items = list(items)
    want = EXPECTED_COUNTS.get(split)
    if want is not None and len(items) != want:
        raise RuntimeError(
            f"docvqa {split}: {len(items)} items, expected {want} — the split was "
            f"not materialized from the SkillOpt manifest "
            f"(run scripts/materialize_docvqa.py)")
    for it in items:
        if not it.get("image_path") or not os.path.exists(it["image_path"]):
            raise FileNotFoundError(
                f"docvqa {split}/{it.get('id')}: image missing at "
                f"{it.get('image_path')!r}")
    return items


def build_system(skill_content: str = "") -> str:
    from skillopt.envs.docvqa.rollout import _build_system

    return _build_system(skill_content)


def build_user(item: dict) -> str:
    return item["question"] + ANSWER_INSTRUCTION


def build_messages(item: dict, skill_content: str = "") -> list[dict]:
    return [
        {"role": "system", "content": build_system(skill_content)},
        {"role": "user", "content": [
            {"type": "text", "text": build_user(item)},
            {"type": "image", "image": item["image_path"]},
        ]},
    ]


def image_paths(item: dict) -> list[str]:
    return [item["image_path"]]


def assert_prompt_matches_skillopt(item: dict, skill_content: str = "") -> None:
    from skillopt.envs.docvqa.rollout import _build_messages

    _, their_system, their_user = _build_messages(item, skill_content, "auto")
    ours = build_messages(item, skill_content)
    assert ours[0]["content"] == their_system, "docvqa system block drifted"
    assert ours[1]["content"][0]["text"] == their_user, "docvqa user text drifted"
