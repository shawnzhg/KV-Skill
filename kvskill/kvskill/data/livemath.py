"""LiveMathematicianBench loading, matching SkillOpt/SoftSkill's protocol."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path


ROOT = Path(os.environ.get("KVSKILL_ROOT", str(Path(__file__).resolve().parent.parent.parent)))
DATA_DIR = ROOT / "data" / "livemath"
MANIFEST_DIR = ROOT / "third_party" / "SoftSkill" / "data" / "livemathematicianbench_id_split"

EXPECTED_COUNTS = {"train": 35, "val": 18, "test": 124}

_CHOICE_LABELS = ["A", "B", "C", "D", "E", "F", "G"]
SHUFFLE_SEED = 42


def _normalize_label(text) -> str:
    return str(text).strip().upper().rstrip(".):")


def _item_shuffle_seed(item_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _shuffle_item_choices(item: dict, seed: int = SHUFFLE_SEED) -> dict:
    shuffled = [dict(c) for c in item["choices"]]
    rng = random.Random(_item_shuffle_seed(str(item["id"]), seed))
    rng.shuffle(shuffled)
    original_correct = _normalize_label(item["correct_choice"]["label"])
    remapped, new_correct = [], dict(item["correct_choice"])
    for idx, choice in enumerate(shuffled):
        new_label = _CHOICE_LABELS[idx]
        remapped.append({"label": new_label, "text": choice["text"]})
        if _normalize_label(choice["label"]) == original_correct:
            new_correct = {"label": new_label, "text": choice["text"]}
    return {**item, "choices": remapped, "correct_choice": new_correct}


def load_split(split: str, data_dir: Path | None = None, manifest_dir: Path | None = None) -> list[dict]:
    from skillopt.envs.livemathematicianbench.dataloader import load_items

    data_dir = Path(data_dir or DATA_DIR)
    manifest_dir = Path(manifest_dir or MANIFEST_DIR)

    items = load_items(str(data_dir))
    by_id = {it["id"]: it for it in items}

    manifest = json.loads((manifest_dir / split / "items.json").read_text())
    ids = [row["id"] for row in manifest]
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise RuntimeError(
            f"{len(missing)} manifest ids missing from local data (e.g. {missing[:3]}); "
            "check data/livemath REVISION matches the SoftSkill manifest revision."
        )
    return [_shuffle_item_choices(by_id[i]) for i in ids]


def build_system(skill_content: str = "") -> str:
    from skillopt.prompts import load_prompt

    skill_section = f"## Skill\n{skill_content.strip()}\n\n" if skill_content.strip() else ""
    return load_prompt("rollout_system", env="livemathematicianbench").format(
        skill_section=skill_section
    )


def build_user(item: dict) -> str:
    choices = "\n".join(f"{c['label']}. {c['text']}" for c in item["choices"])
    return f"## Question\n{item['question']}\n\n## Choices\n{choices}"


def build_messages(item: dict, skill_content: str = "") -> list[dict]:
    return [
        {"role": "system", "content": build_system(skill_content)},
        {"role": "user", "content": build_user(item)},
    ]
