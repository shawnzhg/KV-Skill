"""CommonsenseQA / OpenBookQA / ARC-Challenge / STaRK knowledge-MCQ benchmarks."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path


ROOT = Path(os.environ.get(
    "KVSKILL_ROOT", str(Path(__file__).resolve().parent.parent.parent)))

EXPECTED_COUNTS = {
    "csqa":       {"train": 400, "val": 200, "test": 1221},
    "openbookqa": {"train": 400, "val": 200, "test": 500},
    "arc":        {"train": 400, "val": 200, "test": 1172},
    "stark_prime":      {"train": 1993, "val": 299, "test": 500},
    "stark_mag":        {"train": 1987, "val": 298, "test": 497},
    "stark_prime_type": {"train": 2000, "val": 300, "test": 500},
    "stark_mag_snip":   {"train": 1987, "val": 297, "test": 495},
}

_DOMAIN = {
    "csqa": "You are answering commonsense multiple-choice questions about everyday "
            "situations, objects, and social norms.",
    "openbookqa": "You are answering elementary-science multiple-choice questions "
                  "that combine a core science fact with everyday reasoning.",
    "arc": "You are answering grade-school to middle-school science multiple-choice "
           "questions (physics, biology, earth science, chemistry).",
    "stark_prime": "You are identifying which entity of a biomedical knowledge graph "
                   "satisfies a natural-language query. Each candidate is shown as its "
                   "name followed by its entity type in parentheses.",
    "stark_mag": "You are identifying which academic paper satisfies a natural-language "
                 "query over a knowledge graph of papers, authors, institutions, and "
                 "fields of study. Each candidate is shown as its title.",
    "stark_mag_snip": "You are identifying which academic paper satisfies a natural-language "
                      "query over a knowledge graph of papers, authors, institutions, and "
                      "fields of study. Each candidate is shown as its title followed by an "
                      "excerpt of its abstract.",
    "stark_prime_type": "You are deciding which entity type of a biomedical knowledge "
                        "graph the answer to a natural-language query belongs to.",
}

_SYSTEM_TEMPLATE = """{domain}

{skill_section}## Task Format
You will receive one multiple-choice question and its answer choices.
Exactly one choice is correct.

## Answer Format
Think step by step, then provide your final answer inside <answer>...</answer> tags.
Inside the tags, output only the single choice label, such as A or C.

Example:
<answer>B</answer>
"""


_DS_ALIAS = {"stark_prime_ds": "stark_prime", "stark_mag_snip_ds": "stark_mag_snip"}


_DS_SYSTEM = """You are an expert at retrieval over a semi-structured knowledge base.

## Task Format
You will receive one natural-language query and a list of candidate entities from the knowledge
base. Exactly one candidate satisfies every constraint in the query. Check the entity type the
query asks for first, then verify each relational constraint against the candidate.

## Answer Format
Think step by step, then provide your final answer inside <answer>...</answer> tags.
Inside the tags, output only the single choice label, such as A or C.

Example:
<answer>B</answer>"""

_CHOICE_LABELS = [chr(ord("A") + i) for i in range(26)]


def _normalize_label(text) -> str:
    return str(text).strip().upper().rstrip(".):")


def _shuffle_item_choices(item: dict, seed: int = 42) -> dict:
    import hashlib, random
    digest = hashlib.sha256(f"{seed}:{item['id']}".encode()).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    shuffled = [dict(c) for c in item["choices"]]
    rng.shuffle(shuffled)
    original_correct = _normalize_label(item["correct_choice"]["label"])
    remapped, new_correct = [], dict(item["correct_choice"])
    for idx, choice in enumerate(shuffled):
        new_label = _CHOICE_LABELS[idx]
        remapped.append({"label": new_label, "text": choice["text"]})
        if _normalize_label(choice["label"]) == original_correct:
            new_correct = {"label": new_label, "text": choice["text"]}
    out = dict(item)
    out["choices"], out["correct_choice"] = remapped, new_correct
    return out


class McqDataset:

    def __init__(self, name: str):
        if name not in EXPECTED_COUNTS and name not in _DS_ALIAS:
            raise KeyError(f"unknown MCQ dataset {name!r}; "
                           f"have {sorted(EXPECTED_COUNTS)}")
        self.name = name
        self.ds_harness = name in _DS_ALIAS
        self.base = _DS_ALIAS.get(name, name)
        self.split_dir = ROOT / "data" / f"{self.base}_split"


    def load_split(self, split: str) -> list[dict]:
        path = self.split_dir / split / "items.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing — run scripts/data/prepare_mcq.py on a login node "
                f"(compute nodes are HF_HUB_OFFLINE=1)")
        items = json.loads(path.read_text())
        want = EXPECTED_COUNTS[self.base][split]
        if len(items) != want:
            raise RuntimeError(
                f"{self.name}/{split}: {len(items)} items but EXPECTED_COUNTS says "
                f"{want}; re-check data/{self.base}_split/split_manifest.json.")
        if self.ds_harness:
            items = [_shuffle_item_choices(it, seed=42) for it in items]
        return items


    def build_system(self, skill_content: str = "") -> str:
        skill_section = (f"## Skill\n{skill_content.strip()}\n\n"
                         if skill_content.strip() else "")
        if self.ds_harness:

            return (_DS_SYSTEM if not skill_section
                    else _DS_SYSTEM.split("\n\n", 1)[0] + "\n\n" + skill_section
                         + _DS_SYSTEM.split("\n\n", 1)[1])
        return _SYSTEM_TEMPLATE.format(domain=_DOMAIN[self.base],
                                       skill_section=skill_section)

    def build_user(self, item: dict) -> str:
        choices = "\n".join(f"{c['label']}. {c['text']}" for c in item["choices"])
        return f"## Question\n{item['question']}\n\n## Choices\n{choices}"

    def build_messages(self, item: dict, skill_content: str = "") -> list[dict]:
        return [
            {"role": "system", "content": self.build_system(skill_content)},
            {"role": "user", "content": self.build_user(item)},
        ]


@lru_cache(maxsize=None)
def get(name: str) -> McqDataset:
    return McqDataset(name)
