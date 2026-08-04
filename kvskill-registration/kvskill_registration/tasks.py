"""Dataset-backed task loaders for the benchmark suite."""
from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Callable


SEARCHQA_SYSTEM = """You are an expert question answering agent.

## Task Format
You will receive a CONTEXT containing document passages and a QUESTION.
Read the context carefully and answer the question based on the information provided.

## Answer Format
Think step by step, then provide your final answer inside <answer>...</answer> tags.
Keep your answer concise — typically a few words or a short phrase.
Do not repeat the question. Do not include unnecessary explanation in the answer tags.

Example:
<answer>Abraham Lincoln</answer>"""

LIVEMATH_SYSTEM = """You are an expert mathematical reasoning agent solving multiple-choice questions.

## Task Format
You will receive one mathematics multiple-choice question and its answer choices.
Reason carefully about quantifiers, hypotheses, extremal wording, and exact equality conditions.

## Answer Format
Think step by step, then provide your final answer inside <answer>...</answer> tags.
Inside the tags, output only the single choice label, such as A or C.

Example:
<answer>B</answer>"""

OFFICEQA_SYSTEM = """You are an expert financial document analyst answering questions about U.S. Treasury Bulletin data.

## Task Format
You will receive CONTEXT (parsed pages from Treasury Bulletins, including tables) and a QUESTION.
Extract the exact values from the context; compute carefully when the question requires arithmetic
(totals, changes, conversions). Track each operand's period, unit, and scale.

## Answer Format
Provide your final answer inside <answer>...</answer> tags. Output only the final value or short
phrase — no unit words like million/billion/dollars unless asked; keep the number format plain.

Example:
<answer>2,602</answer>"""

HARDMATH_SYSTEM = """You are an expert problem solver working on competition-level problems.

## Task Format
You will receive one problem. Solve it exactly; do not approximate unless the problem asks for a
decimal value.

## Answer Format
Reason step by step, then give ONLY the final answer inside <answer>...</answer> tags — a number, a
choice letter, or a set of letters, with no units and no commas.

Example:
<answer>42</answer>"""

STARK_SYSTEM = """You are an expert at retrieval over a semi-structured knowledge base.

## Task Format
You will receive one natural-language query and a list of candidate entities from the knowledge
base. Exactly one candidate satisfies every constraint in the query. Check the entity type the
query asks for first, then verify each relational constraint against the candidate.

## Answer Format
Think step by step, then provide your final answer inside <answer>...</answer> tags.
Inside the tags, output only the single choice label, such as A or C.

Example:
<answer>B</answer>"""

STARK_TYPE_SYSTEM = """You are an expert at retrieval over a semi-structured knowledge base.

## Task Format
You will receive one natural-language query over the knowledge base. Decide which entity type the
answer to the query belongs to. Every query has an answer of exactly one type.

## Answer Format
Think step by step, then provide your final answer inside <answer>...</answer> tags.
Inside the tags, output only the single choice label, such as A or C.

Example:
<answer>B</answer>"""

_MAX_CONTEXT_CHARS = 6000
_CHOICE_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]


def truncate_context(context: str, max_chars: int = _MAX_CONTEXT_CHARS) -> str:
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


def build_searchqa_user(question: str, context: str, max_chars: int = _MAX_CONTEXT_CHARS) -> str:
    context = truncate_context(context, max_chars)
    return f"## Context\n{context}\n\n## Question\n{question}"


def _format_choices(choices: list[dict]) -> str:
    return "\n".join(f"{c['label']}. {c['text']}" for c in choices)


def build_mcq_user(item: dict) -> str:
    return f"## Question\n{item['question']}\n\n## Choices\n{_format_choices(item['choices'])}"


def load_split_items(split_dir: str, split: str) -> list[dict]:
    path = os.path.join(split_dir, split, "items.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"split file not found: {path}")
    with open(path) as f:
        return json.load(f)


def load_searchqa_tasks(split_dir: str, split: str, shaped: bool = True,
                        max_context_chars: int = _MAX_CONTEXT_CHARS) -> list[dict]:
    tasks = []
    for item in load_split_items(split_dir, split):
        tasks.append({
            "system": SEARCHQA_SYSTEM,
            "prompt": build_searchqa_user(item["question"], item.get("context", ""), max_context_chars),
            "answers": list(item["answers"]),
            "shaped": shaped,
            "id": item.get("key") or item.get("id"),
        })
    return tasks


def _mcq_tasks(split_dir: str, split: str, shaped: bool, augment: int = 1,
               system: str = LIVEMATH_SYSTEM) -> list[dict]:
    k = augment if (split == "train" and augment > 1) else 1
    tasks = []
    for raw in load_split_items(split_dir, split):
        for s in range(k):
            item = _shuffle_item_choices(raw, seed=42 + s)
            correct = item["correct_choice"]
            correct_label = correct["label"] if isinstance(correct, dict) else str(correct)
            tasks.append({
                "system": system,
                "prompt": build_mcq_user(item),
                "choices": item["choices"],
                "correct_label": str(correct_label).strip().upper().rstrip(".):"),
                "shaped": shaped,
                "id": f"{item.get('id')}#{s}" if k > 1 else item.get("id"),
            })
    return tasks


def load_livemath_tasks(split_dir: str, split: str, shaped: bool = True, augment: int = 1, **_) -> list[dict]:
    return _mcq_tasks(split_dir, split, shaped, augment=augment)


def load_gpqa_tasks(split_dir: str, split: str, shaped: bool = True, augment: int = 1, **_) -> list[dict]:
    return _mcq_tasks(split_dir, split, shaped, augment=augment)


def load_mcq_tasks(split_dir: str, split: str, shaped: bool = True, augment: int = 1, **_) -> list[dict]:
    return _mcq_tasks(split_dir, split, shaped, augment=augment)


def load_stark_tasks(split_dir: str, split: str, shaped: bool = True, augment: int = 1, **_) -> list[dict]:
    return _mcq_tasks(split_dir, split, shaped, augment=augment, system=STARK_SYSTEM)


def load_stark_type_tasks(split_dir: str, split: str, shaped: bool = True, augment: int = 1, **_) -> list[dict]:
    return _mcq_tasks(split_dir, split, shaped, augment=augment, system=STARK_TYPE_SYSTEM)


def load_officeqa_tasks(split_dir: str, split: str, shaped: bool = True,
                        max_context_chars: int = 16000, **_) -> list[dict]:
    tasks = []
    for item in load_split_items(split_dir, split):
        ctx = (item.get("context") or "")[:max_context_chars]
        tasks.append({
            "system": OFFICEQA_SYSTEM,
            "prompt": f"## Context\n{ctx}\n\n## Question\n{item['question']}",
            "answers": list(item["answers"]),
            "shaped": shaped,
            "id": item.get("id"),
        })
    return tasks


def load_hardmath_tasks(split_dir: str, split: str, shaped: bool = True, **_) -> list[dict]:
    tasks = []
    for item in load_split_items(split_dir, split):
        tasks.append({
            "system": HARDMATH_SYSTEM,
            "prompt": f"## Problem\n{item['question']}",
            "answers": list(item["answers"]) if isinstance(item.get("answers"), list)
                       else [item.get("answers")],
            "shaped": shaped,
            "id": item.get("key") or item.get("id"),
        })
    return tasks


DATASET_LOADERS: dict[str, Callable[..., list[dict]]] = {
    "searchqa": load_searchqa_tasks,
    "searchqa_their400": load_searchqa_tasks,
    "hotpotqa": load_searchqa_tasks,
    "drop": load_searchqa_tasks,
    "bbh_dyck_languages": load_hardmath_tasks,
    "bbh_word_sorting": load_hardmath_tasks,
    "bbh_tracking_shuffled_objects_seven_objects": load_hardmath_tasks,
    "bbh_multistep_arithmetic_two": load_hardmath_tasks,
    "bbh_logical_deduction_seven_objects": load_hardmath_tasks,
    "bbh_temporal_sequences": load_hardmath_tasks,
    "bbh_geometric_shapes": load_hardmath_tasks,
    "bbh_salient_translation_error_detection": load_hardmath_tasks,
    "aime": load_hardmath_tasks,
    "jeebench": load_hardmath_tasks,
    "theoremqa": load_hardmath_tasks,
    "officeqa": load_officeqa_tasks,
    "livemath": load_livemath_tasks,
    "gpqa": load_gpqa_tasks,
    "arc": load_mcq_tasks,
    "openbookqa": load_mcq_tasks,
    "csqa": load_mcq_tasks,
    "sciq": load_mcq_tasks,
    "qasc": load_mcq_tasks,
    "boolq": load_mcq_tasks,
    "stark_prime": load_stark_tasks,
    "stark_prime_proc": load_stark_tasks,
    "stark_prime_full": load_stark_tasks,
    "stark_mag_full": load_stark_tasks,
    "stark_prime_snip": load_stark_tasks,
    "stark_mag_snip": load_stark_tasks,
    "stark_prime_type": load_stark_type_tasks,
    "stark_mag": load_stark_tasks,
    "stark_mag_type": load_stark_type_tasks,
    "stark_amazon": load_stark_tasks,
    "stark_amazon_type": load_stark_type_tasks,
}


def gold_target_text(task: dict, reward_name: str) -> str:
    if reward_name in ("searchqa", "searchqa_their400", "officeqa", "aime", "jeebench",
                       "theoremqa", "hotpotqa", "drop") or reward_name.startswith("bbh_"):
        gold = (task.get("answers") or [""])[0]
    else:
        gold = task.get("correct_label", "")
    return f"<answer>{str(gold).strip()}</answer>"


def _normalize_label(text: str) -> str:
    return str(text).strip().upper().rstrip(".):")


def _coerce_choices(raw_choices) -> list[dict]:
    if isinstance(raw_choices, list):
        choices = []
        for idx, item in enumerate(raw_choices):
            if isinstance(item, dict):
                label = str(item.get("label") or _CHOICE_LABELS[idx]).strip()
                text = str(item.get("text") or "").strip()
            else:
                label = _CHOICE_LABELS[idx]
                text = str(item).strip()
            if text:
                choices.append({"label": label, "text": text})
        return choices
    if isinstance(raw_choices, dict):
        labels = sorted(raw_choices.keys())
        return [
            {"label": str(label).strip(), "text": str(raw_choices[label]).strip()}
            for label in labels
            if str(raw_choices[label]).strip()
        ]
    return []


def _normalize_item(item: dict, row_idx: int) -> dict:
    mcq = item.get("mcq", {}) if isinstance(item.get("mcq"), dict) else {}
    question = str(mcq.get("question") or item.get("question") or "").strip()
    choices = _coerce_choices(mcq.get("choices") or item.get("choices") or [])
    correct = mcq.get("correct_choice") or item.get("correct_choice") or {}
    if isinstance(correct, dict):
        correct_label = _normalize_label(correct.get("label", ""))
        correct_text = str(correct.get("text") or "").strip()
    else:
        correct_label = _normalize_label(correct)
        correct_text = ""

    choice_by_label = {_normalize_label(c["label"]): c["text"] for c in choices}
    if correct_label and not correct_text:
        correct_text = choice_by_label.get(correct_label, "")
    if correct_label and correct_text and correct_label not in choice_by_label:
        choices.append({"label": correct_label, "text": correct_text})
        choices.sort(key=lambda c: _CHOICE_LABELS.index(c["label"]) if c["label"] in _CHOICE_LABELS else len(_CHOICE_LABELS))

    month = str(item.get("month") or "").strip()
    item_no = item.get("no", row_idx + 1)
    item_id = f"{month}:{item_no}" if month else str(item_no)
    return {
        "id": item_id, "month": month, "no": item_no,
        "question": question, "choices": choices,
        "correct_choice": {"label": correct_label, "text": correct_text},
    }


def _shuffle_item_choices(item: dict, seed: int = 42) -> dict:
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


def resolve_livemath_manifest(manifest_dir: str, monthly_files: list[str], out_dir: str,
                              seed: int = 42) -> dict[str, int]:
    by_id: dict[str, dict] = {}
    for path in monthly_files:
        with open(path) as f:
            raw = json.load(f)
        for row_idx, item in enumerate(raw):
            norm = _normalize_item(item, row_idx)
            if norm["question"] and norm["choices"] and norm["correct_choice"]["label"]:
                by_id[norm["id"]] = norm

    counts = {}
    for split in ("train", "val", "test"):
        man = os.path.join(manifest_dir, split, "items.json")
        if not os.path.exists(man):
            continue
        with open(man) as f:
            ids = [row["id"] for row in json.load(f)]
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise KeyError(f"{split}: {len(missing)} manifest ids missing; first={missing[0]!r}")
        items = [by_id[i] for i in ids]
        os.makedirs(os.path.join(out_dir, split), exist_ok=True)
        with open(os.path.join(out_dir, split, "items.json"), "w") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
        counts[split] = len(items)
    return counts
