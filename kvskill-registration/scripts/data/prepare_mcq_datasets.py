"""Materializes the ARC, OpenBookQA and CommonsenseQA MCQ benchmarks into items.json splits."""
import json
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "0"
from datasets import load_dataset

LABELS = ["A", "B", "C", "D", "E", "F", "G"]
OUT_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
N_TRAIN, N_VAL, N_TEST = 200, 50, 200


def _norm_choices(texts, labels):
    out = []
    for i, t in enumerate(texts):
        out.append({"label": LABELS[i], "text": str(t).strip()})
    return out


def _answer_idx(answer_key, orig_labels):
    a = str(answer_key).strip()
    if a in orig_labels:
        return list(orig_labels).index(a)

    if a.isdigit():
        idx = int(a)
        return idx - 1 if idx >= 1 and (idx - 1) < len(orig_labels) else idx
    return 0


def conv_arc(split):
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    items = []
    for i, r in enumerate(ds):
        labels = r["choices"]["label"]
        ch = _norm_choices(r["choices"]["text"], labels)
        ai = _answer_idx(r["answerKey"], labels)
        if not (0 <= ai < len(ch)):
            continue
        items.append({"id": r.get("id", f"arc-{split}-{i}"), "question": r["question"],
                      "choices": ch, "correct_choice": {"label": ch[ai]["label"], "text": ch[ai]["text"]}})
    return items


def conv_obqa(split):
    ds = load_dataset("allenai/openbookqa", "main", split=split)
    items = []
    for i, r in enumerate(ds):
        labels = r["choices"]["label"]
        ch = _norm_choices(r["choices"]["text"], labels)
        ai = _answer_idx(r["answerKey"], labels)
        if not (0 <= ai < len(ch)):
            continue
        items.append({"id": r.get("id", f"obqa-{split}-{i}"), "question": r["question_stem"],
                      "choices": ch, "correct_choice": {"label": ch[ai]["label"], "text": ch[ai]["text"]}})
    return items


def conv_csqa(split):

    ds = load_dataset("tau/commonsense_qa", split=split)
    items = []
    for i, r in enumerate(ds):
        labels = r["choices"]["label"]
        ch = _norm_choices(r["choices"]["text"], labels)
        if not r["answerKey"]:
            continue
        ai = _answer_idx(r["answerKey"], labels)
        if not (0 <= ai < len(ch)):
            continue
        items.append({"id": r.get("id", f"csqa-{split}-{i}"), "question": r["question"],
                      "choices": ch, "correct_choice": {"label": ch[ai]["label"], "text": ch[ai]["text"]}})
    return items


SPECS = {
    "arc":       (conv_arc,  {"train": "train", "val": "validation", "test": "test"}),
    "openbookqa": (conv_obqa, {"train": "train", "val": "validation", "test": "test"}),

    "csqa":      (conv_csqa, {"train": "train", "val": "validation", "test": "validation"}),
}
CAPS = {"train": N_TRAIN, "val": N_VAL, "test": N_TEST}


def main():
    for name, (conv, splitmap) in SPECS.items():
        out_dir = os.path.join(OUT_ROOT, f"{name}_split")
        print(f"\n=== {name} -> {out_dir} ===")
        cache = {}
        for split, src in splitmap.items():
            if src not in cache:
                cache[src] = conv(src)
            rows = cache[src]
            if name == "csqa" and src == "validation":
                rows = rows[:N_VAL] if split == "val" else rows[N_VAL:N_VAL + N_TEST]
            else:
                rows = rows[: CAPS[split]]
            d = os.path.join(out_dir, split)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "items.json"), "w") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
            print(f"  {split}: {len(rows)} items")
    print("\nDONE")


if __name__ == "__main__":
    main()
