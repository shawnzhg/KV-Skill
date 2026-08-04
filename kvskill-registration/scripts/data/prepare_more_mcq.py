"""Materialize three more real benchmarks (SciQ, QASC, BoolQ) into items.json MCQ format."""
import json, os
os.environ["HF_HUB_OFFLINE"] = "0"
from datasets import load_dataset

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
N = {"train": 200, "val": 50, "test": 200}
L = ["A", "B", "C", "D"]


def rows_sciq(split):
    ds = load_dataset("allenai/sciq", split=split)
    out = []
    for i, r in enumerate(ds):
        ch = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        ch_s = sorted(set(x.strip() for x in ch if x.strip()))
        if r["correct_answer"].strip() not in ch_s or len(ch_s) < 2:
            continue
        choices = [{"label": L[j], "text": t} for j, t in enumerate(ch_s[:4])]
        cor = next(c for c in choices if c["text"] == r["correct_answer"].strip())
        out.append({"id": f"sciq-{split}-{i}", "question": r["question"].strip(),
                    "choices": choices, "correct_choice": cor})
    return out


def rows_qasc(split):
    ds = load_dataset("allenai/qasc", split=split)
    out = []
    for i, r in enumerate(ds):
        labs = r["choices"]["label"]; txts = r["choices"]["text"]
        if r["answerKey"] not in labs:
            continue
        choices = [{"label": l, "text": t.strip()} for l, t in zip(labs, txts)]
        cor = choices[labs.index(r["answerKey"])]
        out.append({"id": f"qasc-{split}-{i}", "question": r["question"].strip(),
                    "choices": choices, "correct_choice": cor})
    return out


def rows_boolq(split):
    ds = load_dataset("google/boolq", split=split)
    out = []
    for i, r in enumerate(ds):
        choices = [{"label": "A", "text": "True"}, {"label": "B", "text": "False"}]
        cor = choices[0] if r["answer"] else choices[1]
        q = f"Passage: {r['passage'].strip()[:1200]}\n\nQuestion: {r['question'].strip()}? True or False?"
        out.append({"id": f"boolq-{split}-{i}", "question": q, "choices": choices, "correct_choice": cor})
    return out


SPECS = {
    "sciq":  (rows_sciq,  {"train": "train", "val": "validation", "test": "test"}),
    "qasc":  (rows_qasc,  {"train": "train", "val": "validation", "test": "validation"}),
    "boolq": (rows_boolq, {"train": "train", "val": "validation", "test": "validation"}),
}

for name, (fn, smap) in SPECS.items():
    cache = {}
    for split, src in smap.items():
        if src not in cache:
            cache[src] = fn(src)
        rows = cache[src]
        if name in ("qasc", "boolq") and src == "validation":
            rows = rows[:N["val"]] if split == "val" else rows[N["val"]:N["val"] + N["test"]]
        else:
            rows = rows[:N[split]]
        d = os.path.join(OUT, f"{name}_split", split); os.makedirs(d, exist_ok=True)
        json.dump(rows, open(os.path.join(d, "items.json"), "w"), ensure_ascii=False, indent=1)
        print(f"{name}/{split}: {len(rows)}")
print("DONE")
