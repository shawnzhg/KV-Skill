"""Materializes LongHealth into per-patient clinical-record skill docs and train/test item."""
import json
import os
import random
import urllib.request
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)

URL = "https://raw.githubusercontent.com/kbressem/LongHealth/main/data/benchmark_v5.json"
ROOT = Path(__file__).resolve().parents[2] / "data"
OUT = ROOT / "longhealth_split"
DOCS = ROOT / "skills" / "longhealth"
_LAB = ["A", "B", "C", "D", "E"]


def main():
    raw = json.load(urllib.request.urlopen(URL, timeout=60))
    DOCS.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    train, test = [], []
    sizes = []
    for pid, p in raw.items():
        texts = p["texts"]
        docs = list(texts.values()) if isinstance(texts, dict) else list(texts)
        record = f"# Clinical record: {p['name']} (DOB {p['birthday']}), diagnosis: {p['diagnosis']}\n\n"
        record += "\n\n---\n\n".join(d.strip() for d in docs)
        (DOCS / f"{pid}.md").write_text(record)
        sizes.append(len(record.split()))

        qs = list(p["questions"])
        rng.shuffle(qs)
        k = max(1, int(0.4 * len(qs)))
        for i, q in enumerate(qs):
            choices, correct = [], None
            for j, key in enumerate(["answer_a", "answer_b", "answer_c", "answer_d", "answer_e"]):
                if q.get(key) is None:
                    continue
                choices.append({"label": _LAB[j], "text": str(q[key]).strip()})
                if str(q[key]).strip() == str(q["correct"]).strip():
                    correct = _LAB[j]
            if correct is None:
                continue
            item = {"key": f"{pid}_q{q['No']}", "patient": pid,
                    "question": q["question"].strip(), "choices": choices,
                    "correct_label": correct}
            (train if i < k else test).append(item)

    for split, items in (("train", train), ("test", test)):
        d = OUT / split
        d.mkdir(parents=True, exist_ok=True)
        json.dump(items, open(d / "items.json", "w"), indent=1)
    print(f"longhealth: {len(raw)} patient records -> {DOCS}")
    print(f"  record words: min {min(sizes)} / mean {sum(sizes)//len(sizes)} / max {max(sizes)}")
    print(f"  questions: train {len(train)} / test {len(test)}")


if __name__ == "__main__":
    main()
