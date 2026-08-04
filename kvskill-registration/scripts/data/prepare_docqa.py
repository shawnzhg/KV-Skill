"""Materializes the quality and qasper doc-grounded QA datasets into per-document skill docs."""
import json
import os
import random
import re
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2] / "data"
_LAB = ["A", "B", "C", "D", "E", "F"]


def _write(name, docs, train, test):
    dd = ROOT / "skills" / name
    dd.mkdir(parents=True, exist_ok=True)
    for did, text in docs.items():
        (dd / f"{did}.md").write_text(text)
    for split, items in (("train", train), ("test", test)):
        d = ROOT / f"{name}_split" / split
        d.mkdir(parents=True, exist_ok=True)
        json.dump(items, open(d / "items.json", "w"), indent=1)
    ws = [len(t.split()) for t in docs.values()]
    print(f"{name}: {len(docs)} docs (words min {min(ws)} / mean {sum(ws)//len(ws)} / max {max(ws)}) "
          f"| train {len(train)} / test {len(test)}")


def quality(n_docs=20, seed=42):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("emozilla/quality",
                        "data/validation-00000-of-00001-77baeb9538209706.parquet",
                        repo_type="dataset")
    ds = pq.read_table(f).to_pylist()

    import hashlib
    by_doc = {}
    for r in ds:
        art = r["article"]
        h = hashlib.sha1(art.encode()).hexdigest()[:10]
        title = re.sub(r"\W+", "_", art.strip().splitlines()[0][:40]).strip("_") or "doc"
        key = f"{title}_{h}"
        by_doc.setdefault(key, {"text": art, "qs": []})
        by_doc[key]["qs"].append(r)
    keys = sorted(by_doc, key=lambda k: -len(by_doc[k]["qs"]))[:n_docs]
    rng = random.Random(seed)
    docs, train, test = {}, [], []
    for k in keys:
        docs[k] = by_doc[k]["text"]
        qs = list(by_doc[k]["qs"])
        rng.shuffle(qs)
        cut = max(1, int(0.4 * len(qs)))
        for i, q in enumerate(qs):
            opts = q.get("options") or []
            if not opts:
                continue

            gold = q.get("answer")
            try:
                gi = int(gold)
            except (TypeError, ValueError):
                continue
            if gi < 0 or gi >= len(opts):
                continue
            item = {"key": f"{k}_{i}", "doc": k, "question": q["question"].strip(),
                    "choices": [{"label": _LAB[j], "text": str(o).strip()} for j, o in enumerate(opts)],
                    "correct_label": _LAB[gi]}
            (train if i < cut else test).append(item)
    _write("quality", docs, train, test)


def qasper(n_docs=20, seed=42):
    ds = load_dataset("allenai/qasper", split="validation")
    rng = random.Random(seed)
    docs, train, test = {}, [], []
    picked = 0
    for r in ds:
        if picked >= n_docs:
            break
        secs = r["full_text"]["section_name"], r["full_text"]["paragraphs"]
        body = []
        for sname, paras in zip(*secs):
            body.append(f"## {sname}\n" + "\n".join(paras))
        text = f"# {r['title']}\n\n{r['abstract']}\n\n" + "\n\n".join(body)
        if len(text.split()) < 1500:
            continue
        qs = []
        for q, ans in zip(r["qas"]["question"], r["qas"]["answers"]):
            golds = []
            for a in ans["answer"]:
                if a.get("unanswerable"):
                    continue
                fa = (a.get("free_form_answer") or "").strip()
                ev = a.get("extractive_spans") or []
                if fa:
                    golds.append(fa)
                elif ev:
                    golds.append(ev[0])
                elif a.get("yes_no") is not None:
                    golds.append("Yes" if a["yes_no"] else "No")
            golds = [g for g in golds if 0 < len(g.split()) <= 12]
            if golds:
                qs.append({"question": q.strip(), "answers": golds[:3]})
        if len(qs) < 4:
            continue
        did = re.sub(r"\W+", "_", r["title"][:40]).strip("_") or f"paper{picked}"
        docs[did] = text
        rng.shuffle(qs)
        cut = max(1, int(0.4 * len(qs)))
        for i, q in enumerate(qs):
            item = {"key": f"{did}_{i}", "doc": did, **q}
            (train if i < cut else test).append(item)
        picked += 1
    _write("qasper", docs, train, test)


if __name__ == "__main__":
    quality()
