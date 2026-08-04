"""Materializes HotpotQA and DROP into SearchQA-format item splits."""
import json
import os
import random
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2] / "data"
N_TRAIN, N_TEST = 400, 300


def dump(name, items, rng):
    rng.shuffle(items)
    tr, te = items[:N_TRAIN], items[N_TRAIN:N_TRAIN + N_TEST]
    for split, part in (("train", tr), ("test", te)):
        d = ROOT / f"{name}_split" / split
        d.mkdir(parents=True, exist_ok=True)
        json.dump(part, open(d / "items.json", "w"), indent=1)
    cl = [len(i["context"]) for i in te]
    print(f"{name}: train {len(tr)} / test {len(te)} | ctx chars mean {sum(cl)//len(cl)}")


def hotpot(rng):
    f = hf_hub_download("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet",
                        repo_type="dataset")
    rows = pq.read_table(f).to_pylist()
    items = []
    for r in rows[:3000]:
        titles = r["context"]["title"]
        sents = r["context"]["sentences"]
        paras = [f"[DOC] [TLE] {t} [PAR] " + " ".join(s) for t, s in zip(titles, sents)]
        items.append({"key": r["id"], "question": r["question"].strip(),
                      "context": "\n".join(paras), "answers": [r["answer"].strip()]})
    dump("hotpotqa", items, rng)


def drop(rng):
    f = hf_hub_download("ucinlp/drop", "data/validation-00000-of-00001.parquet",
                        repo_type="dataset")
    rows = pq.read_table(f).to_pylist()
    items, seen = [], set()
    for r in rows:
        if r["query_id"] in seen:
            continue
        seen.add(r["query_id"])
        ans = r["answers_spans"]["spans"]
        if not ans:
            continue
        items.append({"key": r["query_id"], "question": r["question"].strip(),
                      "context": r["passage"].strip(), "answers": [str(a) for a in ans[:4]]})
        if len(items) >= 3000:
            break
    dump("drop", items, rng)


if __name__ == "__main__":
    rng = random.Random(42)
    hotpot(rng)
    drop(rng)
