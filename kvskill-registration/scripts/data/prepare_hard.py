"""Materializes AIME, JEEBench and TheoremQA into train/test item splits."""
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)
from datasets import Value, load_dataset

ROOT = Path(__file__).resolve().parents[2] / "data"


def dump(name, train, test):
    for split, items in (("train", train), ("test", test)):
        d = ROOT / f"{name}_split" / split
        d.mkdir(parents=True, exist_ok=True)
        json.dump(items, open(d / "items.json", "w"), indent=1)
    print(f"{name}: train {len(train)} / test {len(test)}")


def aime():
    av = load_dataset("AI-MO/aimo-validation-aime", split="train")
    train = [{"key": f"aime_{r['url'].split('/')[-1]}", "question": r["problem"],
              "answers": [str(int(r["answer"]))]}
             for r in av if "2024" not in r["url"]]
    a24 = load_dataset("Maxwell-Jia/AIME_2024", split="train")
    a25 = load_dataset("yentinglin/aime_2025", split="train")
    test = [{"key": f"aime24_{r['ID']}", "question": r["Problem"], "answers": [str(int(r["Answer"]))]}
            for r in a24]
    test += [{"key": f"aime25_{r['id']}", "question": r["problem"], "answers": [str(int(r["answer"]))]}
             for r in a25]
    dump("aime", train, test)


def jeebench():
    ds = load_dataset("daman1209arora/jeebench", split="test")
    keep = [r for r in ds if r["type"] in ("MCQ", "Integer")]
    rng = random.Random(42)
    by_sub = {}
    for r in keep:
        by_sub.setdefault((r["subject"], r["type"]), []).append(r)
    train, test = [], []
    for grp in by_sub.values():
        rng.shuffle(grp)
        k = max(1, int(0.4 * len(grp)))
        for i, r in enumerate(grp):
            item = {"key": f"jee_{r['index']}", "question": r["question"].strip(),
                    "answers": [str(r["gold"]).strip()], "subject": r["subject"], "qtype": r["type"]}
            (train if i < k else test).append(item)
    rng.shuffle(train); rng.shuffle(test)
    dump("jeebench", train, test)


def theoremqa():

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("TIGER-Lab/TheoremQA", "data/test-00000-of-00001.parquet", repo_type="dataset")
    tbl = pq.read_table(f).to_pylist()
    keep = []
    for i, r in enumerate(tbl):
        pic = r.get("Picture")
        if pic and (not isinstance(pic, dict) or pic.get("bytes") or pic.get("path")):
            continue
        if r["Answer_type"] not in ("integer", "float", "bool"):
            continue
        ans = str(r["Answer"]).strip()
        keep.append({"key": f"thm_{i}", "question": r["Question"].strip(),
                     "answers": [ans], "qtype": r["Answer_type"]})
    rng = random.Random(42)
    rng.shuffle(keep)
    dump("theoremqa", keep[:300], keep[300:])


if __name__ == "__main__":
    aime(); jeebench(); theoremqa()
