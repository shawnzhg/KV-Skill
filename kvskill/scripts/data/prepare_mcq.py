"""Materializes CommonsenseQA / OpenBookQA / ARC-Challenge into kvskill's."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from pathlib import Path


ROOT = Path(os.environ.get(
    "KVSKILL_ROOT", str(Path(__file__).resolve().parent.parent.parent)))

N_TRAIN, N_VAL = 400, 200
SPLIT_SEED = 42
CHOICE_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _read_parquet(repo: str, path: str) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(repo_id=repo, filename=path, repo_type="dataset")
    table = pq.read_table(local)
    return table.to_pylist()


def _norm_choices(texts) -> list[dict]:
    return [{"label": CHOICE_LABELS[i], "text": str(t).strip()}
            for i, t in enumerate(texts)]


def _answer_idx(answer_key, orig_labels) -> int:
    a = str(answer_key).strip()
    labels = [str(x).strip() for x in orig_labels]
    if a in labels:
        return labels.index(a)
    if a.isdigit():
        i = int(a)
        return i - 1 if 1 <= i <= len(labels) else i
    return -1


def _convert(rows: list[dict], *, qfield: str, id_prefix: str, split: str) -> list[dict]:
    out, dropped = [], 0
    for i, r in enumerate(rows):
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if len(texts) > len(CHOICE_LABELS):
            dropped += 1
            continue
        ch = _norm_choices(texts)
        ai = _answer_idx(r.get("answerKey", ""), labels)
        if not (0 <= ai < len(ch)):
            dropped += 1
            continue
        out.append({
            "id": str(r.get("id") or f"{id_prefix}-{split}-{i}"),
            "question": str(r[qfield]).strip(),
            "choices": ch,
            "correct_choice": {"label": ch[ai]["label"], "text": ch[ai]["text"]},
        })
    if dropped:
        print(f"    (dropped {dropped} unusable rows from {id_prefix}/{split})")
    return out


SPECS = {
    "arc": dict(
        repo="allenai/ai2_arc",
        files={"train": "ARC-Challenge/train-00000-of-00001.parquet",
               "validation": "ARC-Challenge/validation-00000-of-00001.parquet",
               "test": "ARC-Challenge/test-00000-of-00001.parquet"},
        qfield="question", test_from="test",
        note="ARC-Challenge only (the hard subset); ARC-Easy is not used.",
    ),
    "openbookqa": dict(
        repo="allenai/openbookqa",
        files={"train": "main/train-00000-of-00001.parquet",
               "validation": "main/validation-00000-of-00001.parquet",
               "test": "main/test-00000-of-00001.parquet"},
        qfield="question_stem", test_from="test",
        note="config `main` (question stem only, no retrieved fact appended).",
    ),
    "csqa": dict(
        repo="tau/commonsense_qa",
        files={"train": "data/train-00000-of-00001.parquet",
               "validation": "data/validation-00000-of-00001.parquet"},
        qfield="question", test_from="validation",
        note="native `test` ships UNLABELED -> `validation` (1221) is our test, "
             "so train/val both come out of native train.",
    ),
}


def _pick_train_val(pool: list[dict]) -> tuple[list[dict], list[dict]]:
    by_id = {it["id"]: it for it in pool}
    assert len(by_id) == len(pool), "duplicate ids in pool — split would be ambiguous"
    ids = sorted(by_id)
    random.Random(SPLIT_SEED).shuffle(ids)
    need = N_TRAIN + N_VAL
    if len(ids) < need:
        raise RuntimeError(f"pool has {len(ids)} items, need {need} for train+val")
    return ([by_id[i] for i in ids[:N_TRAIN]],
            [by_id[i] for i in ids[N_TRAIN:need]])


def _audit(items: list[dict]) -> dict:
    gold = {}
    ncho = {}
    qlen = []
    for it in items:
        gold[it["correct_choice"]["label"]] = gold.get(it["correct_choice"]["label"], 0) + 1
        ncho[len(it["choices"])] = ncho.get(len(it["choices"]), 0) + 1
        qlen.append(len(it["question"]) + sum(len(c["text"]) for c in it["choices"]))
    n = max(1, len(items))
    return {
        "n": len(items),
        "gold_label_hist": dict(sorted(gold.items())),

        "majority_label_frac": round(max(gold.values()) / n, 4) if gold else 0.0,
        "n_choices_hist": dict(sorted(ncho.items())),
        "chars_mean": round(statistics.mean(qlen), 1) if qlen else 0,
        "chars_p95": sorted(qlen)[int(0.95 * (len(qlen) - 1))] if qlen else 0,
        "chars_max": max(qlen) if qlen else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="csqa,openbookqa,arc")
    ap.add_argument("--out_root", default=str(ROOT / "data"))
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing <name>_split (default: refuse, so a "
                         "re-run can never silently move the test set under a "
                         "number already reported)")
    a = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    os.environ.setdefault("HF_HOME", str(ROOT / "hf_home"))

    for name in [s.strip() for s in a.datasets.split(",") if s.strip()]:
        spec = SPECS[name]
        out_dir = Path(a.out_root) / f"{name}_split"
        if out_dir.exists() and not a.force:
            print(f"=== {name}: {out_dir} exists — skipping (use --force) ===")
            continue
        print(f"\n=== {name}  ({spec['repo']}) -> {out_dir} ===")
        print(f"    {spec['note']}")

        raw = {}
        for split, path in spec["files"].items():
            rows = _read_parquet(spec["repo"], path)
            raw[split] = _convert(rows, qfield=spec["qfield"], id_prefix=name,
                                  split=split)
            print(f"    native {split:<10} {len(rows):>5} rows -> "
                  f"{len(raw[split]):>5} usable")

        test = raw[spec["test_from"]]
        pool = [it for s, its in raw.items() if s != spec["test_from"] for it in its]
        train, val = _pick_train_val(pool)

        test_ids = {it["id"] for it in test}
        for tag, part in (("train", train), ("val", val)):
            overlap = test_ids & {it["id"] for it in part}
            assert not overlap, f"{name}: {len(overlap)} ids in BOTH {tag} and test"
        assert not ({it["id"] for it in train} & {it["id"] for it in val}), \
            f"{name}: train and val overlap"

        manifest = {
            "dataset": name, "repo": spec["repo"], "files": spec["files"],
            "question_field": spec["qfield"], "test_from": spec["test_from"],
            "note": spec["note"],
            "rule": ("test = full native eval split (in native order); "
                     f"train/val = first {N_TRAIN}/{N_VAL} of the remaining labeled "
                     f"pool after a seed-{SPLIT_SEED} shuffle of id-sorted ids"),
            "split_seed": SPLIT_SEED, "choice_shuffle": False,
            "counts": {"train": len(train), "val": len(val), "test": len(test)},
            "audit": {"train": _audit(train), "val": _audit(val), "test": _audit(test)},
        }
        for split, items in (("train", train), ("val", val), ("test", test)):
            d = out_dir / split
            d.mkdir(parents=True, exist_ok=True)
            (d / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=2))
        (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2))

        for split in ("train", "val", "test"):
            au = manifest["audit"][split]
            print(f"    {split:<6} n={au['n']:<5} gold={au['gold_label_hist']} "
                  f"majority={au['majority_label_frac']:.3f} "
                  f"choices={au['n_choices_hist']} chars mean/p95/max="
                  f"{au['chars_mean']}/{au['chars_p95']}/{au['chars_max']}")
        mf = manifest["audit"]["test"]["majority_label_frac"]
        if mf > 0.40:
            print(f"    test majority-label floor {mf:.3f} is high — a label-only "
                  f"strategy scores that much; check before reporting.")
    print("\nDONE")


if __name__ == "__main__":
    main()
