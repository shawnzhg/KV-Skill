#!/usr/bin/env python3
"""Materialize the SkillOpt DocVQA split into a runnable split_dir + image files."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


ROOT = Path(os.environ.get("KVSKILL_ROOT",
                           str(Path(__file__).resolve().parent.parent)))
MANIFEST = ROOT / "third_party/SkillOpt/data/docvqa_id_split"
SPLITS = ("train", "val", "test")
COLUMNS = ["questionId", "docId", "question", "answer", "image_path", "topic",
           "ucsf_document_id", "ucsf_document_page_no", "source_split"]
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def read_manifest() -> dict[str, list[dict]]:
    out = {}
    for s in SPLITS:
        items = json.loads((MANIFEST / s / "items.json").read_text())
        out[s] = items
        print(f"  [manifest] {s}: {len(items)} items")
    meta = json.loads((MANIFEST / "split_manifest.json").read_text())
    want = meta["counts"]
    got = {s: len(out[s]) for s in SPLITS}
    assert want == got, f"manifest counts {want} != items.json counts {got}"
    return out


def download_shards(repo: str, config: str, split: str, revision: str) -> list[str]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(repo, revision=revision)
    names = sorted(s.rfilename for s in info.siblings
                   if s.rfilename.startswith(f"{config}/{split}-")
                   and s.rfilename.endswith(".parquet"))
    assert names, f"{repo}@{revision}: no {config}/{split}-*.parquet"
    print(f"  [hub] {len(names)} shard(s) for {config}/{split} @ {revision[:8]}")
    return [hf_hub_download(repo, n, repo_type="dataset", revision=revision)
            for n in names]


def scan_rows(paths: list[str], wanted: set[str]) -> dict[str, dict]:
    import pyarrow.parquet as pq

    found: dict[str, dict] = {}
    for p in paths:
        f = pq.ParquetFile(p)
        for rg in range(f.num_row_groups):
            tbl = f.read_row_group(rg)
            ids = tbl.column("questionId").to_pylist()
            hit = [i for i, q in enumerate(ids) if q in wanted and q not in found]
            if not hit:
                continue
            for i in hit:
                found[ids[i]] = {c: tbl.column(c)[i].as_py() for c in tbl.column_names}
        print(f"  [scan] {Path(p).name}: cumulative {len(found)}/{len(wanted)}")
        if len(found) == len(wanted):
            break
    return found


def write_image(blob: dict, dest: Path) -> None:
    data = blob["bytes"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if data[:8] == _PNG_MAGIC:
        dest.write_bytes(data)
        return
    import io

    from PIL import Image

    Image.open(io.BytesIO(data)).save(dest, format="PNG")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/docvqa/splits"))
    ap.add_argument("--images", default=str(ROOT / "data/docvqa_images"))
    ap.add_argument("--repo", default="lmms-lab/DocVQA")
    ap.add_argument("--config", default="DocVQA")
    ap.add_argument("--hf_split", default="validation")
    ap.add_argument("--revision",
                    default="539088ef8a8ada01ac8e2e6d4e372586748a265e")
    ap.add_argument("--force", action="store_true",
                    help="re-write images that already exist")
    a = ap.parse_args()

    man = read_manifest()
    wanted = {str(it["questionId"]) for s in SPLITS for it in man[s]}
    n_ids = sum(len(man[s]) for s in SPLITS)
    assert len(wanted) == n_ids, \
        f"duplicate questionId across splits ({len(wanted)} unique of {n_ids})"

    rows = scan_rows(download_shards(a.repo, a.config, a.hf_split, a.revision),
                     wanted)
    missing = sorted(wanted - set(rows))
    assert not missing, (
        f"{len(missing)} manifest questionIds are absent from "
        f"{a.repo}@{a.revision[:8]} {a.config}/{a.hf_split} (e.g. {missing[:5]}) "
        "— refusing to write a short split")

    img_root = Path(a.images)
    out_root = Path(a.out)
    for s in SPLITS:
        recs = []
        for it in man[s]:
            qid = str(it["questionId"])
            r = rows[qid]
            dest = img_root / Path(it["image_path"]).name
            if a.force or not dest.exists():
                write_image(r["image"], dest)
            assert dest.stat().st_size > 0, f"empty image {dest}"
            answers = [str(x) for x in (r["answers"] or [])]
            assert answers, f"{qid}: no gold answers in the source row"
            recs.append({
                "questionId": qid,
                "docId": str(r["docId"]),
                "question": r["question"],
                "answer": repr(answers),
                "image_path": str(dest),
                "topic": "|".join(r["question_types"] or []) or "docvqa",
                "ucsf_document_id": r["ucsf_document_id"],
                "ucsf_document_page_no": str(r["ucsf_document_page_no"]),
                "source_split": str(it.get("source_split") or a.hf_split),
            })
        d = out_root / s
        d.mkdir(parents=True, exist_ok=True)
        with (d / f"{s}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(recs)
        print(f"  [write] {d}/{s}.csv: {len(recs)} rows")


    import sys
    sys.path.insert(0, str(ROOT / "third_party/SkillOpt"))
    from skillopt.envs.docvqa.dataloader import DocVQADataLoader

    dl = DocVQADataLoader(split_dir=str(out_root), split_mode="split_dir")
    dl.setup({"split_dir": str(out_root)})
    for s in SPLITS:
        items = dl.get_split(s) if hasattr(dl, "get_split") else dl._splits[s]
        assert len(items) == len(man[s]), (s, len(items), len(man[s]))
        ids = [str(x["id"]) for x in items]
        assert ids == [str(x["questionId"]) for x in man[s]], \
            f"{s}: row order does not match the manifest"
        for x in items:
            assert x["answers"], f"{s}/{x['id']}: answers did not parse"
            assert os.path.exists(x["image_path"]), \
                f"{s}/{x['id']}: image missing at {x['image_path']}"
        print(f"  [verify] {s}: {len(items)} items, answers+images OK")
    print("[materialize_docvqa] done")


if __name__ == "__main__":
    main()
