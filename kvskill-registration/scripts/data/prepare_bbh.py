"""Materializes procedural BBH subtasks into skill-registration train/test item splits."""
import json
import os
import random
import re
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2] / "data"

SUBTASKS = [
    "dyck_languages",
    "word_sorting",
    "tracking_shuffled_objects_seven_objects",
    "multistep_arithmetic_two",
    "logical_deduction_seven_objects",
    "temporal_sequences",
    "geometric_shapes",
    "salient_translation_error_detection",
]


def norm_target(t):
    t = str(t).strip()
    m = re.fullmatch(r"\(([A-Z])\)", t)
    return m.group(1) if m else t


def main():
    rng = random.Random(42)
    for sub in SUBTASKS:
        f = hf_hub_download("lukaemon/bbh", f"{sub}/test-00000-of-00001.parquet",
                            repo_type="dataset")
        rows = pq.read_table(f).to_pylist()
        rng.shuffle(rows)
        items = [{"key": f"{sub}_{i}", "question": r["input"].strip(),
                  "answers": [norm_target(r["target"])]} for i, r in enumerate(rows)]
        name = f"bbh_{sub}"
        for split, part in (("train", items[:100]), ("test", items[100:250])):
            d = ROOT / f"{name}_split" / split
            d.mkdir(parents=True, exist_ok=True)
            json.dump(part, open(d / "items.json", "w"), indent=1)
        print(f"{name}: train 100 / test {len(items)-100} | sample target {items[0]['answers'][0]!r}")


if __name__ == "__main__":
    main()
