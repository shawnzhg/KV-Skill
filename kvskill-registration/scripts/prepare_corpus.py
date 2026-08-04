"""Builds a corpus of distinct, self-contained 'skill' texts from Dolly-15k."""

import json
import os
import re
import sys
from pathlib import Path


SRC = Path(os.environ.get(
    "DOLLY_JSONL", str(Path(__file__).resolve().parents[1] / "data" / "dolly.jsonl")))
OUT = Path(__file__).resolve().parents[1] / "data" / "skills_dolly.json"
KEEP = {"open_qa", "general_qa", "brainstorming", "creative_writing", "classification"}


def main():
    n_target = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    seen, skills = set(), []
    for line in SRC.read_text().splitlines():
        d = json.loads(line)
        if d["category"] not in KEEP or d["context"].strip():
            continue
        r = re.sub(r"\s+", " ", d["response"]).strip()
        w = len(r.split())
        if not (25 <= w <= 90):
            continue
        key = r[:60].lower()
        if key in seen:
            continue
        seen.add(key)
        skills.append(r)
        if len(skills) >= n_target:
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(skills, indent=0))
    print(f"wrote {len(skills)} skills -> {OUT}")
    print("example:", skills[0][:160])


if __name__ == "__main__":
    main()
