#!/usr/bin/env python3
"""DocVQA report: collects every DocVQA number on disk and prints a results table."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ROOT = Path(os.environ.get("KVSKILL_ROOT",
                           str(Path(__file__).resolve().parent.parent)))

BACKBONES = {"35b": "Qwen3.6-35B-A3B", "4b": "Qwen3.5-4B"}


def _read(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _fmt(d: dict | None) -> str:
    if not d:
        return "not run yet"
    s = f"**{100 * float(d['em']):.2f}**"
    if "hard" in d:
        s += f"<br><sub>hard {100 * float(d['hard']):.2f}</sub>"
    return s


def _run_dir(k: str, suffix: str) -> Path:
    return ROOT / "runs/rl" / f"kvskill-{k}-docvqa-r32-s42-nodist{suffix}"


def collect(k: str) -> dict:
    cand = [_run_dir(k, "-kl0.03"), _run_dir(k, "")]
    run = next((c for c in cand if c.is_dir()), cand[0])
    seed_run = next((c for c in [_run_dir(k, "-kl0.03-seed"), _run_dir(k, "-seed")]
                     if c.is_dir()), None)
    sk = ROOT / "runs/seedskill" / f"{k}-docvqa"
    return {
        "run": run,
        "no_skill": _read(run / "testeval-theta0/eval_test.json")
                    or _read(sk / "noskill/eval_test.json"),
        "seed_text": _read(sk / "seedskill/eval_test.json"),
        "rl": _read(run / "testeval-best/eval_test.json"),
        "seed_rl": _read(seed_run / "testeval-best/eval_test.json") if seed_run else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true", help="print only the table, for pasting into the doc")
    a = ap.parse_args()

    rows = []
    for k, name in BACKBONES.items():
        c = collect(k)
        rows.append((k, name, c))
        if not a.md:
            print(f"[{k}] run={c['run'].name} exists={c['run'].is_dir()}")
            for col in ("no_skill", "seed_text", "rl", "seed_rl"):
                d = c[col]
                extra = ""
                if d:
                    extra = (f"  n={d.get('n', '?')} hard={d.get('hard')} "
                             f"trunc={d.get('truncated')} skill={d.get('skill') or '-'}")
                print(f"    {col:10s} {_fmt(d):>24s}{extra}")
    print("\n| Backbone | no-skill | text skill | KV-Skill RL | KV-Skill seeded RL |")
    print("|---|---|---|---|---|")
    for k, name, c in rows:
        print(f"| **{name}** | {_fmt(c['no_skill'])} | {_fmt(c['seed_text'])} | "
              f"{_fmt(c['rl'])} | {_fmt(c['seed_rl'])} |")
    print("\n(headline = ANLS x100; hard = share of items with ANLS >= 0.999)")


if __name__ == "__main__":
    main()
