"""Evaluates a frozen base model with a text skill in the system prompt."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from kvskill.dims import FlexAuto
from kvskill.runtime import cut_at_answer, decode_for_reward, generate_batch
from kvskill.chat import is_harmony, stop_token_ids, tokenize_prompt
from kvskill.rl.tasks import TASKS, get_task


def _tok(flex, messages, effort=None):
    return tokenize_prompt(flex.tokenizer, messages, enable_thinking=False,
                           reasoning_effort=effort, max_tokens=None)


@torch.no_grad()
def eval_condition(flex, task, items, skill_text, *, eos_ids, pad_id, max_new,
                   chunk, harmony, effort, label, dump_path=None):
    t0 = time.time()
    prompts = [_tok(flex, task._mod.build_messages(it, skill_content=skill_text),
                    effort=effort) for it in items]
    plens = [len(p) for p in prompts]
    resp = generate_batch(flex, prompt_rows=prompts, eos_ids=eos_ids, pad_id=pad_id,
                          max_new_tokens=max_new, temperature=0.0, chunk=chunk)
    correct = 0.0
    rlens, rows = [], []
    for it, r in zip(items, resp):
        text = cut_at_answer(decode_for_reward(flex.tokenizer, r, harmony=harmony))
        em = task.reward(text, it)
        correct += em
        rlens.append(len(r))
        rows.append({"id": it.get("id"), "em": em, "resp_len": len(r),
                     "resp": text[-200:]})
    n = len(items)

    trunc = sum(1 for L in rlens if L >= max_new)
    res = dict(
        label=label, n=n, em=round(correct / max(1, n), 4),
        trunc=trunc, trunc_frac=round(trunc / max(1, n), 4), max_new=max_new,
        prompt_len_max=max(plens), prompt_len_mean=round(sum(plens) / max(1, n), 1),
        resp_len_max=max(rlens), resp_len_mean=round(sum(rlens) / max(1, n), 1),
        secs=round(time.time() - t0, 1))
    print(f"[{label}] n={n} EM={res['em']:.4f} "
          f"trunc={trunc}/{n} ({res['trunc_frac'] * 100:.1f}%)  "
          f"plen<= {max(plens)}  rlen<= {max(rlens)} (mean {res['resp_len_mean']:.0f})  "
          f"[{res['secs']:.0f}s]", flush=True)
    if dump_path is not None:
        with open(dump_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    return res


def _run(flex, task, items, skill_text, *, mode, eos_ids, pad_id, max_new, chunk,
         harmony, effort, outdir=None, tag=""):
    out = {}
    if mode in ("both", "noskill"):
        out["noskill"] = eval_condition(
            flex, task, items, "", eos_ids=eos_ids, pad_id=pad_id, max_new=max_new,
            chunk=chunk, harmony=harmony, effort=effort, label=f"{tag}no-skill",
            dump_path=(str(outdir / "per_item_noskill.jsonl") if outdir else None))
    if mode in ("both", "textskill"):
        out["textskill"] = eval_condition(
            flex, task, items, skill_text, eos_ids=eos_ids, pad_id=pad_id,
            max_new=max_new, chunk=chunk, harmony=harmony, effort=effort,
            label=f"{tag}text-skill",
            dump_path=(str(outdir / "per_item_textskill.jsonl") if outdir else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--model", default="zai-org/GLM-4.7-Flash")
    ap.add_argument("--skill", required=True, help="skill text file")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--max_new", type=int, required=True,
                    help="SearchQA 2048 (face A) / LiveMath 8000 (face B), == KV-Skill TEST_MAXNEW")
    ap.add_argument("--gen_chunk", type=int, default=8, help="HF generation wave size (GLM=8)")
    ap.add_argument("--mode", default="both", choices=["both", "noskill", "textskill"])
    ap.add_argument("--limit", type=int, default=0, help="cap items (debug)")
    ap.add_argument("--smoke_first", type=int, default=0,
                    help=">0: run this many items (both conditions) FIRST as a "
                         "harness sanity pass, then the full split — one model load")
    ap.add_argument("--out", default="", help="output dir for per-item dumps + summary")
    a = ap.parse_args()

    task = get_task(a.task)
    pool = {"train": task.train_items, "val": task.val_items,
            "test": task.test_items}[a.split]
    items = pool[: a.limit] if a.limit else pool
    skill_text = open(a.skill).read()

    flex = FlexAuto(a.model)
    eos_ids = stop_token_ids(flex.tokenizer,
                             getattr(flex.model, "generation_config", None))
    pad_id = (flex.tokenizer.pad_token_id if flex.tokenizer.pad_token_id is not None
              else next(iter(eos_ids)))
    harmony = is_harmony(flex.tokenizer)
    effort = None
    print(f"[eval_textskill] {flex}\n  task={a.task} split={a.split} "
          f"n={len(items)} max_new={a.max_new} chunk={a.gen_chunk} "
          f"skill={a.skill} harmony={harmony}", flush=True)

    outdir = Path(a.out) if a.out else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)

    if a.smoke_first:
        print(f"=== SMOKE ({a.smoke_first} items, both conditions) ===", flush=True)
        _run(flex, task, items[: a.smoke_first], skill_text, mode="both",
             eos_ids=eos_ids, pad_id=pad_id, max_new=a.max_new, chunk=a.gen_chunk,
             harmony=harmony, effort=effort, outdir=None, tag="smoke ")

    print(f"=== FULL ({len(items)} items) ===", flush=True)
    results = _run(flex, task, items, skill_text, mode=a.mode, eos_ids=eos_ids,
                   pad_id=pad_id, max_new=a.max_new, chunk=a.gen_chunk,
                   harmony=harmony, effort=effort, outdir=outdir)

    summary = dict(task=a.task, model=a.model, split=a.split, n=len(items),
                   max_new=a.max_new, gen_chunk=a.gen_chunk, skill=a.skill,
                   results=results)
    print("[summary] " + json.dumps(summary), flush=True)
    if outdir:
        (outdir / f"summary_{a.task}.json").write_text(json.dumps(summary, indent=2))
        print(f"[eval_textskill] wrote {outdir}/summary_{a.task}.json", flush=True)


if __name__ == "__main__":
    main()
