"""Matched-protocol eval: base / text / KV / wrong-skill at one shared generation budget."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from kvskill_registration.config import load_config
from kvskill_registration.task_trainer import Stage2Trainer
from kvskill_registration.tasks import DATASET_LOADERS
from kvskill_registration.scorers import has_answer_tag


class StopOnAnswerClose(StoppingCriteria):

    def __init__(self, tok, prompt_len: int):
        self.tok = tok
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kw):
        tail = self.tok.decode(input_ids[0, self.prompt_len:][-8:], skip_special_tokens=True)
        if "</answer>" in tail:
            return True
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0, help="0 = full split; else seeded random sample")
    ap.add_argument("--budget", type=int, default=1024, help="max_new_tokens for EVERY condition")
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/matched_eval")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    tr = Stage2Trainer(cfg)
    tr.itf.load_state_dict(torch.load(args.ckpt, map_location=tr.device))
    tr.itf.eval()

    t = cfg.task
    load = DATASET_LOADERS[t.name]
    tasks = (load(t.data_dir, args.split, max_context_chars=t.max_context_chars)
             if t.name == "searchqa" else load(t.data_dir, args.split))
    if args.n and args.n < len(tasks):
        rng = random.Random(args.sample_seed)
        tasks = rng.sample(tasks, args.n)
    n = len(tasks)
    metric = "F1" if t.name == "searchqa" else "acc"
    print(f"MATCHED EVAL | task={t.name} split={args.split} n={n} budget={args.budget} "
          f"| ckpt={args.ckpt}", flush=True)

    @torch.no_grad()
    def gen(task, skill, hard=False):
        tr.inj.unload() if (skill is None or hard) else tr.inj.load(skill)
        _, _, p = tr._example(task, None, system=tr._hard_system(task) if hard else None)
        stop = StoppingCriteriaList([StopOnAnswerClose(tr.tok, p.shape[1])])
        out = tr.model.generate(input_ids=p, max_new_tokens=args.budget, do_sample=False,
                                stopping_criteria=stop)
        tr.inj.unload()
        g = tr.tok.decode(out[0, p.shape[1]:], skip_special_tokens=True)
        return g, out.shape[1] - p.shape[1]

    conds = ["base", "text", "kv", "wrong"]
    os.makedirs(args.out, exist_ok=True)
    stem = f"{t.name}_{args.split}_n{n}_b{args.budget}"

    ckpt_path = f"{args.out}/{stem}.ckpt.jsonl"
    rows = []
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            rows = [json.loads(l) for l in f if l.strip()][:n]
        print(f"resuming from checkpoint: {len(rows)} items done", flush=True)

    score = {c: 0.0 for c in conds}
    tag = {c: 0 for c in conds}
    trunc = {c: 0 for c in conds}
    toks = {c: 0 for c in conds}
    for r in rows:
        for c in conds:
            score[c] += r[c]["score"]
            tag[c] += has_answer_tag(r[c]["gen"])
            toks[c] += r[c]["ntok"]
            if r[c]["ntok"] >= args.budget and not has_answer_tag(r[c]["gen"]):
                trunc[c] += 1
    t0 = time.time()
    done0 = len(rows)
    ck = open(ckpt_path, "a")
    for i in range(done0, n):
        task = tasks[i]
        wrong = tr.eval_distractors[i % len(tr.eval_distractors)]
        outs = {}
        for c, (sk, hard) in {"base": (None, False), "text": (None, True),
                              "kv": (tr.skill, False), "wrong": (wrong, False)}.items():
            g, ntok = gen(task, sk, hard=hard)
            s = tr._score(task, g)
            outs[c] = {"gen": g, "score": s, "ntok": ntok}
            score[c] += s
            tag[c] += has_answer_tag(g)
            toks[c] += ntok
            if ntok >= args.budget and not has_answer_tag(g):
                trunc[c] += 1
        rows.append({"id": task.get("id"), **{c: outs[c] for c in conds}})
        ck.write(json.dumps(rows[-1]) + "\n")
        ck.flush()
        if (i + 1) % 20 == 0 or i + 1 == n:
            el = time.time() - t0
            line = " ".join(f"{c}={score[c]/(i+1):.3f}" for c in conds)
            print(f"  [{i+1}/{n}] {metric} {line} | {el/max(i+1-done0,1):.1f}s/item", flush=True)
    ck.close()
    summary = {
        "task": t.name, "split": args.split, "n": n, "budget": args.budget,
        "sample_seed": args.sample_seed, "ckpt": args.ckpt, "metric": metric,
        "scores": {c: score[c] / n for c in conds},
        "tag_rate": {c: tag[c] / n for c in conds},
        "trunc_rate": {c: trunc[c] / n for c in conds},
        "mean_gen_tokens": {c: toks[c] / n for c in conds},
    }
    with open(f"{args.out}/{stem}.json", "w") as f:
        json.dump({"summary": summary, "items": rows}, f, indent=1)

    print(f"\n==== MATCHED RESULT ({t.name}, {metric}, n={n}, budget={args.budget}) ====")
    for c in conds:
        print(f"  {c:6s} {score[c]/n:.4f}  tag-rate {tag[c]/n:.2f}  trunc {trunc[c]/n:.2f}  "
              f"mean-gen-toks {toks[c]/n:.0f}")
    print(f"  KV - text = {score['kv']/n - score['text']/n:+.4f} | "
          f"identity (kv-wrong) = {score['kv']/n - score['wrong']/n:+.4f}")
    print(f"  saved -> {args.out}/{stem}.json")


if __name__ == "__main__":
    main()
