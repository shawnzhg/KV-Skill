"""Evaluates a SoftSkill soft-prefix checkpoint under the matched eval protocol."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from kvskill_registration.tasks import DATASET_LOADERS
from kvskill_registration.scorers import searchqa_metrics, mcq_is_correct, has_answer_tag

HUB = "Qwen/Qwen3.5-4B"

ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
SPLITS = {
    "searchqa": f"{ROOT}/KV_skill/data/searchqa_split",
    "livemath": f"{ROOT}/KV_skill/data/livemathematicianbench_split",
}


class StopOnAnswerClose(StoppingCriteria):
    def __init__(self, tok):
        self.tok = tok

    def __call__(self, input_ids, scores, **kw):

        return "</answer>" in self.tok.decode(input_ids[0, -8:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(SPLITS))
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/matched_eval_prefix")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(HUB)
    model = AutoModelForCausalLM.from_pretrained(HUB, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    embed = model.get_input_embeddings()

    ck = torch.load(args.prefix, map_location="cpu")
    prefix = ck["prefix_embeddings"] if isinstance(ck, dict) else ck
    prefix = prefix.to("cuda", model.dtype)
    print(f"prefix {tuple(prefix.shape)} from {args.prefix}")

    kw = {"max_context_chars": 6000} if args.task == "searchqa" else {}
    tasks = DATASET_LOADERS[args.task](SPLITS[args.task], "test", **kw)
    if args.n and args.n < len(tasks):
        tasks = random.Random(args.sample_seed).sample(tasks, args.n)
    n = len(tasks)
    metric = "F1" if args.task == "searchqa" else "acc"
    print(f"PREFIX MATCHED EVAL | task={args.task} n={n} budget={args.budget}")

    @torch.no_grad()
    def gen(task):
        msgs = [{"role": "system", "content": task["system"]},
                {"role": "user", "content": task["prompt"]}]
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    enable_thinking=False, return_tensors="pt")
        ids = (x if isinstance(x, torch.Tensor) else x["input_ids"]).to("cuda")
        ids = ids if ids.dim() == 2 else ids.unsqueeze(0)
        emb = torch.cat([prefix.unsqueeze(0), embed(ids)], dim=1)
        mask = torch.ones(emb.shape[:2], dtype=torch.long, device="cuda")
        out = model.generate(inputs_embeds=emb, attention_mask=mask,
                             max_new_tokens=args.budget, do_sample=False,
                             stopping_criteria=StoppingCriteriaList([StopOnAnswerClose(tok)]))
        return tok.decode(out[0], skip_special_tokens=True), out.shape[1]

    def score(task, g):
        if args.task == "searchqa":
            return searchqa_metrics(g, task["answers"])["f1"]
        return float(mcq_is_correct(g, task["choices"], task["correct_label"]))

    os.makedirs(args.out, exist_ok=True)
    stem = f"{args.task}_prefix_n{n}_b{args.budget}"
    ckpt_path = f"{args.out}/{stem}.ckpt.jsonl"
    rows = []
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            rows = [json.loads(l) for l in f if l.strip()][:n]
        print(f"resuming from checkpoint: {len(rows)} items done", flush=True)
    tot = sum(r["score"] for r in rows)
    tag = sum(has_answer_tag(r["gen"]) for r in rows)
    toks = sum(r["ntok"] for r in rows)
    trunc = sum(int(r["ntok"] >= args.budget and not has_answer_tag(r["gen"])) for r in rows)
    t0 = time.time()
    done0 = len(rows)
    ck = open(ckpt_path, "a")
    for i in range(done0, n):
        task = tasks[i]
        g, ntok = gen(task)
        s = score(task, g)
        rows.append({"id": task.get("id"), "gen": g, "score": s, "ntok": ntok})
        ck.write(json.dumps(rows[-1]) + "\n")
        ck.flush()
        tot += s
        tag += has_answer_tag(g)
        toks += ntok
        trunc += int(ntok >= args.budget and not has_answer_tag(g))
        if (i + 1) % 25 == 0 or i + 1 == n:
            print(f"  [{i+1}/{n}] {metric} prefix={tot/(i+1):.3f} | {(time.time()-t0)/max(i+1-done0,1):.1f}s/item", flush=True)
    ck.close()
    summary = {"task": args.task, "n": n, "budget": args.budget, "prefix": args.prefix,
               "metric": metric, "score": tot / n, "tag_rate": tag / n,
               "trunc_rate": trunc / n, "mean_gen_tokens": toks / n}
    json.dump({"summary": summary, "items": rows}, open(f"{args.out}/{stem}.json", "w"), indent=1)
    print(f"\n==== PREFIX RESULT ({args.task}, {metric}, n={n}, budget={args.budget}) ====")
    print(f"  prefix {tot/n:.4f}  tag-rate {tag/n:.2f}  trunc {trunc/n:.2f}  mean-toks {toks/n:.0f}")
    print(f"  saved -> {args.out}/{stem}.json")


if __name__ == "__main__":
    main()
