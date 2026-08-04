"""Base-model headroom probe for the hard math/reasoning datasets."""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria,
                          StoppingCriteriaList)

HUB = "Qwen/Qwen3.5-4B"
SYS = ("You are an expert problem solver.\n\n## Task Format\nYou will receive one problem.\n\n"
       "## Answer Format\nThink step by step, then give your final answer inside "
       "<answer>...</answer> tags. Inside the tags output ONLY the final value "
       "(a number, or a choice label such as A).\n\nExample:\n<answer>42</answer>")


class Stop(StoppingCriteria):
    def __init__(self, tok, plen):
        self.tok, self.plen = tok, plen

    def __call__(self, ids, scores, **kw):
        return "</answer>" in self.tok.decode(ids[0, self.plen:][-8:], skip_special_tokens=True)


def norm_num(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    m = re.findall(r"-?\d+\.?\d*", s)
    return m[-1] if m else s.strip().upper()


def correct(gen, golds):
    m = re.search(r"<answer>(.*?)</answer>", gen, re.S)
    pred = (m.group(1) if m else gen).strip()
    p = norm_num(pred)
    for g in golds:
        g2 = norm_num(str(g))
        if p == g2:
            return 1.0
        try:
            if abs(float(p) - float(g2)) <= 1e-2 * max(1.0, abs(float(g2))):
                return 1.0
        except Exception:
            pass
        if pred.strip().upper() == str(g).strip().upper():
            return 1.0
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="aime,jeebench,theoremqa")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--budget", type=int, default=3072)
    ap.add_argument("--out", default="outputs/headroom_hard.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(HUB)
    model = AutoModelForCausalLM.from_pretrained(HUB, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    res = {}
    for name in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        items = json.load(open(f"data/{name}_split/test/items.json"))[: args.n]
        tot = trunc = 0.0
        for it in items:
            msgs = [{"role": "system", "content": SYS},
                    {"role": "user", "content": it["question"]}]
            x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False, return_tensors="pt")
            p = (x if isinstance(x, torch.Tensor) else x["input_ids"])
            p = (p if p.dim() == 2 else p.unsqueeze(0)).to("cuda")
            with torch.no_grad():
                o = model.generate(input_ids=p, max_new_tokens=args.budget, do_sample=False,
                                   stopping_criteria=StoppingCriteriaList([Stop(tok, p.shape[1])]))
            g = tok.decode(o[0, p.shape[1]:], skip_special_tokens=True)
            tot += correct(g, it["answers"])
            trunc += int(o.shape[1] - p.shape[1] >= args.budget and "</answer>" not in g)
        n = len(items)
        res[name] = {"base_acc": tot / n, "trunc_rate": trunc / n, "n": n}
        print(f"{name:11s} base {tot/n:.3f}  (truncated {trunc/n:.2f}, n={n})", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"saved -> {args.out}")
    print("GOOD demonstrator if base is LOW (<~0.25) with low truncation.")


if __name__ == "__main__":
    main()
