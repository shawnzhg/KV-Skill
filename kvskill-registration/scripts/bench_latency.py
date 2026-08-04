#!/usr/bin/env python
"""Measures the KV branch's marginal compute cost at fixed token counts."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvskill_registration.backbone_utils import chat_template_kwargs, load_backbone
from kvskill_registration.derive import derive_skill, injection_layers
from kvskill_registration.injector import ExternalSkillInjector
from kvskill_registration.interface import ModelInterface

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_matched_all import DEPTHS, TASKS, _tc


def timed(fn, warmup=2, iters=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--t3", default="outputs/registered_bench9_s0/interface_registered.pt")
    ap.add_argument("--task", default="livemath")
    ap.add_argument("--slots", type=int, default=512)
    ap.add_argument("--decode_tokens", type=int, default=64)
    ap.add_argument("--out", default="outputs/latency")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hub)
    model = load_backbone(a.hub)
    layers = injection_layers(model, DEPTHS)
    d_m = _tc(model).hidden_size

    ck = torch.load(a.t3, map_location="cpu")
    itf = ModelInterface(d_m, d_m, layers, gate_bias_init=-2.0, gain_init=0.0).to("cuda")
    itf.load_state_dict(ck["itf"] if "itf" in ck else ck)
    itf.eval().requires_grad_(False)
    inj = ExternalSkillInjector(model, itf, read_fp32=True)

    text = open(TASKS[a.task][1]).read()
    M = derive_skill(model, tok, text, layers, a.slots).to("cuda", torch.float32)
    N = M.rank
    print(f"backbone {a.hub} | layers {layers} | d_m {d_m} | skill N={N} d_s={M.d_s}\n", flush=True)

    res = {"hub": a.hub, "layers": layers, "d_m": d_m, "N": N, "task": a.task}

    print("A. PREFILL — identical token counts, injector off vs on")
    print(f"  {'T':>6} {'off (ms)':>10} {'on (ms)':>10} {'overhead':>10}")
    res["prefill"] = []
    for T in (128, 512, 2048):
        ids = torch.randint(1000, 5000, (1, T), device="cuda")

        def run():
            with torch.no_grad():
                model(input_ids=ids, use_cache=False)

        inj.skill = None
        off = timed(run)
        inj.skill = M
        on = timed(run)
        inj.mag_terms.clear()
        inj.skill = None
        print(f"  {T:>6} {1000*off:>10.2f} {1000*on:>10.2f} {100*(on-off)/off:>9.1f}%")
        res["prefill"].append({"T": T, "off_s": off, "on_s": on, "overhead_pct": 100 * (on - off) / off})

    print(f"\nB. DECODE — a fixed {a.decode_tokens} new tokens, injector off vs on")
    ids = torch.randint(1000, 5000, (1, 128), device="cuda")

    def gen():
        with torch.no_grad():
            model.generate(input_ids=ids, max_new_tokens=a.decode_tokens,
                           do_sample=False, min_new_tokens=a.decode_tokens)

    inj.skill = None
    off = timed(gen, warmup=1, iters=3)
    inj.skill = M
    on = timed(gen, warmup=1, iters=3)
    inj.mag_terms.clear()
    inj.skill = None
    print(f"  off {1000*off:.1f} ms ({a.decode_tokens/off:.1f} tok/s) | "
          f"on {1000*on:.1f} ms ({a.decode_tokens/on:.1f} tok/s) | "
          f"overhead {100*(on-off)/off:.1f}%")
    res["decode"] = {"new_tokens": a.decode_tokens, "off_s": off, "on_s": on,
                     "off_tok_s": a.decode_tokens / off, "on_tok_s": a.decode_tokens / on,
                     "overhead_pct": 100 * (on - off) / off}

    print("\nC. END-TO-END — real prompts, each condition generating what it actually generates")
    from kvskill_registration.tasks import DATASET_LOADERS
    items = DATASET_LOADERS[a.task](TASKS[a.task][0], "test")[:8]

    def ids_for(t, system=None):
        msgs = [{"role": "system", "content": system or t["system"]},
                {"role": "user", "content": t["prompt"]}]
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_tensors="pt", **chat_template_kwargs(a.hub))
        p = x if isinstance(x, torch.Tensor) else x["input_ids"]
        return (p if p.dim() == 2 else p.unsqueeze(0)).to("cuda")

    def hard(t):
        s = t["system"]
        sec = f"## Skill\n{text.strip()}\n\n"
        return s.replace("## Task Format", sec + "## Task Format", 1) if "## Task Format" in s else sec + s


    for _ in range(2):
        with torch.no_grad():
            model.generate(input_ids=ids_for(items[0]), max_new_tokens=16, do_sample=False)
    torch.cuda.synchronize()

    res["end_to_end"] = {}
    for cond in ("base", "text", "kv"):
        inj.skill = M if cond == "kv" else None
        tp = tg = wall = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for t in items:
            p = ids_for(t, system=hard(t) if cond == "text" else None)
            with torch.no_grad():
                o = model.generate(input_ids=p, max_new_tokens=512, do_sample=False)
            tp += p.shape[1]
            tg += o.shape[1] - p.shape[1]
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        inj.mag_terms.clear()
        inj.skill = None
        n = len(items)
        print(f"  {cond:5s} {wall/n:6.2f} s/query | prompt {tp/n:7.0f} tok | gen {tg/n:6.0f} tok")
        res["end_to_end"][cond] = {"s_per_query": wall / n, "prompt_tok": tp / n, "gen_tok": tg / n}

    e = res["end_to_end"]
    if e.get("base", {}).get("s_per_query") and e.get("kv", {}).get("s_per_query"):
        print(f"\n  end-to-end speedup kv vs base: {e['base']['s_per_query']/e['kv']['s_per_query']:.1f}x"
              f"  (gen tokens {e['base']['gen_tok']:.0f} -> {e['kv']['gen_tok']:.0f})")
        print(f"  per-token branch overhead (B): {res['decode']['overhead_pct']:.1f}%"
              f"  -- the speedup is a TOKEN-COUNT effect, not a cheaper forward")

    p = f"{a.out}/latency_{a.task}.json"
    json.dump(res, open(p, "w"), indent=1)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
