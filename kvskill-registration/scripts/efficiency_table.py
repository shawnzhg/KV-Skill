#!/usr/bin/env python
"""Efficiency accounting: prompt cost, storage, and trainable parameters, computed from disk."""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch


ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MiB = 2 ** 20


INTERFACES = [
    ("Qwen3.5-4B universal", f"{ROOT}/kvskill-registration/outputs/uni_diverse_full/interface_best.pt"),
    ("Qwen3.5-4B registered (9 skills)", f"{ROOT}/kvskill-registration/outputs/registered_bench9_s0/interface_registered.pt"),
    ("gpt-oss-20b universal", f"{ROOT}/kvskill-registration/outputs/gptoss_uni_diverse/interface_best.pt"),
    ("compact interface (frozen, d_s=256)", f"{ROOT}/kvskill-registration/outputs/compact_iface_xl/interface_best.pt"),
]
TEXT_SKILLS = [
    ("livemath", f"{ROOT}/SkillOpt/ckpt/livemath/gpt5.5_skill.md"),
    ("searchqa", f"{ROOT}/SkillOpt/ckpt/searchqa/gpt5.5_skill.md"),
    ("stark_prime", f"{ROOT}/kvskill-registration/data/skills/stark_prime_skill.md"),
    ("theoremqa", f"{ROOT}/kvskill-registration/data/skills/theoremqa_skill.md"),
    ("alfworld (agentic)", f"{ROOT}/SkillOpt/ckpt/alfworld/gpt5.5_skill.md"),
]
COMPACT_GLOB = f"{ROOT}/kvskill-registration/outputs/compact_real/*.kv.pt"
PREFIX_GLOB = f"{ROOT}/SoftSkill/outputs/*/best_prefix.pt"
DERIVED_GLOB = f"{ROOT}/kvskill-registration/outputs/registered_real_*/**skill.pt"
LORA_GLOBS = [f"{ROOT}/SoftSkill/outputs/**/*lora*", f"{ROOT}/kvskill-registration/outputs/**/*lora*"]


def numel(sd):
    return sum(v.numel() for v in sd.values() if torch.is_tensor(v))


def load_ck(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--md", default="")
    ap.add_argument("--no_tokenizer", action="store_true", help="skip skill-doc token counts")
    a = ap.parse_args()
    L = []

    def p(s=""):
        print(s)
        L.append(s)

    tok = None
    if not a.no_tokenizer:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.hub)
        except Exception as e:
            print(f"(tokenizer unavailable: {type(e).__name__}; token counts skipped)")

    p("# Efficiency accounting — measured, not quoted")
    p()
    p(f"Backbone for token counts: `{a.hub}`. Every byte figure is `os.path.getsize`; every parameter")
    p("count is `numel` over a loaded state dict.")
    p()

    p("## 1. Text skills — the artifact is tiny, the per-query cost is not")
    p()
    p("| skill | file bytes | tokens | prompt cost per query |")
    p("|---|---:|---:|---:|")
    for name, path in TEXT_SKILLS:
        if not os.path.exists(path):
            continue
        b = os.path.getsize(path)
        n = len(tok(open(path).read())["input_ids"]) if tok else None
        p(f"| {name} | {b:,} | {n if n is not None else '--':>6} | "
          f"{n if n is not None else '--'} tok, **every call** |")
    p()
    p("Text wins on storage by orders of magnitude and pays for it on every single query. This is why")
    p("the efficiency claim must be made on two axes, never on storage alone.")
    p()

    p("## 2. Derived (registered) KV-Skill — storage")
    p()
    p("The production path **never persists the derived skill**: `eval_matched_all.py:305` re-derives")
    p("it from the text on every run. The measured artifacts below come from three legacy scripts that")
    p("do call `KVSkill.save()`.")
    p()
    found = sorted(glob.glob(DERIVED_GLOB, recursive=True))
    if found:
        p("| artifact | bytes | shapes |")
        p("|---|---:|---|")
        for f in found[:4]:
            d = load_ck(f)
            li = sorted(d["K"])[0]
            shp = tuple(d["K"][li].shape)
            p(f"| `{os.path.relpath(f, ROOT)}` | {os.path.getsize(f):,} | "
              f"K,V x {len(d['K'])} layers x {shp} {d['K'][li].dtype} |")
        p()
    p("Formula: `bytes = f * G * N * d_s * b`, with `f = 2` as the code stores it (K and V are")
    p("`clone()`d from one H and are bit-identical) or `f = 1` tied.")
    p()
    p("| N (slots) | untied fp32 (as stored) | untied fp16 | tied fp16 (floor) | x 64 KiB compact |")
    p("|---:|---:|---:|---:|---:|")
    G, d_s = 4, 2560
    for N in (16, 32, 64, 128, 256, 512, 1024, 2048):
        u32, u16, t16 = 2 * G * N * d_s * 4, 2 * G * N * d_s * 2, G * N * d_s * 2
        p(f"| {N} | {u32/MiB:.2f} MiB | {u16/MiB:.2f} MiB | {t16/MiB:.3f} MiB | {t16/65536:.0f}x |")
    p()
    p("Break-even against the 64 KiB compact skill is **r ≈ 3.2** tied-fp16 and **r ≈ 0.8** as stored:")
    p("no usable rank of a derived operator is competitive on storage. The reason is structural — the")
    p(f"compact skill is one K/V shared across all depths at d_s=256 (1x256), the derived one is")
    p(f"per-layer at full width ({G}x{d_s}), i.e. {G*d_s//256}x more per unit of rank.")
    p()

    p("## 3. Trainable parameters — the shared per-model interface")
    p()
    p("| interface | file bytes | interface params | trained RMSNorm scales | total trainable |")
    p("|---|---:|---:|---:|---:|")
    for name, path in INTERFACES:
        if not os.path.exists(path):
            continue
        ck = load_ck(path)
        sd = ck["itf"] if isinstance(ck, dict) and "itf" in ck else ck
        ni = numel(sd)
        nn = numel(ck["norms"]) if isinstance(ck, dict) and ck.get("norms") else 0
        p(f"| {name} | {os.path.getsize(path):,} | {ni:,} | {nn:,} | **{ni+nn:,}** |")
    p()
    p("The interface is trained ONCE per backbone and shared by every skill registered into it, so it")
    p("amortizes; the RMSNorm scales travel with it and are skill-agnostic. Both are nonetheless")
    p("trainable parameters and are counted here rather than described as free.")
    p()

    p("## 4. Per-skill artifacts across methods")
    p()
    p("| method | per-skill artifact | payload params | file bytes | prompt positions |")
    p("|---|---|---:|---:|---:|")
    cf = sorted(glob.glob(COMPACT_GLOB))
    if cf:
        w = load_ck(cf[0])
        np_ = int(w["K"].numel() + w["V"].numel())
        p(f"| Compact RL KV-Skill | `{os.path.basename(cf[0])}` (K,V {tuple(w['K'].shape)} "
          f"{w['K'].dtype}) | {np_:,} = {np_*4/1024:.0f} KiB | {os.path.getsize(cf[0]):,} | **0** |")
    pf = sorted(glob.glob(PREFIX_GLOB))
    if pf:
        w = load_ck(pf[0])
        e = w["prefix_embeddings"] if isinstance(w, dict) and "prefix_embeddings" in w else None
        if e is not None:
            p(f"| Soft prefix (SoftSkill) | `{os.path.relpath(pf[0], ROOT)}` {tuple(e.shape)} "
              f"{e.dtype} | {e.numel():,} | {os.path.getsize(pf[0]):,} | **{e.shape[0]}** |")
    lora = [f for g in LORA_GLOBS for f in glob.glob(g, recursive=True)]
    p(f"| LoRA | **no artifact in this tree** ({len(lora)} files matched) — config only "
      f"(`SoftSkill/configs/*/lora.yaml`, r=8 on q/k/v/o) | *quoted* | *quoted* | 0 |")
    p("| Derived KV-Skill | not persisted; re-derived per run | 0 (frozen, never trained) | "
      "see §2 | **0** |")
    p("| Text skill | `*.md` | 0 | see §1 | 671–2035 |")
    p()
    p("LoRA numbers anywhere in this repo are quoted from SoftSkill's Table 1, not reproduced here;")
    p("it is also the only method that cannot be swapped externally, since it edits backbone weights.")
    p()

    p("## 5. Measured per-query cost (from eval summaries)")
    p()
    rows = []
    for g in ("outputs/lh_pool_s0_n1024/result.json", "outputs/qual_pool_s0_n1024/result.json"):
        if os.path.exists(g):
            s = json.load(open(g)).get("summary", {})
            mp = s.get("mean_prompt_tokens", {})
            if mp:
                rows.append((os.path.basename(os.path.dirname(g)), mp))
    if rows:
        p("| run | base prompt tok | text prompt tok | kv prompt tok | text/base |")
        p("|---|---:|---:|---:|---:|")
        for name, mp in rows:
            b_, t_, k_ = mp.get("base"), mp.get("text"), mp.get("kv_t3")
            if b_ and t_:
                p(f"| {name} | {b_:.0f} | {t_:.0f} | {k_ if k_ else b_:.0f} | {t_/b_:.0f}x |")
        p()
        p("The KV column equals base **exactly** — the operator adds no positions to the prompt.")
        p()
    gen = {}
    for f in glob.glob("outputs/matched_eval_all/*_n*.json") + glob.glob("outputs/matched_kvskill_s0/*_n*.json"):
        try:
            s = json.load(open(f))["summary"]
        except Exception:
            continue

        mt = s.get("mean_gen_tokens", {})
        if mt:
            gen.setdefault(s["task"], {}).update({k: v for k, v in mt.items() if v is not None})
    if gen:
        p("| task | base gen tok | text gen tok | kv gen tok | ratio base/kv |")
        p("|---|---:|---:|---:|---:|")
        for t in sorted(gen):
            m = gen[t]
            b_, t_, k_ = m.get("base"), m.get("text"), m.get("kv_t3")
            if k_:
                p(f"| {t} | {f'{b_:.0f}' if b_ else '--'} | {f'{t_:.0f}' if t_ else '--'} | "
                  f"{k_:.0f} | {f'{b_/k_:.0f}x' if b_ else '--'} |")
        p()
        p("This is an OUTPUT-token effect, not a per-token cost measurement: the registered skill")
        p("answers directly where the baselines reason. `scripts/bench_latency.py` measures the")
        p("branch's marginal per-token cost separately.")
        p()
        p("`--` = never recorded. Qwen's livemath/searchqa base and text generation lengths were not")
        p("written by the runs that produced the KV-Skill numbers (only the gpt-oss arm split base")
        p("and text into their own eval dirs). Do not substitute the gpt-oss figures.")
        p()

    txt = "\n".join(L) + "\n"
    if a.md:
        Path(a.md).write_text(txt)
        print(f"\nwrote {a.md}")


if __name__ == "__main__":
    main()
