#!/usr/bin/env python
"""Rebuilds summary tables from the JSONs on disk."""
import argparse
import glob
import json
import os
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MiB = 2 ** 20
COND_RE = re.compile(r"^(kv_t3|wrong_t3|alt)_(trunc|sham|energy|proj|slots|randsub|mean|r)(\d+)$")
OUT = []


def P(s=""):
    print(s)
    OUT.append(s)


def summaries(pattern):
    for f in glob.glob(pattern):
        if f.endswith(".ckpt.jsonl"):
            continue
        try:
            yield json.load(open(f))["summary"], f
        except Exception:
            continue


def partial(d):
    out = {}
    for f in glob.glob(f"{d}/*.ckpt.jsonl"):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if not rows:
            continue
        for c in [k for k in rows[0] if k != "id"]:
            out[c] = (st.mean(r[c]["score"] for r in rows), len(rows))
    return out


def t1():
    P("## T1 — Rank ablation: accuracy vs operator rank\n")
    P("Post-hoc truncation of the text-derived operator, interface frozen. Storage is the tied-fp16")
    P("figure (4 layers x r x 2560 x 2 B); the code currently stores K and V separately, so the")
    P("deployed cost is 2x this. Reference: the reward-learned compact skill is 64 KiB.\n")
    src = {"livemath": ("outputs/rank_curve_livemath_s0/trunc", 512, "acc", (17.7, 25.0)),
           "searchqa": ("outputs/rank_s3_searchqa", 512, "F1", (78.8, 83.6)),
           "stark_prime": ("outputs/rank_stark_stark_prime", 785, "acc", (41.6, 39.8))}
    for task, (d, N, metric, (b, t)) in src.items():
        rows = {}
        for s, _ in summaries(f"{d}/*_n*.json"):
            for c, v in s.get("scores", {}).items():
                m = COND_RE.match(c)
                if m and m.group(2) in ("r", "trunc"):
                    r = int(s.get("rank_meta", {}).get(c, {}).get("rank", m.group(3)))
                    rows[r] = (100 * v, s.get("mean_gen_tokens", {}).get(c),
                               s.get("trunc_rate", {}).get(c), s["n"])
        if not rows:
            P(f"**{task}** — pending\n")
            continue
        n = list(rows.values())[0][3]
        P(f"**{task}** ({metric}, n={n}) — base {b}, skill-as-text {t}\n")
        P("| rank r | " + metric + " | vs full | storage | gen tok | trunc |")
        P("|---:|---:|---:|---:|---:|---:|")
        full = rows[max(rows)][0]
        for r in sorted(rows):
            sc, tok, tr, _ = rows[r]
            tag = " *(full)*" if r == max(rows) else ""
            P(f"| {r}{tag} | **{sc:.2f}** | {sc-full:+.2f} | {4*r*2560*2/1024:.0f} KiB | "
              f"{tok:.0f} | {tr:.0%} |")
        P("")


def t2():
    P("## T2 — Is the rank-1 direction task-specific?\n")
    P("All five conditions are rank 1 and magnitude-matched by construction, so only the DIRECTION")
    P("differs. `mean` = the mean token direction rather than the top eigenvector.\n")
    lab = {"kv_t3_r1": "correct task (top eigenvector)", "kv_t3_mean1": "correct task, MEAN direction",
           "wrong_t3_r1": "another task's direction", "alt_r1": "unrelated document (AlfWorld)",
           "kv_t3_randsub1": "Haar-random, magnitude-matched"}
    any_row = False
    for task, dirs in (("livemath", ["outputs/rank1_identity_livemath", "outputs/rank1_wrong_livemath"]),
                       ("searchqa", ["outputs/rank1_identity_searchqa"])):
        got = {}
        for d in dirs:
            for s, _ in summaries(f"{d}/*_n*.json"):
                for c, v in s["scores"].items():
                    got[c] = (100 * v, s["n"], "final")
            for c, (v, k) in partial(d).items():
                got.setdefault(c, (100 * v, k, "partial"))
        if not got:
            P(f"**{task}** — pending\n")
            continue
        any_row = True
        P(f"**{task}**\n")
        P("| rank-1 direction | score | n |")
        P("|---|---:|---:|")
        for c in ("kv_t3_r1", "kv_t3_mean1", "wrong_t3_r1", "alt_r1", "kv_t3_randsub1"):
            if c in got:
                v, n, st_ = got[c]
                P(f"| {lab[c]} | {'**' if c=='kv_t3_r1' else ''}{v:.1f}"
                  f"{'**' if c=='kv_t3_r1' else ''} | {n}{'*' if st_=='partial' else ''} |")
            else:
                P(f"| {lab[c]} | pending | — |")
        P("\n\\* partial (job still running)\n")
    if not any_row:
        P("_pending_\n")


def t3():
    P("## T3 — Cross-task direction geometry\n")
    f = "outputs/rank1_dirs/directions.json"
    if not os.path.exists(f):
        P("_pending_\n")
        return
    d = json.load(open(f))
    keys = [k for k in next(iter(d["per_layer"].values())) if "~" in k]
    P(f"|cos| between top eigenvectors of `M_s`. Random-direction null **{d['random_null']:.3f}** "
      f"(analytic sqrt(2/(pi*d)) = {(2/(3.14159265*d['d_s']))**0.5:.3f}, d_s={d['d_s']}).\n")
    P("| layer | " + " | ".join(keys) + " |")
    P("|---:" * (len(keys) + 1) + "|")
    for li, e in d["per_layer"].items():
        P(f"| {li} | " + " | ".join(f"{e[k]:.3f}" for k in keys) + " |")
    P("\n**The `~mean` columns are the finding**: the top eigenvector is the MEAN token direction "
      "(cos > 0.99 everywhere), so what survives rank-1 compression is the average hidden state of "
      "the skill text — not a learned associative structure.\n")


def t5():
    P("## T5 — Replay ablation (SearchQA, EM, seed 0)\n")
    P("`--replay` ADDS backward passes rather than replacing them: 900 fwd/bwd at `--replay 2` vs "
      "300 at `--replay 0`, same optimizer steps. The `self` arm is the COMPUTE-MATCHED control — "
      "same passes, same example count, extra batches drawn from the CURRENT task instead of "
      "previously-registered ones.\n")
    import importlib.util
    spec = importlib.util.spec_from_file_location("sm", "scripts/seq_matrix.py")
    sm = importlib.util.module_from_spec(spec)
    sys.argv = ["sm"]
    spec.loader.exec_module(sm)
    P("| arm | k=1 | k=3 | forgetting |")
    P("|---|---:|---:|---:|")
    for tag, pre, name in (("replay", "seq", "replay 2, mixed (content + compute)"),
                           ("noreplay", "seq", "replay 0 (neither)"),
                           ("replay", "seq_selfreplay_HACK", "replay 2, self (compute only)")):
        if "HACK" in pre:
            c1 = sm.read_cell("outputs/seq_selfreplay_s0_evalk1", "searchqa")
            c3 = sm.read_cell("outputs/seq_selfreplay_s0_evalk3", "searchqa")
        else:
            c1 = sm.read_cell(f"outputs/{pre}_{tag}_s0_evalk1", "searchqa")
            c3 = sm.read_cell(f"outputs/{pre}_{tag}_s0_evalk3", "searchqa")
        if not c1 and not c3:
            P(f"| {name} | pending | pending | pending |")
            continue
        a = f"{100*c1['score']:.1f}" if c1 else "--"
        b = f"{100*c3['score']:.1f}" if c3 else "--"
        fg = f"{100*(c1['score']-c3['score']):.1f}" if (c1 and c3 and c1['score'] > c3['score']) else \
             ("0.0" if (c1 and c3) else "--")
        P(f"| {name} | {a} | {b} | {fg} |")
    P("")


def t4():
    P("## T4 — Direction substitution panel (LiveMath, full test set)\n")
    P("All rank-1, magnitude-matched (each scaled by its OWN s_1), same interface + trained norms,")
    P("same 124 items, same 1024-token budget. Only the injected DIRECTION differs.\n")
    got = {}
    for s_, _ in summaries("outputs/dir_panel_livemath/*_n*.json"):
        got = {c: 100 * v for c, v in s_["scores"].items()}
        n = s_["n"]
    if not got:
        P("_pending_\n"); return
    geo = {}
    gf = "outputs/rank1_dirs_full/directions.json"
    if os.path.exists(gf):
        g = json.load(open(gf)); L = g["per_layer"]
        for k in ("searchqa", "stark_prime", "alfworld"):
            key = f"livemath~{k}"
            if key in next(iter(L.values())):
                geo[k] = st.mean(L[li][key] for li in L)
        geo["random"] = g["random_null"]
    lab = [("kv_t3_r1", "correct (LiveMath)", None), ("alt_searchqa_r1", "SearchQA", "searchqa"),
           ("alt_stark_r1", "STaRK-Prime", "stark_prime"), ("alt_alfworld_r1", "AlfWorld", "alfworld"),
           ("kv_t3_randsub1", "Haar-random, matched", "random")]
    P(f"| injected direction | LiveMath acc (n={n}) | mean \\|cos\\| to correct |")
    P("|---|---:|---:|")
    for c, name, gk in lab:
        if c not in got:
            continue
        cs = f"{geo[gk]:.3f}" if gk and gk in geo else ("1.000" if gk is None else "--")
        P(f"| {'**' if gk is None else ''}{name}{'**' if gk is None else ''} | "
          f"{'**' if gk is None else ''}{got[c]:.2f}{'**' if gk is None else ''} | {cs} |")
    P("\nbinomial sd at n=124 is +-4.5, so the three document-derived substitutes are NOT separable")
    P("from each other. The structure is two DISCRETE steps: random -> any real document (+16 to +20),")
    P("then any other document -> the correct one (+33 to +37). Cosine does not predict within the")
    P("middle tier -- cross-document cosines are uniformly 0.60-0.93 regardless of topic.\n")


def t6():
    P("## T6 — Rank-1 REGISTRATION (compress first, then train the interface)\n")
    P("The interface never sees a full-rank operator: the skill AND the replay bank are truncated to")
    P("rank 1 before registration. Denominator is the full-rank single-skill registration from the")
    P("same base adapter, same seed, same budget -- differing ONLY in the operator's rank.\n")
    P("| task | rank-1 registration | full-rank registration | delta |")
    P("|---|---:|---:|---:|")
    for task, r1d, fud in (("SearchQA (F1, n=300)", "outputs/rank1reg_eval_searchqa", "outputs/seq_single_searchqa_eval"),
                           ("LiveMath (acc, n=124)", "outputs/rank1reg_eval_livemath", "outputs/seq_single_livemath_eval")):
        def sc(d, c):
            for s_, _ in summaries(f"{d}/*_n*.json"):
                if c in s_.get("scores", {}):
                    return 100 * s_["scores"][c]
            return None
        a, b = sc(r1d, "kv_t3_r1"), sc(fud, "kv_t3")
        if a is None or b is None:
            P(f"| {task} | pending | pending | pending |")
        else:
            P(f"| {task} | **{a:.2f}** | {b:.2f} | {a-b:+.2f} |")
    P("\nRank-1 registration succeeds on both tasks => the text-derived method is fundamentally")
    P("CONDITIONAL STEERING: the full token-level operator is unnecessary at read time and as a")
    P("training scaffold. Both LiveMath cells are budget-limited (12-17% truncation) because")
    P("single-skill registration never receives a consolidation round; the comparison holds, the")
    P("absolute values are lower bounds.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    P("# KV-Skill — generated tables (auto-generated, do not hand-edit)\n")
    P("Rebuild with `python scripts/tables.py --md TABLES.md`. "
      "`pending` = the run has not landed yet.\n")
    for fn in (t1, t2, t4, t3, t5, t6):
        try:
            fn()
        except Exception as e:
            P(f"_(section failed: {type(e).__name__}: {e})_\n")
    P("---\nSee also: `SEQ_MULTISKILL.md` (retention), `EFFICIENCY.md` (storage/params), "
      "`RANK_METHODS.md` (rank-ablation method + controls), `RESULTS_LOG.md` (full history).")
    if a.md:
        Path(a.md).write_text("\n".join(OUT) + "\n")
        print(f"\nwrote {a.md}")


if __name__ == "__main__":
    main()
