"""Aggregates matched-protocol eval results into summary tables."""
import glob
import json
import os
import statistics as st
from collections import defaultdict

ORDER = ["searchqa", "livemath", "csqa", "openbookqa", "arc", "sciq", "qasc", "boolq", "gpqa",
         "aime", "jeebench", "theoremqa"]


def load_summaries(pattern):
    out = []
    for f in glob.glob(pattern):
        try:
            d = json.load(open(f))
            if isinstance(d, dict) and "summary" in d:
                out.append((f, d["summary"]))
        except Exception:
            pass
    return out


def fmt(vals):
    if not vals:
        return "     —"
    if len(vals) == 1:
        return f"{vals[0]:.3f}     "
    return f"{st.mean(vals):.3f}±{st.stdev(vals):.3f}"


def main():
    per = defaultdict(lambda: defaultdict(list))
    for pat in ["outputs/matched_kvskill_s*/*_n*.json", "outputs/matched_eval_all/*_n*.json",
                "outputs/matched_hard*/*_n*.json", "outputs/wrong_seeds_s*/*_n*.json"]:
        for _, s in load_summaries(pat):
            for c, v in s["scores"].items():
                per[s["task"]][c].append(v)
    for t in per:
        for c in ("base", "text"):
            if per[t][c]:
                per[t][c] = [round(per[t][c][0], 6)]

    print("=" * 78)
    print("TABLE 1 — KV-Skill kv_t3 (fixed derived skill + one shared adapter), matched budget")
    print("=" * 78)
    print(f"{'task':12s} {'base':>9s} {'text':>9s} {'kv_t3':>12s} {'wrong_t3':>12s}  {'KV-text':>8s}")
    for t in ORDER:
        if t not in per:
            continue
        r = per[t]
        gain = ""
        if r["kv_t3"] and r["text"]:
            gain = f"{st.mean(r['kv_t3']) - r['text'][0]:+.3f}"
        print(f"{t:12s} {fmt(r['base']):>9s} {fmt(r['text']):>9s} {fmt(r['kv_t3']):>12s} "
              f"{fmt(r['wrong_t3']):>12s}  {gain:>8s}")

    print()
    print("=" * 78)
    print("TABLE 2 — doc-grounded sets: one document = one skill (accuracy | mean prompt tokens)")
    print("=" * 78)
    docsets = defaultdict(lambda: defaultdict(list))
    doctok = defaultdict(dict)
    for ds, pats in [("longhealth", ["outputs/longhealth_kv/result.json",
                                     "outputs/longhealth_kv_s*/result.json"]),
                     ("quality", ["outputs/quality_kv_s*/result.json"])]:
        for pat in pats:
            for _, s in load_summaries(pat):
                for c, v in s["scores"].items():
                    docsets[ds][c].append(v)
                doctok[ds] = s.get("mean_prompt_tokens", {})
    if not docsets:
        print("  (no doc-grounded results yet)")
    for ds, r in docsets.items():
        print(f"\n{ds}:")
        print(f"  {'cond':10s} {'accuracy':>14s} {'mean prompt tok':>17s}")
        for c in ("base", "text", "kv_t3", "wrong_t3"):
            if r[c]:
                tk = doctok[ds].get(c)
                print(f"  {c:10s} {fmt(r[c]):>14s} {(f'{tk:,.0f}' if tk else '—'):>17s}")
        if r["kv_t3"] and r["text"]:
            print(f"  => KV - text = {st.mean(r['kv_t3']) - st.mean(r['text']):+.3f}"
                  f"  (n_seeds={len(r['kv_t3'])})")

    print()
    print("=" * 78)
    print("TABLE 3 — reference baselines")
    print("=" * 78)
    for f, s in load_summaries("outputs/matched_eval/*.json"):
        sc = s["scores"]
        print(f"  bespoke-adapter {s['task']:10s} " +
              " ".join(f"{c}={sc[c]:.3f}" for c in sc))
    pref = load_summaries("outputs/matched_eval_prefix/*.json")
    for f, s in pref:
        print(f"  SoftSkill-prefix {s['task']:10s} {s['metric']}={s['score']:.3f} (n={s['n']})")
    if not pref:
        print("  SoftSkill-prefix: not run yet")


if __name__ == "__main__":
    main()
