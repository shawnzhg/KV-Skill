#!/usr/bin/env python
"""Assembles the rank-ablation table from eval JSONs."""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvskill_registration.lowrank import storage_bytes

COND_RE = re.compile(r"^(kv_t3|wrong_t3)_(trunc|sham|energy|proj|slots|r)(\d+)$")


def parse_cond(c):
    m = COND_RE.match(c)
    if not m:
        return None
    who, mode, r = m.groups()
    return who, ("trunc" if mode == "r" else mode), int(r)


def seed_of(d):
    m = re.search(r"_s(\d+)(?:/|$)", d)
    return int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="outputs/rank_curve_*/*")
    ap.add_argument("--spectrum", default="outputs/rank_spectrum/spectrum.json")
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    spec = json.load(open(a.spectrum)) if os.path.exists(a.spectrum) else {}
    pts = defaultdict(list)
    diag, base = {}, defaultdict(dict)
    meta = {}
    for d in sorted(glob.glob(a.glob)):
        if not os.path.isdir(d):
            continue
        for f in glob.glob(f"{d}/*_n*.json"):
            try:
                s = json.load(open(f))["summary"]
            except Exception:
                continue
            t = s["task"]
            for c, v in s.get("scores", {}).items():
                p = parse_cond(c)
                if p:
                    who, mode, r = p

                    r = int(s.get("rank_meta", {}).get(c, {}).get("rank", r))
                    pts[(t, mode, r, who)].append(float(v))
                    diag[(t, mode, r, who)] = {
                        "tag": s.get("tag_rate", {}).get(c), "trunc": s.get("trunc_rate", {}).get(c),
                        "tok": s.get("mean_gen_tokens", {}).get(c),
                        "mag": s.get("mean_rel_delta", {}).get(c),
                        "ptok": s.get("mean_prompt_tokens", {}).get(c)}
                    if s.get("rank_meta", {}).get(c):
                        meta[(t, mode, r, who)] = s["rank_meta"][c]
                elif c in ("base", "text", "kv_t3", "wrong_t3"):
                    base[t][c] = float(v)
                    base[t][f"__ptok_{c}"] = s.get("mean_prompt_tokens", {}).get(c)
                    base[t][f"__tok_{c}"] = s.get("mean_gen_tokens", {}).get(c)
            base[t]["__budget"] = s.get("budget")
            base[t]["__n"] = s.get("n")
            base[t]["__metric"] = s.get("metric")

    if not pts:
        print(f"no rank conditions found under {a.glob}")
        return

    out = ["# Rank ablation — accuracy vs operator rank", ""]
    for t in sorted({k[0] for k in pts}):
        sp = spec.get(t, {})
        N = sp.get("N")
        out += [f"## {t}  (metric {base[t].get('__metric','?')}, n={base[t].get('__n','?')}, "
                f"budget {base[t].get('__budget','?')}"
                + (f", N={N} slots from a {sp['doc_tokens']}-token doc"
                   f" = {100*sp['kept_fraction_of_doc']:.0f}% of it)" if N else ")"), ""]
        b = base[t]
        if "base" in b or "text" in b:
            out += ["| reference | score | prompt tok | gen tok |", "|---|---:|---:|---:|"]
            for c in ("base", "text", "kv_t3", "wrong_t3"):
                if c in b:
                    out.append(f"| {c} | {100*b[c]:.1f} | {b.get(f'__ptok_{c}') or 0:.0f} | "
                               f"{b.get(f'__tok_{c}') or 0:.0f} |")
            out.append("")

        modes = sorted({k[1] for k in pts if k[0] == t})
        ranks = sorted({k[2] for k in pts if k[0] == t})
        head = ("| r | energy(M) | untied fp32 | tied fp16 | " + " | ".join(modes)
                + " | tag | trunc | gen tok | ‖Δh‖/‖h‖ |")
        out += [head, "|---" * (8 + len(modes)) + "|"]
        for r in ranks:
            m = meta.get((t, "trunc", r, "kv_t3"), {})
            cells = []
            for mo in modes:
                v = pts.get((t, mo, r, "kv_t3"), [])
                cells.append(f"{100*st.mean(v):.1f}" + (f" ± {100*st.stdev(v):.1f}" if len(v) > 1 else "")
                             if v else "--")
            dg = diag.get((t, "trunc", r, "kv_t3"), {})
            n_lay = len(sp.get("layers", [])) or 4
            d_s = sp.get("d_s", 2560)
            out.append(
                f"| {r} | {m.get('energy_M', float('nan')):.4f} | "
                f"{2*n_lay*r*d_s*4/2**20:.2f} MiB | {n_lay*r*d_s*2/2**20:.3f} MiB | "
                + " | ".join(cells)
                + f" | {dg.get('tag') or 0:.2f} | {dg.get('trunc') or 0:.2f} | "
                  f"{dg.get('tok') or 0:.0f} | {dg.get('mag') or float('nan'):.3f} |")
        out.append("")

        if "trunc" in modes and "sham" in modes:
            tr = [(r, st.mean(pts[(t, "trunc", r, "kv_t3")])) for r in ranks
                  if pts.get((t, "trunc", r, "kv_t3"))]
            sh = [(r, st.mean(pts[(t, "sham", r, "kv_t3")])) for r in ranks
                  if pts.get((t, "sham", r, "kv_t3"))]
            common = sorted(set(dict(tr)) & set(dict(sh)))
            if common:
                gap = st.mean([abs(dict(tr)[r] - dict(sh)[r]) for r in common])
                out += [f"**Gain control:** mean |trunc − sham| over r∈{common} = **{100*gap:.1f}** pts. "
                        + ("A small gap means the curve is driven by the GAIN change the uncorrected "
                           "truncation would have introduced, not by rank — the ablation would be void."
                           if gap < 0.03 else
                           "The two arms separate, so the curve reflects rank (lost operator content), "
                           "not the read-scale change."), ""]
        out += ["**Storage:** the compact RL skill is 16,384 params = 64 KiB. Break-even against the "
                "derived operator is r ≈ 3.2 (tied fp16) or r ≈ 0.8 as the code actually stores it "
                "(K and V are cloned, so both are serialized). No rank in this sweep is comparable: "
                "the compact skill lives at d_s=256 with ONE K/V shared across all four depths, "
                f"paying 1×256 where the derived operator pays {len(sp.get('layers', [])) or 4}×"
                f"{sp.get('d_s', 2560)} per unit of rank.", ""]

    txt = "\n".join(out) + "\n"
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
        print(f"wrote {a.md}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
