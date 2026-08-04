#!/usr/bin/env python
"""Sequential multi-skill retention matrix: one interface, many skills."""
import argparse
import glob
import json
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvskill_registration.scorers import has_answer_tag, searchqa_metrics
from kvskill_registration.tasks import DATASET_LOADERS


ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
ORDER = ["searchqa", "livemath", "stark_prime"]
LABEL = {"searchqa": "SearchQA", "livemath": "LiveMath",
         "stark_prime": "STaRK-Prime", "stark_mag": "STaRK-MAG"}
PREFIX = "seq"
COND = "kv_t3"
TRUNC_INVALID = 0.05

EM_TASKS = {"searchqa"}
_GOLD: dict = {}


def gold_for(task):
    if task not in _GOLD:
        src = {"searchqa": (f"{ROOT}/KV_skill/data/searchqa_split", {"max_context_chars": 6000})}
        if task not in src:
            _GOLD[task] = None
        else:
            ddir, kw = src[task]
            _GOLD[task] = {t["id"]: t["answers"] for t in DATASET_LOADERS[task](ddir, "test", **kw)}
    return _GOLD[task]


def read_cell(d, task):
    for f in glob.glob(f"{d}/{task}_n*.json"):
        try:
            blob = json.load(open(f))
            s = blob["summary"]
        except Exception:
            continue
        if s.get("scores", {}).get(COND) is None:
            continue
        items = blob.get("items", [])
        c = {"score": float(s["scores"][COND]), "metric": s.get("metric", "?"),
             "n": int(s.get("n", 0)), "budget": int(s.get("budget", 0)),
             "trunc": s.get("trunc_rate", {}).get(COND) or 0.0,
             "tok": s.get("mean_gen_tokens", {}).get(COND) or 0.0, "corrected": None}
        ans = [i[COND] for i in items if has_answer_tag(i[COND]["gen"])]
        if task in EM_TASKS and items and gold_for(task):
            g = gold_for(task)
            c["score"] = st.mean(searchqa_metrics(i[COND]["gen"], g[i["id"]])["em"] for i in items)
            c["metric"] = "EM"
            if ans:
                c["corrected"] = st.mean(
                    searchqa_metrics(i[COND]["gen"], g[i["id"]])["em"]
                    for i in items if has_answer_tag(i[COND]["gen"]))
        elif ans:
            c["corrected"] = st.mean(x["score"] for x in ans)
        c["valid"] = c["trunc"] < TRUNC_INVALID
        return c
    return None


def agg(cs, key="score"):
    v = [c[key] for c in cs if c.get(key) is not None]
    if not v:
        return "--"
    return f"{100*st.mean(v):.1f}" + (f" ± {100*st.stdev(v):.1f}" if len(v) > 1 else "")


def collect(tag, seeds):
    m = {k: {t: [] for t in ORDER} for k in (1, 2, 3)}
    meta, pool = {}, {}
    for s in seeds:
        for k in (1, 2, 3):
            base = f"outputs/{PREFIX}_{tag}_s{s}_evalk{k}"
            cands = [base] + sorted(glob.glob(f"{base}_b*"))
            for t in ORDER[:k]:
                for d in cands:
                    if os.path.isdir(d) and (c := read_cell(d, t)):
                        pool.setdefault((k, t), []).append((s, c))
                        meta[t] = (c["metric"], c["n"])


    for (k, t), entries in pool.items():
        by_budget: dict = {}
        for seed, c in entries:
            by_budget.setdefault(c["budget"], {})[seed] = c
        best = max(by_budget, key=lambda b: (len(by_budget[b]),
                                             -st.mean(x["trunc"] for x in by_budget[b].values())))
        m[k][t] = [by_budget[best][sd] for sd in sorted(by_budget[best])]
    return m, meta


SINGLE_OLD: dict = {}


def render(tag, m, meta, single):
    R = [f"\n### Order: {' → '.join(LABEL.get(t, t) for t in ORDER)}   (`{tag}`)\n",
         "| stage | " + " | ".join(LABEL.get(t, t) for t in ORDER) + " |",
         "|---" * (len(ORDER) + 1) + "|"]
    for k in (1, 2, 3):
        row = []
        for i, t in enumerate(ORDER):
            if i >= k:
                row.append("–")
                continue
            cs = m[k][t]
            if not cs:
                row.append("--")
                continue
            bad = [c for c in cs if not c["valid"]]
            cell = agg(cs)
            if bad:
                lo = 100 * st.mean(c["score"] for c in cs)
                hi_v = [c["corrected"] for c in cs if c["corrected"] is not None]
                hi = 100 * st.mean(hi_v) if hi_v else lo
                cell = (f"**{lo:.1f}–{hi:.1f}** <sub>interval, "
                        f"{100*st.mean(c['trunc'] for c in cs):.0f}% cut at "
                        f"{max(c.get('budget', 0) for c in cs) or '?'} tok</sub>")
            else:
                cell += f" <sub>{st.mean(c['tok'] for c in cs):.0f} tok</sub>"
            row.append(cell)
        R.append(f"| after {LABEL.get(ORDER[k-1], ORDER[k-1])} | " + " | ".join(row) + " |")

    forg, note_na, note_pend, note_bound = [], False, False, False
    for i, t in enumerate(ORDER):
        stages = [(k, m[k][t]) for k in range(i + 1, 4) if m[k][t]]
        if not stages:
            forg.append("--")
        elif len(stages) == 1:
            forg.append("n/a¹"); note_na = True
        elif any(not c["valid"] for _, cs in stages for c in cs):
            fin = st.mean([c["score"] for c in stages[-1][1]])
            ub = max((st.mean([c["corrected"] for c in cs if c["corrected"] is not None])
                      for _, cs in stages if any(c["corrected"] is not None for c in cs)),
                     default=None)
            v = [st.mean([c["score"] for c in cs]) for _, cs in stages]
            if ub is not None and ub <= fin and max(v) <= fin:
                forg.append("0.0³"); note_bound = True
            else:
                forg.append("pending²"); note_pend = True
        else:
            v = [st.mean([c["score"] for c in cs]) for _, cs in stages]
            forg.append(f"{100*(max(v) - v[-1]):.1f}")
    R.append("| forgetting (max − final) | " + " | ".join(forg) + " |")

    R.append("| single-skill, OLD recipe (synthetic replay) | " + " | ".join(
        agg([SINGLE_OLD[t]]) if SINGLE_OLD.get(t) else "--" for t in ORDER) + " |")
    R.append("| **single-skill, self-replay recipe** | " + " | ".join(
        (agg([single[t]]) + ("" if t in ("livemath",) else " ᵃ")) if single.get(t) else "--"
        for t in ORDER) + " |")
    eff = []
    for t in ORDER:
        a, b = single.get(t), m[3][t]
        eff.append(f"{100*(st.mean([c['score'] for c in b]) - a['score']):+.1f}"
                   if a and b and all(c["valid"] for c in b) else "--")

    R.append("| **effect of sharing (shared − alone, correct recipe)** | " + " | ".join(eff) + " |")
    R.append("\nᵃ no self-replay run exists for this task yet, so the old-recipe denominator is "
             "reused and its 'effect of sharing' is an UPPER bound on the true benefit.")

    mt = ", ".join(f"{LABEL.get(t, t)}: {meta[t][0]} on n={meta[t][1]}" for t in ORDER if t in meta)
    if mt:
        R.append(f"\nMetrics — {mt}. SearchQA is reported as **EM**, recomputed from the stored "
                 "generations, to match Table 1 (which reports EM, not F1).")
    if note_na:
        R.append("\n¹ **n/a** — the last-registered skill has no subsequent registration, so "
                 "forgetting is structurally undefined: the lower-triangular design forces 0.0 there "
                 "regardless of behaviour. It is not evidence of retention.")
    if note_bound:
        R.append("\n³ **0.0 (bounded)** — a stage in this column is budget-limited and therefore a "
                 "LOWER bound, but even its most generous estimate (the mean over items that did "
                 "answer) lies below the final value, so no decrease can be concealed. The verdict "
                 "does not depend on where in the interval the true value falls.")
    if note_pend:
        R.append(f"\n² **pending** — a stage in this column lost more than {100*TRUNC_INVALID:.0f}% "
                 "of its generations to the budget cap, so it is a lower bound on ability and cannot "
                 "anchor a retention delta. Needs a rerun at a larger budget.")
    return "\n".join(R)


def main():
    global ORDER, PREFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--order", default="")
    ap.add_argument("--prefix", default="seq")
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    if a.order:
        ORDER = [t.strip() for t in a.order.split(",") if t.strip()]
    PREFIX = a.prefix
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]

    single, single_old = {}, {}
    SELF_DEN = {"livemath": "outputs/consol_eval_self_r2"}
    for t in ORDER:
        if c := read_cell(f"outputs/seq_single_{t}_eval", t):
            single_old[t] = c
        if t in SELF_DEN and (c2 := read_cell(SELF_DEN[t], t)):
            single[t] = c2
        elif t in single_old:
            single[t] = single_old[t]

    out = ["# Sequential multi-skill registration — one interface, many KV-Skills", "",
           "**Read the trajectory, not the forgetting line.** `max_t − final` only detects decreases; "
           "on a non-monotone column it reports 0.0 while the column moves tens of points.", "",
           "**Cells are marked `invalid` when they are budget-limited** (>5% of generations never "
           "emit `</answer>` and score 0 by timeout). Such a cell is a lower bound on ability, so any "
           "delta measured against it is `pending`, not zero.", "",
           "**Registration history is a variable.** A skill keeps being trained by the replay channel "
           "of LATER registrations, so a column depends on how many skills were registered after it. "
           "The last-registered skill receives none.", "",
           "Slots: registration and evaluation both at `--slots 512`, which truncates every doc here "
           "(searchqa keeps 512/2035 = 25%, stark_prime 512/785 = 65%, livemath 512/671 = 76%). "
           "STaRK numbers elsewhere in the project used 1024/2048 and are **not** comparable.", ""]
    for tag, name in (("replay", "WITH replay (`--replay 2`)"),
                      ("noreplay", "WITHOUT replay (`--replay 0`) — also 3× less compute; see the "
                                   "compute-matched arm `--replay_source self`")):
        m, meta = collect(tag, seeds)
        if not any(m[k][t] for k in m for t in m[k]):
            out.append(f"\n## {name}\n\n_no results on disk yet_")
            continue
        out.append(f"\n## {name}")
        globals()["SINGLE_OLD"] = single_old
        out.append(render(tag, m, meta, single))
    txt = "\n".join(out) + "\n"
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
        print(f"wrote {a.md}")


if __name__ == "__main__":
    main()
