"""Assembles the KV-Skill kv_t3 table across tasks and conditions."""
import argparse, glob, json, os, re, statistics as st
from collections import defaultdict

CONDS = ["base", "text", "kv_t3", "wrong_t3"]
ORDER = ["longhealth", "livemath", "searchqa", "aime", "jeebench", "theoremqa",
         "gpqa", "csqa", "openbookqa", "arc", "sciq", "qasc", "boolq", "officeqa",
         "stark_prime", "stark_prime_type", "stark_mag"]


def seed_of(path):
    m = re.search(r"_s(\d+)(?:/|$)", os.path.dirname(path) + "/")
    return int(m.group(1)) if m else 0


def collect(dirs, baseline_only=()):
    scores = defaultdict(lambda: defaultdict(dict))
    meta, diag = {}, defaultdict(lambda: defaultdict(dict))
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            if f.endswith(".ckpt.jsonl"):
                continue
            try:
                s = json.load(open(f)).get("summary", {})
            except Exception:
                continue
            task = s.get("task")
            if not task:
                continue
            sd = seed_of(f)
            meta.setdefault(task, {"n": s.get("n"), "metric": s.get("metric", "acc"),
                                   "budget": s.get("budget")})
            bl = any(os.path.abspath(d) == os.path.abspath(b) for b in baseline_only)
            for c, v in (s.get("scores") or {}).items():
                if bl and c not in ("base", "text"):
                    continue
                scores[task][c][sd] = v
            for c in (s.get("scores") or {}):
                for k in ("tag_rate", "trunc_rate", "mean_gen_tokens", "mean_prompt_tokens"):
                    if k in s and c in (s[k] or {}):
                        diag[task][c].setdefault(k, []).append(s[k][c])
    return scores, meta, diag


def fmt(vals):
    if not vals:
        return "—", None
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return f"{m:.3f}", m
    return f"{m:.3f} ± {st.stdev(vals):.3f}", m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="outputs/matched_kvskill_s0,outputs/matched_kvskill_s1,"
                                      "outputs/matched_kvskill_s2,outputs/matched_eval_all")
    ap.add_argument("--extra_glob",
                    default="outputs/longhealth_kv_s*,outputs/matched_hard_s*,outputs/matched_stark_s*")
    ap.add_argument("--baseline_dirs", default="outputs/matched_eval",
                    help="dirs from which ONLY base/text are taken")
    ap.add_argument("--md", default="")
    args = ap.parse_args()

    dirs = [d for d in args.dirs.split(",") if os.path.isdir(d)]
    for g in args.extra_glob.split(","):
        dirs += [d for d in glob.glob(g) if os.path.isdir(d)]
    bl = [d for d in args.baseline_dirs.split(",") if os.path.isdir(d)]
    dirs += [d for d in bl if d not in dirs]
    scores, meta, diag = collect(dirs, baseline_only=bl)
    if not scores:
        print("no summaries found in:", dirs); return

    rows, lines = [], []
    hdr = f"{'task':17s} {'n':>4s} {'base':>16s} {'text':>16s} {'kv_t3':>18s} {'wrong_t3':>16s} {'kv−text':>8s}"
    print(f"\nsources: {', '.join(dirs)}\n"); print(hdr); print("-" * len(hdr))
    tasks = [t for t in ORDER if t in scores] + [t for t in scores if t not in ORDER]
    for t in tasks:
        cell, mean = {}, {}
        for c in CONDS:
            per_seed = scores[t].get(c, {})
            cell[c], mean[c] = fmt([per_seed[k] for k in sorted(per_seed)])
        delta = (mean["kv_t3"] - mean["text"]) if (mean.get("kv_t3") is not None
                                                   and mean.get("text") is not None) else None
        dstr = f"{delta:+.3f}" if delta is not None else "—"
        n = meta[t].get("n") or "?"
        print(f"{t:17s} {str(n):>4s} {cell['base']:>16s} {cell['text']:>16s} "
              f"{cell['kv_t3']:>18s} {cell['wrong_t3']:>16s} {dstr:>8s}")
        rows.append((t, n, cell, delta, meta[t], {c: dict(diag[t][c]) for c in diag[t]}))

    wins = [r for r in rows if r[3] is not None and r[3] >= -0.005]
    print(f"\nkv_t3 >= text (within 0.005) on {len(wins)}/{sum(1 for r in rows if r[3] is not None)} tasks")
    seeds = sorted({s for t in scores for c in scores[t] for s in scores[t][c]})
    print(f"registration seeds present: {seeds}")

    if args.md:
        lines.append("| task | n | base | text | **kv_t3** | wrong_t3 | kv−text |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for t, n, cell, delta, mt, _ in rows:
            d = f"**{delta:+.3f}**" if (delta is not None and delta > 0) else (
                f"{delta:+.3f}" if delta is not None else "—")
            lines.append(f"| {t} ({mt.get('metric','acc')}) | {n} | {cell['base']} | {cell['text']} "
                         f"| **{cell['kv_t3']}** | {cell['wrong_t3']} | {d} |")
        open(args.md, "w").write("\n".join(lines) + "\n")
        print(f"\nwrote {args.md}")


if __name__ == "__main__":
    main()
