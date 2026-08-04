"""Collects results for the three MCQ (multiple-choice QA) benchmarks, checks."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from pathlib import Path


ROOT = Path(os.environ.get(
    "KVSKILL_ROOT", str(Path(__file__).resolve().parent.parent)))

KS = ["35b", "4b", "glm", "gptoss"]
TASKS = ["csqa", "openbookqa", "arc"]
K_LABEL = {"35b": "Qwen3.6-35B-A3B", "4b": "Qwen3.5-4B", "glm": "GLM-4.7-Flash",
"gptoss": "gpt-oss-20b"}

K_ARCH = {"35b": "MoE + hybrid", "4b": "dense", "glm": "MLA dense",
"gptoss": "GQA + sliding window + sink (harmony)"}
TASK_LABEL = {"csqa": "CommonsenseQA", "openbookqa": "OpenBookQA",
              "arc": "ARC-Challenge"}
TEST_N = {"csqa": 1221, "openbookqa": 500, "arc": 1172}

TRUNC_LIMIT = 0.02
TRUNC_SPREAD_LIMIT = 0.01
THETA0_TOL = 1.0


def _read_em(path: Path) -> float | None:
    try:
        return float(json.loads(path.read_text())["em"]) * 100
    except Exception:
        return None


def _per_item(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _budget_health(path: Path, max_new: int) -> dict:
    rows = _per_item(path)
    if not rows:
        return {}
    n = len(rows)
    trunc = sum(1 for r in rows if r.get("resp_len", 0) >= max_new)
    empty = sum(1 for r in rows if not (r.get("resp") or "").strip())
    return {"n": n, "trunc": trunc / n, "empty": empty / n}


def _parity(k: str, task: str) -> dict:
    p = ROOT / "runs" / "KV-Skill" / "gates" / f"{k}-{task}-r32-parity.json"
    if not p.exists():
        return {}
    try:
        d = json.loads(p.read_text())
    except Exception:
        return {}
    em = d.get("em", {})
    return {"passed_by": d.get("passed_by"), "passed": d.get("passed"),
            "em_agree": (abs(em.get("hf_on", 0) - em.get("vllm_on", 1)) < 1e-9
                         if em else None)}


def _val_curve(run_dir: Path) -> list[tuple[int, float]]:
    m = run_dir / "metrics.jsonl"
    if not m.exists():
        return []
    out = []
    for line in m.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "val_em" in r:
            out.append((r.get("step", -1), r["val_em"]))
    return out


def _diagnostics(run_dir: Path) -> dict:
    m = run_dir / "metrics.jsonl"
    if not m.exists():
        return {}
    kept, vnorm = [], []
    for line in m.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "groups_kept" in r:
            kept.append(r["groups_kept"])
        if "Vnorm" in r:
            vnorm.append(r["Vnorm"])
    d = {}
    if kept:
        d["groups_kept_mean"] = sum(kept) / len(kept)
        d["groups_kept_zero_frac"] = sum(1 for x in kept if x == 0) / len(kept)
    if vnorm:
        d["V_first"], d["V_last"] = vnorm[0], vnorm[-1]
    return d


def _arms(k: str, task: str) -> list[Path]:
    pat = str(ROOT / "runs" / "rl" / f"kvskill-{k}-{task}-r32-s42-nodist*")
    return sorted(Path(p) for p in glob.glob(pat) if Path(p).is_dir())


def _verdict_on_clean_subset(k, task, base, max_new):
    arms = _arms(k, task)
    if not arms:
        return None
    paths = {"ns": base / "noskill" / "per_item_test.jsonl",
             "ts": base / "textskill" / "per_item_test.jsonl",
             "rl": arms[0] / "testeval-best" / "per_item_test.jsonl"}
    rows = {}
    for tag, p in paths.items():
        r = _per_item(p)
        if not r:
            return None
        rows[tag] = {x["id"]: x for x in r}
    ids = set.intersection(*(set(v) for v in rows.values()))
    if not ids:
        return None
    clean = [i for i in ids
             if all(rows[t][i].get("resp_len", 0) < max_new for t in rows)]
    if not clean:
        return None

    def em(tag, sub):
        return 100 * sum(rows[tag][i]["em"] for i in sub) / len(sub)

    full_ns, full_ts = em("rl", ids) - em("ns", ids), em("rl", ids) - em("ts", ids)
    cl_ns, cl_ts = em("rl", clean) - em("ns", clean), em("rl", clean) - em("ts", clean)
    flips = ((full_ns > 0 and full_ts > 0) != (cl_ns > 0 and cl_ts > 0))
    return {"full_ns": full_ns, "full_ts": full_ts, "clean_ns": cl_ns,
            "clean_ts": cl_ts, "dropped": len(ids) - len(clean), "flips": flips}


def cell(k: str, task: str, max_new: int) -> dict:
    base = ROOT / "runs" / "mcq_baselines" / f"{k}-{task}"
    r: dict = {"k": k, "task": task, "gates": [], "warns": [], "arms": []}
    r["noskill"] = _read_em(base / "noskill" / "eval_test.json")
    r["textskill"] = _read_em(base / "textskill" / "eval_test.json")
    health = {}
    for cond, p in (("noskill", base / "noskill" / "per_item_test.jsonl"),
                    ("textskill", base / "textskill" / "per_item_test.jsonl")):
        h = _budget_health(p, max_new)
        if h:
            health[cond] = h
        r[f"{cond}_health"] = h
    for arm_dir in _arms(k, task):
        for tag in ("theta0", "best"):
            h = _budget_health(arm_dir / f"testeval-{tag}" / "per_item_test.jsonl",
                               max_new)
            if h:
                health[f"{arm_dir.name}:{tag}"] = h
    if health:
        empt = {c: h["empty"] for c, h in health.items() if h["empty"] > TRUNC_LIMIT}
        if empt:
            r["gates"].append(
                "STOP G-b empty extraction " + ", ".join(f"{c} {v*100:.1f}%" for c, v in empt.items())
                + " (>2% => generation budget eaten by the analysis channel, raise TEN+MLEN and rerun)")
        trs = {c: h["trunc"] for c, h in health.items()}
        hi, lo = max(trs.values()), min(trs.values())
        r["trunc_by_cond"] = trs
        if hi > TRUNC_LIMIT:
            spread = hi - lo
            if len(trs) > 1 and spread > TRUNC_SPREAD_LIMIT:
                v = _verdict_on_clean_subset(k, task, base, max_new)
                if v is None:
                    r["warns"].append(
                        f"WARNING G-b truncation rate diverges {hi*100:.2f}% vs {lo*100:.2f}%, "
                        "but per-item files are missing, cannot verify whether it affects the verdict -- check by hand before reporting")
                elif v["flips"]:
                    r["gates"].append(
                        f"STOP G-b truncation rate diverges {hi*100:.2f}% vs {lo*100:.2f}% and **changes the verdict**: "
                        f"full-set RL-no-skill {v['full_ns']:+.2f} / RL-text {v['full_ts']:+.2f}, "
                        f"after dropping truncated items {v['clean_ns']:+.2f} / {v['clean_ts']:+.2f} => this cell is void, raise TEN+MLEN and rerun")
                else:
                    r["warns"].append(
                        f"WARNING G-b truncation rate diverges {hi*100:.2f}% vs {lo*100:.2f}%, but **does not change the verdict**: "
                        f"full-set RL-no-skill {v['full_ns']:+.2f} / RL-text {v['full_ts']:+.2f}, "
                        f"after dropping {v['dropped']} truncated items {v['clean_ns']:+.2f} / {v['clean_ts']:+.2f} "
                        "=> the within-cell comparison holds, but the truncation rate must be noted when reporting")
            else:
                r["warns"].append(
                    f"WARNING G-b truncation rate {hi*100:.2f}% exceeds 2%, but is consistent across conditions"
                    f"(spread {spread*100:.2f} pp) => it affects all columns evenly, the within-cell comparison holds; "
                    "the absolute value is depressed, **the truncation rate must be noted when reporting**")

    best_em, best_dir = None, None
    for d in _arms(k, task):
        arm = re.sub(rf"^kvskill-{k}-{task}-r32-s42-nodist-?", "", d.name) or "default"
        em_best = _read_em(d / "testeval-best" / "eval_test.json")
        em_t0 = _read_em(d / "testeval-theta0" / "eval_test.json")
        curve = _val_curve(d)
        val_peak = max((v for _, v in curve), default=None)
        r["arms"].append({"arm": arm, "dir": d.name, "test_best": em_best,
                          "theta0": em_t0, "val_peak": val_peak,
                          "val_points": len(curve), "diag": _diagnostics(d)})

        if val_peak is not None and em_best is not None:
            if best_em is None or val_peak > best_em[0]:
                best_em, best_dir = (val_peak, em_best), d
    if best_em:
        r["rl_best"] = best_em[1]
        r["rl_best_arm"] = next(a["arm"] for a in r["arms"] if Path(a["dir"]).name == best_dir.name)
        r["theta0"] = next(a["theta0"] for a in r["arms"] if Path(a["dir"]).name == best_dir.name)


    if r.get("theta0") is not None and r.get("noskill") is not None:
        gap = abs(r["theta0"] - r["noskill"])
        if gap > THETA0_TOL:
            r["gates"].append(
                f"STOP G-a theta0 {r['theta0']:.2f} vs no-skill {r['noskill']:.2f} "
                f"diff {gap:.2f} pp (>{THETA0_TOL}) => V=0 should be a bitwise identity, engine or artifact has an issue")

    par = _parity(k, task)
    if par:
        if par.get("passed_by") == "absolute" and par.get("em_agree") is False:
            r["gates"].append("STOP G-c parity gate passed on absolute tolerance but the two engines disagree on the task metric")
        r["parity"] = par

    r["blocked"] = any(g.startswith("STOP") for g in r["gates"])
    if r.get("rl_best") is not None and r.get("noskill") is not None \
            and r.get("textskill") is not None:
        r["beats"] = (r["rl_best"] > r["noskill"] and r["rl_best"] > r["textskill"])
        r["pass"] = bool(r["beats"] and not r["blocked"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--ks", default=",".join(KS))

    ap.add_argument("--max_new", type=int, default=2048, help="face C's eval budget")
    ap.add_argument("--md", action="store_true", help="print only the markdown table")
    a = ap.parse_args()
    tasks = [t for t in a.tasks.split(",") if t]
    ks = [k for k in a.ks.split(",") if k]

    cells = {(k, t): cell(k, t, a.max_new) for t in tasks for k in ks}

    for t in tasks:
        n = TEST_N.get(t, 0)
        print(f"\n#### {TASK_LABEL.get(t, t)} (test-{n})\n")
        print("| Backbone | Architecture | no-skill | text skill (human-written) | KV-Skill theta0 | "
              "**KV-Skill RL-best** |")
        print("|---|---|---|---|---|---|")
        for k in ks:
            c = cells[(k, t)]
            def f(v, bold=False):
                if v is None:
                    return "not run"
                s = f"{v:.2f}"
                return f"**{s}**" if bold else s
            mark = " STOP" if c.get("blocked") else ""
            print(f"| **{K_LABEL.get(k, k)}** | {K_ARCH.get(k, '?')} | "
                  f"{f(c.get('noskill'))} | "
                  f"{f(c.get('textskill'))} | {f(c.get('theta0'))} | "
                  f"{f(c.get('rl_best'), True)}{mark} |")

    if a.md:
        return

    print("\n\n=== per-cell detail ===")
    done = passed = running = blocked = 0
    for t in tasks:
        for k in ks:
            c = cells[(k, t)]
            have = [c.get(x) is not None for x in ("noskill", "textskill", "rl_best")]
            if all(have):
                done += 1
                passed += bool(c.get("pass"))
                blocked += bool(c.get("blocked"))
            elif any(have):
                running += 1
            if not any(have):
                continue
            if c.get("pass"):
                v = "PASS (reportable)"
            elif c.get("blocked"):
                v = ("STOP gate failed, not reportable" +
                     (" (numerically beats the baselines, but the gate failed => this cell's readout does not itself hold up)"
                      if c.get("beats") else ""))
            elif c.get("beats") is False:
                v = "FAIL did not meet the bar"
            else:
                v = "... data incomplete"
            print(f"\n--- {k}/{t}  {v}")
            print(f"    no-skill {c.get('noskill')}  text {c.get('textskill')}  "
                  f"theta0 {c.get('theta0')}  RL-best {c.get('rl_best')} "
                  f"(arm {c.get('rl_best_arm')})")
            for g in c["gates"] + c.get("warns", []):
                print("    " + g)
            if c.get("parity"):
                print(f"    parity: {c['parity']}")
            for arm in c["arms"]:
                print(f"    arm {arm['arm']:<22} val_peak {arm['val_peak']} "
                      f"({arm['val_points']} points)  test {arm['test_best']}  "
                      f"diag {arm['diag']}")
            if c.get("blocked"):
                print("    => next step: fix the gate first, **do not** add another recipe arm -- G-a means fix "
                      "the engine/artifact, G-b means raise TEN+MLEN and rerun, G-c means check the parity gate. "
                      "Until the gate is fixed this cell has no reportable number.")
            elif c.get("beats") is False:
                print("    => next step: submit the next arm up the recipe ladder ("
                      "arm2 BKL=0.03 -> arm3 BKL=0.03, LR=0.001 -> arm4 add TMN); "
                      "check the diag above first to rule out \"didn't train\" and \"capped by budget\"")
    total = len(tasks) * len(ks)
    print(f"\n=== summary: {total} cells | data complete {done} | **reportable and passing {passed}** | "
          f"gate failed {blocked} | partially available {running} | not started {total - done - running} ===")
    print("Only cells marked \"PASS (reportable)\" may have their numbers reported. A "
          "STOP-flagged cell is not reportable even if its numbers beat the baselines: "
          "a failed gate means this cell's readout does not itself hold up.")


if __name__ == "__main__":
    main()
