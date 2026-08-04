"""Collects KV-Skill run directories into a summary table."""

from __future__ import annotations

import argparse
import glob
import json
import os


V1 = {
    ("35b", "searchqa"): (73.64, 75.71, 81.36),
    ("glm", "searchqa"): (66.50, 66.43, 83.00),
    ("gptoss", "searchqa"): (64.93, 63.93, 65.64),
    ("35b", "livemath"): (36.29, 31.45, 73.39),
    ("glm", "livemath"): (15.32, 15.32, 73.39),
    ("gptoss", "livemath"): (23.39, 16.13, None),
}
BAR = {("35b", "searchqa"): ("SoftSkill", 82.3), ("35b", "livemath"): ("SoftSkill", 50.0)}


def _load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/rl")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.root, "kvskill-*"))):
        name = os.path.basename(d)
        if name.endswith("-smoke"):
            continue
        parts = name.split("-")
        if len(parts) < 5:
            continue
        k, task, r, seed = parts[1], parts[2], parts[3], parts[4]
        m = os.path.join(d, "metrics.jsonl")
        val = []
        steps = []
        if os.path.exists(m):
            for line in open(m):
                rec = json.loads(line)
                if "val_em" in rec:
                    val.append((rec["step"], rec["val_em"]))
                elif "reward_mean" in rec:
                    steps.append(rec)
        t0 = _load(os.path.join(d, "testeval-theta0", "eval_test.json"))
        bs = _load(os.path.join(d, "testeval-best", "eval_test.json"))
        v1 = V1.get((k, task))
        rows.append(dict(
            run=name, model=k, task=task, r=r, seed=seed,
            n_steps=len(steps),
            step_s=round(sum(s.get("t_rollout", 0) + s.get("t_learn", 0)
                             for s in steps) / max(1, len(steps)), 1),
            val_first=val[0][1] if val else None,
            val_best=max((v for _, v in val), default=None),
            test_theta0=round(100 * t0["em"], 2) if t0 else None,
            test_best=round(100 * bs["em"], 2) if bs else None,
            v1_noskill=v1[0] if v1 else None, v1_theta0=v1[1] if v1 else None,
            v1_best=v1[2] if v1 else None,
            bar=BAR.get((k, task)),
            inj_last=next((s["inj"] for s in reversed(steps) if "inj" in s), None),
        ))
    hdr = (f"{'run':38s} {'no-skill(v1)':>12s} {'θ⁰':>7s} {'best':>7s} "
           f"{'v1 best':>8s} {'Δ':>7s} {'step s':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        d = (None if r["test_best"] is None or r["v1_best"] is None
             else round(r["test_best"] - r["v1_best"], 2))
        f = lambda x: "-" if x is None else f"{x:.2f}"
        print(f"{r['run']:38s} {f(r['v1_noskill']):>12s} {f(r['test_theta0']):>7s} "
              f"{f(r['test_best']):>7s} {f(r['v1_best']):>8s} {f(d):>7s} "
              f"{r['step_s']:>7.1f}")
    if a.json:
        open(a.json, "w").write(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
