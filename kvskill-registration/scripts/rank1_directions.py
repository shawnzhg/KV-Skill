#!/usr/bin/env python
"""Reports per-task, per-layer rank-1 direction alignment across tasks."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvskill_registration.backbone_utils import load_backbone
from kvskill_registration.derive import derive_skill, injection_layers
from kvskill_registration.lowrank import SkillSVD

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_matched_all import DEPTHS, TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tasks", default="livemath,searchqa,stark_prime")
    ap.add_argument("--docs", default="", help="extra `label:path` documents to include in the "
                                               "geometry (e.g. an unrelated doc used as a "
                                               "substituted direction in the panel)")
    ap.add_argument("--slots", type=int, default=512)
    ap.add_argument("--out", default="outputs/rank1_dirs")
    a = ap.parse_args()
    names = [t.strip() for t in a.tasks.split(",") if t.strip()]
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hub)
    model = load_backbone(a.hub)
    layers = injection_layers(model, DEPTHS)

    srcs = [(n, TASKS[n][1]) for n in names]
    for spec in [x for x in a.docs.split(",") if x.strip()]:
        lbl, _, pth = spec.partition(":")
        srcs.append((lbl, pth))
    names = [n for n, _ in srcs]

    top, mean_dir, gap = {}, {}, {}
    for n, path in srcs:
        sk = derive_skill(model, tok, open(path).read(), layers, a.slots).to("cuda", torch.float32)
        svd = SkillSVD(sk)
        top[n], mean_dir[n], gap[n] = {}, {}, {}
        for li in layers:
            v = svd.Vh[li][0]
            top[n][li] = v / v.norm()
            m = svd.H[li].mean(0)
            mean_dir[n][li] = m / m.norm()
            s2 = svd.S[li] ** 2
            gap[n][li] = float(s2[0] / s2[1])
        print(f"derived {n}: N={svd.N}, layers={layers}", flush=True)
        del sk, svd
        torch.cuda.empty_cache()

    d_s = top[names[0]][layers[0]].numel()
    g = torch.Generator().manual_seed(0)
    rnd = {li: torch.nn.functional.normalize(
        torch.randn(d_s, generator=g, dtype=torch.float64), dim=0) for li in layers}
    null = sum(float(abs(rnd[li] @ top[names[0]][li])) for li in layers) / len(layers)

    rep = {"hub": a.hub, "layers": layers, "d_s": d_s, "random_null": null, "per_layer": {}}
    print(f"\nrandom-direction null |cos| ~ {null:.4f}   (E|cos| = sqrt(2/(pi*d)) = "
          f"{(2 / (3.14159265 * d_s)) ** 0.5:.4f} for d_s={d_s})\n")

    hdr = ["layer"] + [f"{x}~{y}" for i, x in enumerate(names) for y in names[i + 1:]] \
        + [f"{n}~mean" for n in names] + [f"gap({n})" for n in names]
    print("  ".join(f"{h:>16s}" for h in hdr))
    for li in layers:
        row, entry = [str(li)], {}
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                c = abs(float(top[x][li] @ top[y][li]))
                row.append(f"{c:.4f}"); entry[f"{x}~{y}"] = c
        for n in names:
            c = abs(float(top[n][li] @ mean_dir[n][li]))
            row.append(f"{c:.4f}"); entry[f"{n}~mean"] = c
        for n in names:
            row.append(f"{gap[n][li]:.2f}"); entry[f"gap_{n}"] = gap[n][li]
        rep["per_layer"][str(li)] = entry
        print("  ".join(f"{v:>16s}" for v in row))

    p = f"{a.out}/directions.json"
    json.dump(rep, open(p, "w"), indent=1)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
