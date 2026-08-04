#!/usr/bin/env python
"""Dumps the per-layer singular-value spectrum of each task's derived skill operator."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch


ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvskill_registration.backbone_utils import load_backbone
from kvskill_registration.derive import derive_skill, injection_layers
from kvskill_registration.lowrank import SkillSVD, storage_bytes

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_matched_all import DEPTHS, TASKS

GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tasks", default="livemath,searchqa,stark_prime")
    ap.add_argument("--slots", type=int, default=512)
    ap.add_argument("--out", default="outputs/rank_spectrum")
    a = ap.parse_args()
    names = [t.strip() for t in a.tasks.split(",") if t.strip()]
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hub)
    model = load_backbone(a.hub)
    layers = injection_layers(model, DEPTHS)
    print(f"backbone {a.hub} | injection layers {layers} | slots {a.slots}\n", flush=True)

    report = {}
    for name in names:
        text = open(TASKS[name][1]).read()
        n_tok = len(tok(text)["input_ids"])
        skill = derive_skill(model, tok, text, layers, a.slots).to("cuda", torch.float32)
        svd = SkillSVD(skill)
        N = svd.N

        worst = 0.0
        full = svd.truncate(N)
        for li in layers:

            A = (skill.V[li].double().cpu().T @ skill.K[li].double().cpu()) / N ** 0.5
            B = (full.V[li].double().cpu().T @ full.K[li].double().cpu()) / N ** 0.5
            worst = max(worst, float((A - B).norm() / A.norm()))
        ok = worst < 1e-6
        print(f"[{name}] doc {n_tok} tok -> N={N} slots "
              f"({'TRUNCATED to ' + str(round(100*N/n_tok)) + '%' if n_tok > N else 'fits'})")
        print(f"  C2 reconstruction at r=N: worst rel err {worst:.2e}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            sys.exit(f"C2 FAILED for {name} -- do not spend GPU on the sweep until this passes")

        grid = [r for r in GRID if r <= N] + ([N] if N not in GRID else [])
        rows = []
        for r in sorted(set(grid)):
            e = svd.energy(r)
            rows.append({"r": r, "energy_M": e["energy_M"], "energy_H": e["energy_H"],
                         "rel_error_M": svd.rel_error(r),
                         "bytes_untied_fp32": storage_bytes(r, len(layers), skill.d_s, 4, False),
                         "bytes_tied_fp16": storage_bytes(r, len(layers), skill.d_s, 2, True)})
        print(f"  {'r':>5} {'energy(M)':>10} {'rel err':>9} {'untied fp32':>13} {'tied fp16':>11}")
        for x in rows:
            print(f"  {x['r']:>5} {x['energy_M']:>10.4f} {x['rel_error_M']:>9.4f} "
                  f"{x['bytes_untied_fp32']/2**20:>10.2f} MiB {x['bytes_tied_fp16']/2**20:>8.3f} MiB")
        for thr in (0.90, 0.95, 0.99):
            r90 = next((x["r"] for x in rows if x["energy_M"] >= thr), None)
            print(f"  {int(thr*100)}% of M's energy is reached at r = {r90}")
        report[name] = {"doc_tokens": n_tok, "N": N, "d_s": skill.d_s, "layers": layers,
                        "kept_fraction_of_doc": min(1.0, N / n_tok), "c2_rel_err": worst,
                        "grid": rows,
                        "singular_values": {str(li): svd.S[li].tolist() for li in layers}}
        print(flush=True)
        del skill, svd, full
        torch.cuda.empty_cache()

    p = f"{a.out}/spectrum.json"
    json.dump(report, open(p, "w"), indent=1)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
