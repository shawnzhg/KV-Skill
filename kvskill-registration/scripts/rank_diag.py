#!/usr/bin/env python
"""Per-layer decomposition of the injected update, for every rank and every mode."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch


ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvskill_registration.backbone_utils import chat_template_kwargs, load_backbone
from kvskill_registration.derive import derive_skill, injection_layers, rms_norm
from kvskill_registration.injector import ExternalSkillInjector
from kvskill_registration.interface import ModelInterface
from kvskill_registration.lowrank import SkillSVD
from kvskill_registration.tasks import DATASET_LOADERS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_matched_all import DEPTHS, TASKS, _tc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--t3", default="outputs/registered_bench9_s0/interface_registered.pt")
    ap.add_argument("--task", default="livemath")
    ap.add_argument("--ranks", default="1,2,4,8,16,64,512")
    ap.add_argument("--modes", default="trunc,sham,randsub")
    ap.add_argument("--slots", type=int, default=512)
    ap.add_argument("--n", type=int, default=8, help="prompts to average over")
    ap.add_argument("--out", default="outputs/rank_diag")
    a = ap.parse_args()
    ranks = [int(r) for r in a.ranks.split(",") if r.strip()]
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hub)
    model = load_backbone(a.hub)
    layers = injection_layers(model, DEPTHS)
    d_m = _tc(model).hidden_size

    ck = torch.load(a.t3, map_location="cpu")
    itf = ModelInterface(d_m, d_m, layers, gate_bias_init=-2.0, gain_init=0.0).to("cuda")
    itf.load_state_dict(ck["itf"] if "itf" in ck else ck)
    itf.eval().requires_grad_(False)
    if ck.get("norms"):
        np_ = dict(model.named_parameters())
        for nm, t in ck["norms"].items():
            if nm in np_:
                np_[nm].data.copy_(t.to("cuda", np_[nm].dtype))
    inj = ExternalSkillInjector(model, itf, read_fp32=True)
    assert not inj.read_softmax and inj.calib is None and float(inj.gain_scale) == 1.0

    text = open(TASKS[a.task][1]).read()
    base = derive_skill(model, tok, text, layers, a.slots).to("cuda", torch.float32)
    svd = SkillSVD(base)
    N = svd.N

    items = DATASET_LOADERS[a.task](TASKS[a.task][0], "test")[: a.n]
    prompts = []
    for t in items:
        msgs = [{"role": "system", "content": t["system"]}, {"role": "user", "content": t["prompt"]}]
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_tensors="pt", **chat_template_kwargs(a.hub))
        p = x if isinstance(x, torch.Tensor) else x["input_ids"]
        prompts.append((p if p.dim() == 2 else p.unsqueeze(0)).to("cuda"))


    caps = {}
    from kvskill_registration.backbone_utils import decoder_layers
    blocks = decoder_layers(model)
    handles = [blocks[li].register_forward_hook(
        lambda m, i, o, li=li: caps.__setitem__(li, (o[0] if isinstance(o, tuple) else o).detach()))
        for li in layers]

    rows = []
    try:
        for mode in modes:
            for r in ranks:
                sk = svd.truncate(r, mode).to("cuda", torch.float32)
                acc = {li: {"resp": [], "upd": [], "gate": [], "rel": []} for li in layers}
                for p in prompts:
                    caps.clear()
                    inj.skill = None
                    with torch.no_grad():
                        model(input_ids=p, use_cache=False)
                    for li in layers:
                        h = caps[li].float()
                        hn = rms_norm(h)
                        q = itf.query(hn)
                        K, V = sk.K[li], sk.V[li]
                        aa = torch.einsum("btd,rd->btr", q, K) / (K.shape[0] ** 0.5)
                        resp = torch.einsum("btr,rd->btd", aa, V)
                        upd = itf.write(resp)
                        g = itf.gate(hn, li)
                        delta = float(itf.gain(li)) * g * upd
                        acc[li]["resp"].append(float(resp.pow(2).mean().sqrt()))
                        acc[li]["upd"].append(float(upd.pow(2).mean().sqrt()))
                        acc[li]["gate"].append(float(g.mean()))
                        acc[li]["rel"].append(float(delta.norm() / h.norm()))
                for li in layers:
                    s2 = svd.S[li][:min(r, N)] ** 2
                    rows.append({
                        "mode": mode, "r": min(r, N), "layer": li,
                        "op_norm_2": float(s2.max() / N ** 0.5),
                        "op_norm_F": float(s2.pow(2).sum().sqrt() / N ** 0.5),
                        "rms_response": sum(acc[li]["resp"]) / len(acc[li]["resp"]),
                        "rms_update": sum(acc[li]["upd"]) / len(acc[li]["upd"]),
                        "gate": sum(acc[li]["gate"]) / len(acc[li]["gate"]),
                        "gain": float(itf.gain(li)),
                        "rel_delta": sum(acc[li]["rel"]) / len(acc[li]["rel"])})
                m = [x for x in rows if x["mode"] == mode and x["r"] == min(r, N)]
                print(f"{mode:8s} r={min(r,N):<4d} "
                      f"||M||_F {sum(x['op_norm_F'] for x in m)/len(m):8.4f}  "
                      f"resp {sum(x['rms_response'] for x in m)/len(m):8.5f}  "
                      f"upd {sum(x['rms_update'] for x in m)/len(m):8.5f}  "
                      f"gate {sum(x['gate'] for x in m)/len(m):.4f}  "
                      f"rel_delta {sum(x['rel_delta'] for x in m)/len(m):.5f}", flush=True)
                del sk
                torch.cuda.empty_cache()
    finally:
        for h_ in handles:
            h_.remove()
        inj.skill = None

    p = f"{a.out}/diag_{a.task}.json"
    json.dump({"hub": a.hub, "task": a.task, "N": N, "layers": layers, "n_prompts": len(prompts),
               "rows": rows}, open(p, "w"), indent=1)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
