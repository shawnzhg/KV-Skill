"""Runs the correctness gates for a KV-Skill artifact."""

from __future__ import annotations

import argparse
import json

import torch

from kvskill.artifact import KVSkillArtifact
from kvskill.dims import FlexAuto
from kvskill.operator import SkillBranch, SkillTheta
from kvskill.runtime import cut_at_answer, decode_for_reward, generate_batch
from kvskill.rl.tasks import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--task", default="searchqa", choices=sorted(TASKS))
    ap.add_argument("--eval_limit", type=int, default=16, help="0 disables G3")
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--gen_chunk", type=int, default=8)
    ap.add_argument("--n_probe", type=int, default=4, help="seqs for G1/G2")
    ap.add_argument("--probe_len", type=int, default=512)
    ap.add_argument("--inj_lo", type=float, default=0.01)
    ap.add_argument("--inj_hi", type=float, default=0.30)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    res: dict = {"model": a.model, "artifact": a.artifact}
    torch.manual_seed(0)


    from kvskill.rl.tasks import get_task
    task = get_task(a.task)

    mm = bool(getattr(task, "is_multimodal", False))
    flex = FlexAuto(a.model, multimodal=mm)
    art = KVSkillArtifact.load(a.artifact)
    assert art.meta.get("is_kvskill"), "not a KV-Skill artifact"
    theta = SkillTheta(art, device=flex.device, compute_dtype=flex.dtype)
    branch = SkillBranch(flex, theta.depths)
    d = flex.dims
    layers = flex.text_model.layers
    kinds = {}
    for idx in theta.depths:
        ann = getattr(type(layers[idx]).forward, "__annotations__", {}).get("return")
        kinds[idx] = getattr(ann, "__name__", str(ann))
    res["G0"] = dict(passed=True, arch=d.model_type, d_m=d.d_m, L=d.n_layers,
                     depths=theta.depths, d_s=theta.d_s, r=theta.r,
                     n_linear_layers=len(d.linear_layers),
                     trainable_M=round(theta.num_trainable() / 1e6, 4),
                     layer_return_annotation=kinds)
    print(f"[G0] {flex} depths={theta.depths} d_s={theta.d_s} r={theta.r} "
          f"trainable={theta.num_trainable()/1e6:.3f}M returns={kinds}", flush=True)

    from kvskill.chat import is_harmony, stop_token_ids, tokenize_prompt
    eos_ids = stop_token_ids(flex.tokenizer,
                             getattr(flex.model, "generation_config", None))
    pad_id = flex.tokenizer.pad_token_id or next(iter(eos_ids))
    harmony = is_harmony(flex.tokenizer)
    cut = cut_at_answer if getattr(task, "cut_first_answer", True) else (lambda t: t)

    mm_probe = None
    if mm:
        from kvskill.mm import build_mm_prompt, generate_mm, stack_mm


        mm_probe = [build_mm_prompt(flex, task.build_messages(it),
                                    enable_thinking=False)
                    for it in task.val_items[: a.n_probe]]
        prompts = [p.ids for p in mm_probe]
    else:
        prompts = []
        for it in task.val_items[: a.n_probe]:
            ids = tokenize_prompt(flex.tokenizer, task.build_messages(it),
                                  enable_thinking=False)
            prompts.append(ids[-a.probe_len:])
    T = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), T), pad_id, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, : len(p)] = torch.tensor(p)
    ids = ids.to(flex.device)
    mm_kwargs = (stack_mm(mm_probe, T, flex.device, flex.dtype) if mm else {})

    def _hidden():
        if mm:
            from kvskill.mm import mm_forward
            return mm_forward(flex, ids, mm_kwargs)
        return flex.text_model(input_ids=ids, use_cache=False).last_hidden_state


    v_is_zero = bool(theta.V.detach().abs().max() == 0)
    with torch.no_grad():
        branch.bind(None)
        lg_off = flex.lm_head(_hidden()[:, -1]).float()
        branch.probe = True
        branch.bind(theta)
        lg_on = flex.lm_head(_hidden()[:, -1]).float()
        branch.probe = False
    bitwise = bool(torch.equal(lg_off, lg_on))
    maxdiff = float((lg_off - lg_on).abs().max())
    g1_pass = bitwise if v_is_zero else True
    res["G1"] = dict(passed=g1_pass, v_is_zero=v_is_zero, bitwise_identical=bitwise,
                     max_abs_logit_diff=maxdiff)
    print(f"[G1] identity: V==0 {v_is_zero} | bitwise {bitwise} | "
          f"max|dlogit| {maxdiff:.3e} -> {'PASS' if g1_pass else 'FAIL'}", flush=True)


    scales = {int(k): round(v, 5) for k, v in sorted(branch.scales.items())}
    gates = {int(k): round(v, 4) for k, v in sorted(branch.gates.items())}
    if v_is_zero:
        g2_pass, note = True, "V=0 init: delta is exactly 0 by construction (INFO only)"
        weak = False
    else:

        g2_pass = all(v <= a.inj_hi for v in scales.values())
        weak = all(v < a.inj_lo for v in scales.values())
        note = (f"ceiling {a.inj_hi} enforced; floor {a.inj_lo} advisory"
                + (" (WEAK: every depth below the floor)" if weak else ""))
    res["G2"] = dict(passed=g2_pass, weak=weak, inj_scale=scales,
                     gate_mean=gates, note=note)
    print(f"[G2] inj ‖delta‖/‖h‖ {scales} gate {gates} ({note}) -> "
          f"{'PASS' if g2_pass else 'FAIL'}", flush=True)


    if a.eval_limit:
        items = task.val_items[: a.eval_limit]
        if mm:
            rows = [build_mm_prompt(flex, task.build_messages(it),
                                    enable_thinking=False) for it in items]
        else:
            rows = [tokenize_prompt(flex.tokenizer, task.build_messages(it),
                                    enable_thinking=False) for it in items]

        def em(bound):
            branch.bind(theta if bound else None)
            if mm:
                resp = generate_mm(flex, rows, eos_ids=eos_ids, pad_id=pad_id,
                                   max_new_tokens=a.max_new, temperature=0.0,
                                   chunk=1)
            else:
                resp = generate_batch(flex, prompt_rows=rows, eos_ids=eos_ids,
                                      pad_id=pad_id, max_new_tokens=a.max_new,
                                      temperature=0.0, chunk=a.gen_chunk)
            c = sum(task.reward(cut(decode_for_reward(
                flex.tokenizer, r, harmony=harmony)), it)
                for r, it in zip(resp, items))
            return c / len(items), resp

        em_on, r_on = em(True)
        em_off, r_off = em(False)
        same_tokens = all(x == y for x, y in zip(r_on, r_off))
        g3_pass = (em_on == em_off) if v_is_zero else True
        res["G3"] = dict(passed=g3_pass, n=len(items), em_theta=em_on,
                         em_noskill=em_off, identical_generations=same_tokens)
        print(f"[G3] n={len(items)} em(θ)={em_on:.4f} em(no-skill)={em_off:.4f} "
              f"identical_tokens={same_tokens} -> {'PASS' if g3_pass else 'FAIL'}",
              flush=True)

    res["ALL_PASS"] = all(v["passed"] for k, v in res.items()
                          if isinstance(v, dict) and "passed" in v)
    print("[gates] " + json.dumps(res), flush=True)
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ALL_PASS"] else 1)


if __name__ == "__main__":
    main()
