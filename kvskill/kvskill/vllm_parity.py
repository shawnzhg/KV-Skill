"""Cross-checks the vLLM and HF engines for the KV-Skill branch: injection."""

from __future__ import annotations

import argparse
import json
import urllib.request

import torch

from kvskill.rl.tasks import TASKS


def _post(url, ep, payload, timeout=7200):
    req = urllib.request.Request(url.rstrip("/") + ep,
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _divergence(a: list[list[int]], b: list[list[int]]) -> dict:
    exact = 0
    fracs = []
    for x, y in zip(a, b):
        if x == y:
            exact += 1
            fracs.append(1.0)
            continue
        n = min(len(x), len(y))
        i = 0
        while i < n and x[i] == y[i]:
            i += 1
        fracs.append(i / max(1, max(len(x), len(y))))
    n = max(1, len(a))
    return {"exact_match_rate": exact / n,
            "mean_agree_prefix_frac": sum(fracs) / n,
            "divergence": 1.0 - exact / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--task", default="searchqa", choices=sorted(TASKS))
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--factor", type=float, default=2.0)
    ap.add_argument("--abs_tol", type=float, default=0.0,
                    help="absolute divergence ceiling; only useful when the engine "
                         "floor is 0. 0=disabled (old behavior)")
    ap.add_argument("--rand_v", type=float, default=0.0,
                    help="if >0 and the artifact has V=0, fill V with randn scaled "
                         "so that ‖V‖ = this value (probe θ for the gate)")
    ap.add_argument("--sleep", action="store_true",
                    help="single-GPU colocate: the two weight copies never fit, so "
                         "level-1 sleep the server for the HF half and swap the HF "
                         "base weights to pinned CPU for the server half")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from kvskill.artifact import KVSkillArtifact
    from kvskill.dims import FlexAuto
    from kvskill.export import export_from_artifact, export_tensors
    from kvskill.operator import SkillBranch, SkillTheta
    from kvskill.runtime import cut_at_answer, decode_for_reward, generate_batch
    from kvskill.chat import is_harmony, stop_token_ids, tokenize_prompt
    from kvskill.rl.tasks import get_task

    art = KVSkillArtifact.load(a.artifact)
    import os

    tmp = f"/tmp/cn_parity-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    os.makedirs(tmp, exist_ok=True)
    if a.rand_v > 0 and float(art.cn_v.abs().max()) == 0:
        g = torch.Generator().manual_seed(1234)
        v = torch.randn(art.cn_v.shape, generator=g)
        art.cn_v = v * (a.rand_v / v.norm())
        art.meta["stage"] = "parity-probe"
        art.save(f"{tmp}/probe")
        probe_dir = f"{tmp}/probe"
    else:
        probe_dir = a.artifact
    on_payload = export_from_artifact(probe_dir, f"{tmp}/on.safetensors")
    zero = KVSkillArtifact.load(probe_dir)

    off_payload = export_tensors(
        cn_a=zero.cn_a, cn_b=zero.cn_b, cn_k=zero.cn_k,
        cn_v=torch.zeros_like(zero.cn_v), cn_w=zero.cn_w, cn_bl=zero.cn_bl,
        cn_gl=zero.cn_gl, meta=zero.meta, out=f"{tmp}/off.safetensors")

    if a.sleep:
        _post(a.url, "/sleep", {"level": 1})
    task = get_task(a.task)

    mm = bool(getattr(task, "is_multimodal", False))
    flex = FlexAuto(a.model, multimodal=mm)
    eos = stop_token_ids(flex.tokenizer, getattr(flex.model, "generation_config", None))
    pad = flex.tokenizer.pad_token_id or next(iter(eos))
    harmony = is_harmony(flex.tokenizer)
    cut = cut_at_answer if getattr(task, "cut_first_answer", True) else (lambda t: t)
    items = task.val_items[: a.n]
    if mm:
        from kvskill.mm import build_mm_prompt, generate_mm
        prompts = [build_mm_prompt(flex, task.build_messages(it),
                                   enable_thinking=False) for it in items]
    else:
        prompts = [tokenize_prompt(flex.tokenizer, task.build_messages(it),
                                   enable_thinking=False) for it in items]

    theta = SkillTheta(KVSkillArtifact.load(probe_dir), device=flex.device,
                           compute_dtype=flex.dtype)
    branch = SkillBranch(flex, theta.depths)
    branch.probe = True

    def hf(bound):
        branch.bind(theta if bound else None)
        if mm:
            return generate_mm(flex, prompts, eos_ids=eos, pad_id=pad,
                               max_new_tokens=a.max_new, temperature=0.0, chunk=1)
        return generate_batch(flex, prompt_rows=prompts, eos_ids=eos, pad_id=pad,
                              max_new_tokens=a.max_new, temperature=0.0,
                              chunk=a.chunk)

    hf_on = hf(True)
    inj = {int(k): round(v, 5) for k, v in sorted(branch.scales.items())}
    hf_off = hf(False)

    if a.sleep:
        from kvskill.rl.offload import BaseWeightOffloader
        off = BaseWeightOffloader(flex.model)
        off.offload()
        torch.cuda.empty_cache()
        _post(a.url, "/wake", {})

    prompt_len_mismatch: list = []

    def srv(path):
        _post(a.url, "/reload", {"path": path})
        payload = {"max_new_tokens": a.max_new, "temperature": 0.0,
                   "stop_token_ids": sorted(eos)}
        if mm:
            payload["mm_prompts"] = [{"text": p.text, "images": p.images}
                                     for p in prompts]
        else:
            payload["prompts"] = prompts
        res = _post(a.url, "/generate", payload)["results"]
        if mm:

            prompt_len_mismatch.extend(
                {"i": i, "hf": len(p), "vllm": r.get("n_prompt_tokens")}
                for i, (p, r) in enumerate(zip(prompts, res))
                if r.get("n_prompt_tokens") not in (None, len(p)))
        return [r["token_ids"] for r in res]

    sv_on = srv(on_payload)
    sv_off = srv(off_payload)

    def em(rows):
        return sum(task.reward(cut(decode_for_reward(
            flex.tokenizer, r, harmony=harmony)), it)
            for r, it in zip(rows, items)) / max(1, len(items))

    d_off = _divergence(sv_off, hf_off)
    d_on = _divergence(sv_on, hf_on)
    rel_ok = (d_on["divergence"] <= a.factor * max(d_off["divergence"], 1e-9) or
              d_on["divergence"] <= d_off["divergence"] + 1e-9)
    abs_ok = a.abs_tol > 0 and d_on["divergence"] <= a.abs_tol

    ok = (rel_ok or abs_ok) and not prompt_len_mismatch
    res = {
        "n": len(items), "max_new": a.max_new, "inj_scale": inj,
        "multimodal": mm, "prompt_len_mismatch": prompt_len_mismatch[:5],
        "V_norm": float(theta.V.norm()),
        "off": d_off, "on": d_on, "factor": a.factor,
        "abs_tol": a.abs_tol, "passed_by": ("relative" if rel_ok else
                                            "absolute" if abs_ok else "none"),
        "passed": bool(ok),
        "em": {"hf_off": em(hf_off), "vllm_off": em(sv_off),
               "hf_on": em(hf_on), "vllm_on": em(sv_on)},
    }
    print("[parity] " + json.dumps(res, indent=2), flush=True)
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
