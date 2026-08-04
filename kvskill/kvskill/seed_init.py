"""Seeds the KV-Skill carrier's (K, V) slots from a text skill via a one-shot."""

from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


@torch.no_grad()
def prefill_states(flex, depths: list[int], text: str, *, max_tokens: int = 0):
    layers = flex.text_model.layers
    cap: dict[int, torch.Tensor] = {}
    handles = []
    for idx in depths:
        def mk(idx):
            def hook(module, args, output):
                h = output if torch.is_tensor(output) else output[0]
                if not torch.is_tensor(h):
                    raise TypeError(f"layer {idx}: expected the residual stream as a "
                                    f"tensor (or first tuple element), got {type(h).__name__}")
                cap[idx] = h.detach()[0]
            return hook
        handles.append(layers[idx].register_forward_hook(mk(idx)))
    try:
        ids = flex.tokenizer(text, return_tensors="pt").input_ids.to(flex.device)
        if max_tokens and ids.shape[1] > max_tokens:
            ids = ids[:, :max_tokens]
        flex.text_model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {d: cap[d].float() for d in depths}, int(ids.shape[1])


def derive_slots(states: dict[int, torch.Tensor], A: torch.Tensor, r: int):
    d_s = A.shape[0]
    R = torch.zeros(d_s, d_s, dtype=torch.float64)
    for h in states.values():
        s = rms_norm(h) @ A.to(h).T
        s_hat = F.normalize(s, dim=-1)
        R += (s_hat.T @ s_hat).double().cpu()
    R /= len(states)
    R = 0.5 * (R + R.T)
    evals, evecs = torch.linalg.eigh(R)
    spec = evals.flip(0).clamp_min(0.0)
    lam, U = spec[:r], evecs.flip(1)[:, :r]
    energy = spec.pow(2).sum().clamp_min(1e-30)
    retained = float(lam.pow(2).sum() / energy)
    return U, lam, retained, spec


SEED_SOURCES: dict[str, tuple[str, str]] = {
    "searchqa":       ("skillopt", "third_party/SkillOpt/skillopt/envs/searchqa/skills/initial.md"),
    "livemath":       ("skillopt", "third_party/SkillOpt/skillopt/envs/livemathematicianbench/skills/initial.md"),
    "docvqa":         ("skillopt", "third_party/SkillOpt/skillopt/envs/docvqa/skills/initial.md"),
    "officeqa":       ("skillopt", "third_party/SkillOpt/skillopt/envs/officeqa/skills/initial.md"),
    "ssb":            ("skillopt", "third_party/SkillOpt/skillopt/envs/spreadsheetbench/skills/initial.md"),
    "alfworld":       ("skillopt", "third_party/SkillOpt/skillopt/envs/alfworld/skills/initial.md"),
    "csqa":           ("human",    "data/skills_mcq/csqa.md"),
    "openbookqa":     ("human",    "data/skills_mcq/openbookqa.md"),
    "arc":            ("human",    "data/skills_mcq/arc.md"),
    "stark_prime":      ("schema", "data/skills_stark/stark_prime-schema.md"),
    "stark_mag":        ("schema", "data/skills_stark/stark_mag-schema.md"),
    "stark_prime_type": ("schema", "data/skills_stark/stark_prime-schema.md"),
}

FORBIDDEN_SEED = "gpt5.5_skill.md"


def resolve_seed(task: str, root: str | None = None) -> tuple[str, str]:
    import os

    if task not in SEED_SOURCES:
        raise KeyError(
            f"task {task!r} has no known seed source. Known: "
            f"{sorted(SEED_SOURCES)}. Add an entry to SEED_SOURCES (and say "
            f"whether it is SkillOpt's own seed or a skill we wrote) before "
            f"running a seeded-start arm on it.")
    kind, rel = SEED_SOURCES[task]
    root = root or os.environ.get("KVSKILL_ROOT") or "."
    return os.path.join(root, rel), kind


def _common_suffix_len(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


@torch.no_grad()
def collect_fit_normal_eqs(flex, depths, task, skill_text, art, K, *,
                           n_items: int, suffix_cap: int, max_teacher_prompt: int,
                           branch=None, theta=None, v_cur=None,
                           per_depth: bool = False):
    from kvskill.chat import PromptTooLongError, tokenize_prompt

    d_m, r = art.cn_a.shape[1], K.shape[1]
    A = art.cn_a.double()
    wg, blv = art.cn_w.double(), art.cn_bl.double()
    C = torch.zeros(r, r, dtype=torch.float64)
    Yc = torch.zeros(d_m, r, dtype=torch.float64)
    ysq, used, rows = 0.0, 0, 0
    nD = len(depths)
    Cd = [torch.zeros(r, r, dtype=torch.float64) for _ in range(nD)]
    Ycd = [torch.zeros(d_m, r, dtype=torch.float64) for _ in range(nD)]
    ysqd = [0.0] * nD
    if per_depth and v_cur is not None:
        raise ValueError("per_depth normal equations do not support a v_cur "
                         "remainder target (refine must be 1, so v_cur is None)")
    Kn = F.normalize(K.double(), dim=0)

    mm = bool(getattr(task, "is_multimodal", False))
    if mm:
        from kvskill.mm import build_mm_prompt, mm_forward, stack_mm

    def render(it, skill):

        if hasattr(task, "raw_prompt_ids"):
            ids = task.raw_prompt_ids(it, skill)
            return ids, (lambda: flex.text_model(
                input_ids=torch.tensor(ids, device=flex.device).unsqueeze(0),
                use_cache=False))
        msgs = (task.build_messages(it) if not skill
                else task._mod.build_messages(it, skill_content=skill))
        if mm:

            p = build_mm_prompt(flex, msgs, enable_thinking=False)
            ids = list(p.ids)
            return ids, (lambda: mm_forward(
                flex, torch.tensor(ids, device=flex.device).unsqueeze(0),
                stack_mm([p], len(ids), flex.device, flex.dtype)))
        ids = tokenize_prompt(flex.tokenizer, msgs, enable_thinking=False,
                              **({} if not skill else {"max_tokens": max_teacher_prompt}))
        return ids, (lambda: flex.text_model(
            input_ids=torch.tensor(ids, device=flex.device).unsqueeze(0),
            use_cache=False))

    layers = flex.text_model.layers
    cap: dict[int, torch.Tensor] = {}
    handles = []
    for idx in depths:
        def mk(idx):
            def hook(module, args, output):
                h = output if torch.is_tensor(output) else output[0]
                cap[idx] = h.detach()[0]
            return hook


        handles.append(layers[idx].register_forward_hook(mk(idx), prepend=True))
    try:
        for it in task.train_items[: n_items * 3]:
            if used >= n_items:
                break
            try:
                sp, run_s = render(it, None)
                tp, run_t = render(it, skill_text)
            except PromptTooLongError:
                continue
            sfx = min(_common_suffix_len(sp, tp), suffix_cap, len(sp) - 4)
            if sfx < 8:
                continue
            if branch is not None:
                branch.bind(theta)
            run_s()
            h_s = {d: cap[d][-sfx:].double().cpu() for d in depths}
            if branch is not None:
                branch.bind(None)
            run_t()
            h_t = {d: cap[d][-sfx:].double().cpu() for d in depths}
            for li, d in enumerate(depths):
                x = rms_norm(h_s[d])
                q = F.normalize(x @ A.T, dim=-1)
                g = torch.sigmoid(x @ wg + blv[li]).unsqueeze(-1)
                c = g * (q @ Kn)
                y = h_t[d] - h_s[d]
                if v_cur is not None:

                    y = y - c @ v_cur.T @ art.cn_b.double().T
                if per_depth:
                    Cd[li] += c.T @ c
                    Ycd[li] += y.T @ c
                    ysqd[li] += float(y.pow(2).sum())
                else:
                    C += c.T @ c
                    Yc += y.T @ c
                    ysq += float(y.pow(2).sum())
                rows += int(c.shape[0])
            used += 1
    finally:
        for h in handles:
            h.remove()
        if branch is not None:
            branch.bind(None)
    if used == 0:
        raise RuntimeError("no usable train item: every prompt pair was skipped "
                           "(common suffix < 8 tokens or teacher prompt too long)")
    print(f"[seed_init] fit pairs: {used} items x {len(depths)} depths -> {rows} rows",
          flush=True)
    if per_depth:
        return Cd, Ycd, ysqd, used, rows
    return C, Yc, ysq, used, rows


def solve_v(art, C, Yc, ysq, *, ridge: float = 1e-6):
    B = art.cn_b.double()
    G0 = B.T @ B
    RHS = B.T @ Yc
    d_s, r = G0.shape[0], C.shape[0]
    G = G0 + ridge * (G0.diagonal().mean()) * torch.eye(d_s, dtype=torch.float64)
    Cr = C + ridge * (C.diagonal().mean()) * torch.eye(r, dtype=torch.float64)
    V = torch.linalg.solve(Cr.T, torch.linalg.solve(G, RHS).T).T
    sq = max(ysq - 2.0 * float((V * RHS).sum()) + float((V.T @ G0 @ V * C.T).sum()), 0.0)
    rel = float((sq / max(ysq, 1e-30)) ** 0.5)
    return V, rel, sq


@torch.no_grad()
def apply_inj_cap(flex, branch, art, K, V, bl, probe_ids, *, cap: float,
                  v_per_depth: bool, iters: int = 6, tol: float = 0.02):
    from kvskill.artifact import KVSkillArtifact
    from kvskill.operator import SkillTheta

    def measure(Vx):
        trial = KVSkillArtifact(
            keys=art.keys, values=art.values, cn_a=art.cn_a, cn_b=art.cn_b,
            cn_k=K, cn_v=Vx.float().contiguous(), cn_w=art.cn_w,
            cn_bl=torch.tensor(bl, dtype=art.cn_bl.dtype),
            meta=dict(art.meta, **({"cn_v_per_depth": True} if v_per_depth else {})))
        th = SkillTheta(trial, device=flex.device, compute_dtype=flex.dtype)
        m = measure_inj(flex, branch, th, probe_ids)
        return {int(k): float(v) for k, v in sorted(m.items())}

    total, trace = 1.0, []
    Vx = V
    for _ in range(max(1, iters)):
        inj = measure(Vx)
        hi = max(inj.values())
        trace.append({str(k): round(v, 6) for k, v in inj.items()})
        if hi <= 0:
            raise RuntimeError(f"injection probe is degenerate: {inj}")
        if abs(hi - cap) <= tol * cap:
            break
        s = cap / hi
        Vx = Vx * s
        total *= s
    inj = measure(Vx)
    print(f"[seed_init] --inj_cap {cap}: V scaled by {total:.6f} "
          f"(‖V‖ {float(V.norm()):.4f} -> {float(Vx.norm()):.4f}), "
          f"inj {inj}", flush=True)
    return Vx, total, inj, trace


def solve_w(C, Yc, ysq, *, ridge: float = 1e-6):
    r = C.shape[0]
    Cr = C + ridge * (C.diagonal().mean()) * torch.eye(r, dtype=torch.float64)
    W = torch.linalg.solve(Cr, Yc.T).T
    sq = max(ysq - 2.0 * float((W * Yc).sum())
             + float(((W @ C) * W).sum()), 0.0)
    rel = float((sq / max(ysq, 1e-30)) ** 0.5)
    return W, rel, sq


def decompose_w(W_list, B_orig, *, tol: float = 1e-8):
    d_m, d_s = B_orig.shape
    M = torch.cat([w.double() for w in W_list], dim=1)
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    keep = int((S > tol * float(S[0])).sum()) if S.numel() and float(S[0]) > 0 else 0
    if keep > d_s:
        raise ValueError(
            f"decompose_w: the per-depth optima span {keep} dimensions but "
            f"range(B) has only d_s={d_s}. Raise d_s (or r*D <= d_s) — silently "
            f"truncating would make the factorization inexact and the reported "
            f"residual a lie.")
    U = U[:, :keep].contiguous()
    Bo = B_orig.double()
    R = Bo - U @ (U.T @ Bo)
    Q2, _ = torch.linalg.qr(R)
    Q = torch.cat([U, Q2[:, :d_s - keep]], dim=1)
    s = float(Bo.norm()) / (d_s ** 0.5)
    B_new = (Q * s)
    B32 = B_new.float().contiguous()
    Vs32, errs, errs64 = [], [], []
    for w in W_list:
        V = (Q.T @ w.double()) / s
        errs64.append(float((B_new @ V - w.double()).norm()
                            / max(float(w.double().norm()), 1e-30)))
        V32 = V.float().contiguous()
        Vs32.append(V32)

        errs.append(float((B32.double() @ V32.double() - w.double()).norm()
                          / max(float(w.double().norm()), 1e-30)))
    orth = float((Q.T @ Q - torch.eye(d_s, dtype=torch.float64)).abs().max())
    info = dict(keep=keep, d_s=d_s, scale=s,
                factor_rel_err=[round(e, 12) for e in errs],
                factor_rel_err_fp64=[round(e, 15) for e in errs64],
                q_orth_err=orth,
                b_fro_before=float(Bo.norm()), b_fro_after=float(B_new.norm()))
    worst, worst64 = (max(errs) if errs else 0.0), (max(errs64) if errs64 else 0.0)
    if worst > 1e-5 or worst64 > 1e-9 or orth > 1e-9:
        raise ValueError(
            f"decompose_w: factorization is not exact (worst ||BV-W||/||W|| = "
            f"{worst:.3e} at fp32 / {worst64:.3e} at fp64, Q orthonormality error "
            f"{orth:.3e}). The reported residual would not be the residual of what "
            f"gets saved.")
    return B32, Vs32, info


@torch.no_grad()
def measure_inj(flex, branch, theta, ids) -> dict[int, float]:
    branch.scales.clear()
    branch.probe = True
    branch.bind(theta)
    flex.text_model(input_ids=ids, use_cache=False)
    branch.bind(None)
    branch.probe = False
    return dict(branch.scales)


def calib_prompt_ids(flex, task_name: str | None, skill_text: str, *,
                     n_probe: int, probe_len: int):
    from kvskill.chat import tokenize_prompt

    prompts: list[list[int]] = []
    if task_name:
        from kvskill.rl.tasks import TASKS, get_task
        if task_name in TASKS:
            task = get_task(task_name)
            for it in task.val_items[:n_probe]:
                ids = tokenize_prompt(flex.tokenizer, task.build_messages(it),
                                      enable_thinking=False)
                prompts.append(ids[-probe_len:])
        else:
            print(f"[seed_init] task {task_name!r} is not in the single-turn registry "
                  f"{sorted(TASKS)}; calibrating on the skill text itself", flush=True)
    if not prompts:
        ids = flex.tokenizer(skill_text, return_tensors="pt").input_ids[0].tolist()
        prompts.append(ids[-probe_len:])
    pad = flex.tokenizer.pad_token_id
    if pad is None:
        pad = flex.tokenizer.eos_token_id or 0
    T = max(len(p) for p in prompts)
    out = torch.full((len(prompts), T), int(pad), dtype=torch.long)
    for i, p in enumerate(prompts):
        out[i, : len(p)] = torch.tensor(p)
    return out.to(flex.device)


def _logit(g: float) -> float:
    return math.log(g / (1.0 - g))


def build_seeded(base_init: str, skill_path: str, out_path: str, *,
                 model_name: str | None = None, max_tokens: int = 0,
                 inj_target: float = 0.10, calib_task: str | None = None,
                 n_probe: int = 4, probe_len: int = 512, equalize: bool = False,
                 calib_iters: int = 6, g_lo: float = 0.02, g_hi: float = 0.9,
                 mode: str = "fit", fit_task: str | None = None, refine: int = 1,
                 fit_items: int = 64, suffix_cap: int = 128,
                 fit_prompts_jsonl: str = "",
                 max_teacher_prompt: int = 8192, ridge: float = 1e-6,
                 v_cap: float = 0.0, v_target: float = 0.0,
                 allow_product: bool = False,
                 solve: str = "v", v_per_depth: bool = False,
                 inj_cap: float = 0.0) -> dict:
    from kvskill.artifact import KVSkillArtifact
    from kvskill.dims import FlexAuto
    from kvskill.operator import SkillBranch, SkillTheta
    from kvskill.rank_probe import entropy_effective_rank

    if mode not in ("fit", "derive"):
        raise ValueError(f"unknown --mode {mode!r} (expected fit|derive)")
    if solve not in ("v", "w"):
        raise ValueError(f"unknown --solve {solve!r} (expected v|w)")
    if mode == "derive" and (solve != "v" or v_per_depth):
        raise ValueError(
            "--solve w / --v_per_depth are least-squares options and belong to "
            "--mode fit; derive mode copies kvskill-registration's slots and has no solve.")
    if mode == "derive" and calib_task is not None:
        from kvskill.rl.tasks import TASKS, get_task
        if calib_task in TASKS and getattr(get_task(calib_task), "is_multimodal", False):
            raise ValueError(
                f"--mode derive cannot calibrate on the multimodal task {calib_task!r}: "
                f"its prompts carry images and the scale probe is text-only, so it would "
                f"silently calibrate against an image-less prompt. Use --mode fit (which "
                f"runs the two passes through mm_forward) for image benchmarks.")

    art = KVSkillArtifact.load(base_init)
    assert art.meta.get("is_kvskill"), f"{base_init} is not a KV-Skill artifact"
    assert float(art.cn_v.abs().max()) == 0.0, (
        f"--base_init must be a V=0 identity artifact (got ||V|| = "
        f"{float(art.cn_v.norm()):.4f}); seeding an already-trained theta would mix "
        f"two starting points")
    model = art.meta["base_model"]
    if model_name is not None:
        assert model == model_name, (model, model_name)
    depths = list(art.meta["cn_depths"])
    d_s, r = int(art.meta["cn_ds"]), int(art.meta["cn_r"])
    if FORBIDDEN_SEED in skill_path and not allow_product:
        raise ValueError(
            f"{skill_path} is SkillOpt's OPTIMIZED OUTPUT, not a seed. Starting from "
            f"an opponent's product gives numbers that are not "
            f"comparable to the mainline — only skills/initial.md (or one of our own "
            f"'human' skills, see SEED_SOURCES) may be loaded. Pass allow_product=True "
            f"(CLI --allow_product) ONLY for a deliberately labelled upper-bound probe; "
            f"the artifact and run dir then carry a `prod` tag so the number can never "
            f"be mistaken for columns 8/9 (start parity).")
    if solve == "w" and FORBIDDEN_SEED in skill_path:
        print(f"[seed_init] --solve w WITH THE PRODUCT SKILL: B is now fitted to "
              f"Delta-h produced by SkillOpt's OPTIMIZED skill. This is a CARRIER-"
              f"CAPACITY UPPER-BOUND PROBE and must never be reported as columns 8/9 "
              f"nor as a KV-Skill result.", flush=True)
    if FORBIDDEN_SEED in skill_path:
        print(f"[seed_init]  PRODUCT START (--allow_product): loading SkillOpt's "
              f"OPTIMIZED skill, not the seed. This is an UPPER-BOUND PROBE — it is NOT "
              f"start parity with SkillOpt/SoftSkill and must be reported under its own "
              f"label, never as columns 8/9.", flush=True)
    skill_text = open(skill_path).read()


    task, mm = None, False
    if mode == "fit":
        if fit_task is None:
            raise ValueError("mode=fit needs --fit_task (the benchmark whose TRAIN "
                             "prompts carry the two-pass Delta-h measurement)")
        if fit_prompts_jsonl:
            from kvskill.agentic_fit import STYLES
            if fit_task not in STYLES:
                raise ValueError(
                    f"--fit_prompts_jsonl is only for agentic tasks; --fit_task "
                    f"{fit_task!r} is not in {sorted(STYLES)}")
            mm = False
        else:
            from kvskill.rl.tasks import TASKS, get_task
            if fit_task not in TASKS:
                raise ValueError(f"--fit_task {fit_task!r} is not in the task registry "
                                 f"{sorted(TASKS)} (agentic tasks need --fit_prompts_jsonl set)")
            task = get_task(fit_task)
            mm = bool(getattr(task, "is_multimodal", False))
    flex = FlexAuto(model, multimodal=mm)
    if mode == "fit" and fit_prompts_jsonl:
        from kvskill.agentic_fit import (AgenticPromptTask, STYLES,
                                                   load_agentic_prompts)
        _prompts, _ = load_agentic_prompts(flex.tokenizer, fit_prompts_jsonl,
                                           n_items=fit_items * 3)
        task = AgenticPromptTask(flex.tokenizer, _prompts, skill_text,
                                 STYLES[fit_task])
    states, n_tok = prefill_states(flex, depths, skill_text, max_tokens=max_tokens)
    U, lam, retained, spec = derive_slots(states, art.cn_a, r)
    del states

    alpha0 = 1.0 / math.sqrt(max(1, n_tok))
    K = U.float().contiguous()


    probe_ids = calib_prompt_ids(flex, None if mm else calib_task, skill_text,
                                 n_probe=n_probe, probe_len=probe_len)


    if mode == "fit":
        if equalize:
            raise ValueError("--equalize belongs to mode=derive: in fit mode the least "
                             "squares sets the magnitude and b_l stays at the base "
                             "artifact's value, so there is nothing to equalize")
        if refine != 1:
            raise ValueError(
                f"--refine must be 1 (got {refine}): the outer fixed point does not "
                f"contract — measured flat-residual/inflating-norm on all six cells and "
                f"a rising residual on a controlled backbone. One closed-form solve is "
                f"the supported contract.")
        branch = SkillBranch(flex, depths)
        if solve == "w" or v_per_depth:
            Cx, Ycx, ysqx, used, rows = collect_fit_normal_eqs(
                flex, depths, task, skill_text, art, K, n_items=fit_items,
                suffix_cap=suffix_cap, max_teacher_prompt=max_teacher_prompt,
                per_depth=v_per_depth)
            Cs, Ycs, ysqs = ((Cx, Ycx, ysqx) if v_per_depth
                             else ([Cx], [Ycx], [ysqx]))
            per_rel, sq_tot, ysq_tot, Vs = [], 0.0, 0.0, []
            dec = None
            if solve == "w":
                Ws = []
                for Ci, Yci, ysqi in zip(Cs, Ycs, ysqs):
                    Wi, rel_i, sq_i = solve_w(Ci, Yci, ysqi, ridge=ridge)
                    Ws.append(Wi); per_rel.append(round(rel_i, 6))
                    sq_tot += sq_i; ysq_tot += ysqi
                B_new, Vs, dec = decompose_w(Ws, art.cn_b)
                print(f"[seed_init] S1 decompose_w: rank(span of the per-depth "
                      f"optima) = {dec['keep']} <= d_s = {dec['d_s']}; "
                      f"‖B‖_F {dec['b_fro_before']:.4f} -> {dec['b_fro_after']:.4f}; "
                      f"worst ‖BV−W‖/‖W‖ = {max(dec['factor_rel_err']):.2e}",
                      flush=True)
            else:
                B_new = art.cn_b
                for Ci, Yci, ysqi in zip(Cs, Ycs, ysqs):
                    Vi, rel_i, sq_i = solve_v(art, Ci, Yci, ysqi, ridge=ridge)
                    Vs.append(Vi.float().contiguous()); per_rel.append(round(rel_i, 6))
                    sq_tot += sq_i; ysq_tot += ysqi
            rel_tot = float((sq_tot / max(ysq_tot, 1e-30)) ** 0.5)
            V = (torch.stack(Vs).contiguous() if v_per_depth
                 else Vs[0].float().contiguous())
            print(f"[seed_init] solve={solve} v_per_depth={v_per_depth}: "
                  f"rel_residual (‖Δh−write‖/‖Δh‖) = {rel_tot:.6f}  "
                  f"per-depth {per_rel}  ‖V‖_F = {float(V.norm()):.4f}", flush=True)
            fmeta = dict(art.meta)
            if v_per_depth:
                fmeta["cn_v_per_depth"] = True
            theta_fin = SkillTheta(
                KVSkillArtifact(keys=art.keys, values=art.values, cn_a=art.cn_a,
                                cn_b=B_new, cn_k=K, cn_v=V, cn_w=art.cn_w,
                                cn_bl=art.cn_bl, meta=fmeta),
                device=flex.device, compute_dtype=flex.dtype)
            inj_final = {int(k): float(v) for k, v in
                         sorted(measure_inj(flex, branch, theta_fin, probe_ids).items())}
            cap_scale = None
            if inj_cap and max(inj_final.values()) > inj_cap:
                V, cap_scale, inj_final, _ = apply_inj_cap(
                    flex, branch, art, K, V, [float(x) for x in art.cn_bl.tolist()],
                    probe_ids, cap=inj_cap, v_per_depth=v_per_depth)
            branch.remove()
            return _finish(
                art, K, V, [float(x) for x in art.cn_bl.tolist()], out_path,
                base_init, depths, r, d_s, n_tok, skill_path, retained, spec,
                None, inj_target, equalize,
                [{"note": f"solve={solve} v_per_depth={v_per_depth}: least squares "
                          f"sets ‖V‖" + ("" if cap_scale is None else
                                         f", then --inj_cap {inj_cap} scaled V by "
                                         f"{cap_scale:.6f}"),
                  "inj_cap": inj_cap, "cap_scale": cap_scale}],
                inj_final,
                {li: torch.sigmoid(art.cn_bl[i]).item() for i, li in enumerate(depths)},
                [], calib_task, int(probe_ids.shape[0]), entropy_effective_rank,
                mode=mode, b_override=(B_new if solve == "w" else None),
                v_per_depth=v_per_depth,
                fit=dict(task=fit_task, items=used, rows=rows, passes=1,
                         solve=solve, v_per_depth=v_per_depth,
                         rel_residual=rel_tot, residual_trace=[round(rel_tot, 6)],
                         per_depth_rel=per_rel, decompose=dec,
                         suffix_cap=suffix_cap, ridge=ridge))
        V, resid_trace, ysq0 = None, [], None
        ridge_used = ridge
        for it in range(max(1, refine)):
            theta_cur = None
            if V is not None:
                cur = KVSkillArtifact(
                    keys=art.keys, values=art.values, cn_a=art.cn_a, cn_b=art.cn_b,
                    cn_k=K, cn_v=V.float().contiguous(), cn_w=art.cn_w,
                    cn_bl=art.cn_bl, meta=dict(art.meta))
                theta_cur = SkillTheta(cur, device=flex.device,
                                           compute_dtype=flex.dtype)
            C, Yc, ysq, used, rows = collect_fit_normal_eqs(
                flex, depths, task, skill_text, art, K, n_items=fit_items,
                suffix_cap=suffix_cap, max_teacher_prompt=max_teacher_prompt,
                branch=(branch if theta_cur is not None else None), theta=theta_cur,
                v_cur=V)
            dV, rel, sq = solve_v(art, C, Yc, ysq, ridge=ridge)

            if v_cap and float((V + dV if V is not None else dV).norm()) > v_cap:
                r_eff = ridge
                while float((V + dV if V is not None else dV).norm()) > v_cap \
                        and r_eff < 1e3:
                    r_eff *= 10.0
                    dV, rel, sq = solve_v(art, C, Yc, ysq, ridge=r_eff)
                print(f"[seed_init] v_cap {v_cap}: ridge {ridge} -> {r_eff}  "
                      f"||dV||_F = {float(dV.norm()):.4f}", flush=True)
                ridge_used = r_eff
            V = dV if V is None else (V + dV)
            if ysq0 is None:
                ysq0 = ysq
            rel_abs = float((sq / max(ysq0, 1e-30)) ** 0.5)
            resid_trace.append(round(rel_abs, 6))
            print(f"[seed_init] fit pass {it}: rel_residual ||dh-BVc||/||dh|| = "
                  f"{rel_abs:.4f}  ||V||_F = {float(V.norm()):.4f}", flush=True)

        if v_target and float(V.norm()) > 0:
            v_pre = float(V.norm())
            V = V * (v_target / v_pre)
            print(f"[seed_init] v_target {v_target:.4f}: ||V||_F {v_pre:.4f} -> "
                  f"{float(V.norm()):.4f} (pure rescale, direction preserved)", flush=True)
        V = V.float().contiguous()
        alpha, bl, g_want, clipped = None, \
            [float(x) for x in art.cn_bl.tolist()], \
            {li: torch.sigmoid(art.cn_bl[i]).item() for i, li in enumerate(depths)}, []
        theta_fin = SkillTheta(
            KVSkillArtifact(keys=art.keys, values=art.values, cn_a=art.cn_a,
                            cn_b=art.cn_b, cn_k=K, cn_v=V, cn_w=art.cn_w,
                            cn_bl=art.cn_bl, meta=dict(art.meta)),
            device=flex.device, compute_dtype=flex.dtype)
        inj_final = measure_inj(flex, branch, theta_fin, probe_ids)
        inj_final = {int(k): float(v) for k, v in sorted(inj_final.items())}
        if inj_cap and max(inj_final.values()) > inj_cap:
            V, _cap_s, inj_final, _ = apply_inj_cap(
                flex, branch, art, K, V, bl, probe_ids, cap=inj_cap,
                v_per_depth=False)
            trace_note = f", then --inj_cap {inj_cap} scaled V by {_cap_s:.6f}"
        else:
            trace_note = ""
        branch.remove()
        trace = [{"note": "fit mode: no scale calibration, the least squares sets "
                          "||V||" + trace_note, "inj_cap": inj_cap}]
        return _finish(art, K, V, bl, out_path, base_init, depths, r, d_s, n_tok,
                       skill_path, retained, spec, alpha, inj_target, equalize,
                       trace, inj_final, g_want, clipped, calib_task,
                       int(probe_ids.shape[0]), entropy_effective_rank,
                       mode=mode, fit=dict(task=fit_task, items=used, rows=rows,
                                           passes=len(resid_trace),
                                           rel_residual=resid_trace[-1],
                                           residual_trace=resid_trace,
                                           suffix_cap=suffix_cap, ridge=ridge_used,
                                           v_cap=v_cap, v_target=v_target))


    branch = SkillBranch(flex, depths)

    def measure(alpha_, bl_):
        trial = KVSkillArtifact(
            keys=art.keys, values=art.values, cn_a=art.cn_a, cn_b=art.cn_b,
            cn_k=K, cn_v=(U * (alpha_ * lam).unsqueeze(0)).float().contiguous(),
            cn_w=art.cn_w, cn_bl=torch.tensor(bl_, dtype=art.cn_bl.dtype),
            meta=dict(art.meta))
        theta = SkillTheta(trial, device=flex.device, compute_dtype=flex.dtype)
        m = measure_inj(flex, branch, theta, probe_ids)
        if not m:
            raise RuntimeError("the injection probe returned nothing — no hook fired")
        return {int(k): float(v) for k, v in sorted(m.items())}

    bl = [float(x) for x in art.cn_bl.tolist()]
    g_want = {li: torch.sigmoid(torch.tensor(bl[i])).item()
              for i, li in enumerate(depths)}
    alpha, clipped, trace = alpha0, [], []
    for _ in range(max(1, calib_iters)):
        ratios = measure(alpha, bl)
        trace.append({str(k): round(v, 6) for k, v in ratios.items()})
        hi = max(ratios.values())
        if hi <= 0:
            raise RuntimeError(f"measured injection ratios are degenerate: {ratios}")
        if equalize:
            clipped = []
            for i, li in enumerate(depths):
                g = g_want[li] * inj_target / max(ratios[li], 1e-12)
                gc = min(max(g, g_lo), g_hi)
                if abs(gc - g) > 1e-9:
                    clipped.append(li)
                g_want[li], bl[i] = gc, _logit(gc)
            done = all(abs(v - inj_target) <= 0.02 * inj_target for v in ratios.values())
        else:
            alpha *= inj_target / hi
            done = abs(hi - inj_target) <= 0.02 * inj_target
        if done:
            break

    V = (U * (alpha * lam).unsqueeze(0)).float().contiguous()
    inj_final = measure(alpha, bl)
    branch.remove()
    return _finish(art, K, V, bl, out_path, base_init, depths, r, d_s, n_tok,
                   skill_path, retained, spec, alpha, inj_target, equalize,
                   trace, inj_final, g_want, clipped, calib_task,
                   int(probe_ids.shape[0]), entropy_effective_rank, mode=mode,
                   fit=None, g_lo=g_lo, g_hi=g_hi)


def _finish(art, K, V, bl, out_path, base_init, depths, r, d_s, n_tok, skill_path,
            retained, spec, alpha, inj_target, equalize, trace, inj_final, g_want,
            clipped, calib_task, calib_prompts, entropy_effective_rank, *,
            mode, fit, g_lo=0.02, g_hi=0.9, b_override=None, v_per_depth=False,
            g2_hi: float = 0.30):
    from kvskill.artifact import KVSkillArtifact

    def _slot_stats(v2):
        rf, _ = entropy_effective_rank(torch.linalg.svdvals(v2.double()))
        vn = F.normalize(v2, dim=0)
        cs = vn.T @ vn
        return float(rf), float(cs[~torch.eye(r, dtype=torch.bool)].abs().mean())

    if v_per_depth:
        pairs = [_slot_stats(V[i]) for i in range(V.shape[0])]
        reff_v = sum(p[0] for p in pairs) / len(pairs)
        off = sum(p[1] for p in pairs) / len(pairs)
        per_depth_v = dict(
            v_fro=[round(float(V[i].norm()), 6) for i in range(V.shape[0])],
            v_reff=[round(p[0], 4) for p in pairs],
            v_mean_abs_cos=[round(p[1], 6) for p in pairs])
    else:
        reff_v, off = _slot_stats(V)
        per_depth_v = None
    weak = [li for li, v in inj_final.items() if v < 0.01]
    hot = {li: v for li, v in inj_final.items() if v > g2_hi}
    if hot:
        scale = g2_hi / max(inj_final.values())
        raise ValueError(
            f"seed_init: injection ratio ‖delta‖/‖h‖ is ABOVE the G2 band ceiling "
            f"{g2_hi} at depth(s) {hot} (full profile {inj_final}). Writing this "
            f"artifact would hand RL a start that cannot generate — refusing.\n"
            f"  The branch is exactly LINEAR in V, so scaling V by {scale:.4f} puts "
            f"the strongest depth on {g2_hi}: pass --inj_cap {g2_hi} (or a lower "
            f"target) to do that automatically.\n"
            f"  On a backbone whose read code is degenerate (gpt-oss: massive "
            f"activations make every token's query nearly parallel, so C = sum c c^T "
            f"is near rank-1 and the closed form answers with ‖V‖ ~ 1e3), scaling "
            f"alone leaves ‖V‖ large: the gate vector w trains from 0 at its normal "
            f"rate and re-amplifies the injection within ~30 steps. Check cond(C) "
            f"before trusting a scaled artifact on such a backbone.")
    stats = dict(
        mode=mode, seed_skill=skill_path, seed_tokens=n_tok, slots=r, d_s=d_s,
        retained_energy=retained,
        spectrum_top8=[round(float(x), 6) for x in spec[:8]],
        alpha=(None if alpha is None else float(alpha)),
        inj_target=inj_target, equalize=equalize,
        calib_passes=len(trace), calib_trace=trace, fit=fit,
        inj_final={str(k): round(v, 6) for k, v in inj_final.items()},
        gate_g={str(k): round(float(v), 6) for k, v in g_want.items()},
        bl=[round(float(x), 6) for x in bl],
        gate_clipped_depths=clipped, below_g2_floor=weak,
        v_fro=float(V.norm()), v_reff=float(reff_v), v_mean_abs_cos=off,
        v_per_depth=bool(v_per_depth), per_depth_v=per_depth_v,
        b_refit=b_override is not None,
        calib_task=calib_task, calib_prompts=calib_prompts,
    )
    extra_meta = {"cn_v_per_depth": True} if v_per_depth else {}
    out = KVSkillArtifact(
        keys=art.keys, values=art.values,
        cn_a=art.cn_a, cn_b=(art.cn_b if b_override is None else b_override),
        cn_k=K, cn_v=V,
        cn_w=art.cn_w, cn_bl=torch.tensor(bl, dtype=art.cn_bl.dtype),
        meta=dict(art.meta, stage="KV-Skill-init-seed", cn_v_init=f"seed-{mode}",
                  cn_v_fro=float(V.norm()), seed_init=stats, base_init=base_init,
                  **extra_meta),
    )
    out.validate()
    out.save(out_path)
    print(f"[seed_init] {out_path}\n  {json.dumps(stats, indent=2)}", flush=True)
    if clipped:
        print(f"[seed_init] WARNING depths {clipped} could not reach inj_target "
              f"{inj_target} within the gate range [{g_lo}, {g_hi}] — their ratio "
              f"will sit off target; check G2 in kvskill.gates", flush=True)
    if weak:
        print(f"[seed_init] NOTE depths {weak} land under the advisory G2 floor 0.01; "
              f"in fit mode the least squares — not a target — sets the magnitude, so "
              f"a small ratio means the text's own effect at that depth is small.",
              flush=True)
    if fit and fit["rel_residual"] > 0.9:
        print(f"[seed_init] rel_residual {fit['rel_residual']:.4f} > 0.9 — the "
              f"reachable set {{B V c(h)}} captures almost none of what the text does. "
              f"The seeded theta0 will NOT reach parity with the text-in-context "
              f"column; do not spend a 300-step RL run on this cell before deciding "
              f"what that means.", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print_seed", metavar="TASK", default=None,
                    help="print '<kind>\t<abs path>' for TASK's seeded start and exit")
    ap.add_argument("--base_init", required=False,
                    help="V=0 KV-Skill artifact: supplies A/B/w, depths, d_s, r")
    ap.add_argument("--skill", required=False,
                    help="the SEED text (skills/initial.md), not SkillOpt's product")
    ap.add_argument("--out", required=False)
    ap.add_argument("--model", default=None, help="asserted against the artifact")
    ap.add_argument("--max_tokens", type=int, default=0,
                    help="cap the prefill length (0 = whole skill); kvskill-registration uses 512")
    ap.add_argument("--inj_target", type=float, default=0.10,
                    help="target ||delta||/||h|| for the STRONGEST depth (the derived "
                         "profile decays with depth); G2 band is [0.01, 0.30]")
    ap.add_argument("--equalize", action="store_true",
                    help="flatten every depth onto --inj_target using b_l instead of "
                         "keeping the derived profile (b_l then differs from base_init)")
    ap.add_argument("--calib_task", default=None,
                    help="single-turn task whose val prompts calibrate the scale; "
                         "falls back to the skill text when absent/unregistered")
    ap.add_argument("--mode", default="fit", choices=["fit", "derive"],
                    help="fit (default) = derived K + V solved to match the text's own "
                         "Delta-h through B; derive = kvskill-registration's slots verbatim with "
                         "a hand-set scale (the ablation arm)")
    ap.add_argument("--fit_task", default=None,
                    help="mode=fit: benchmark whose TRAIN prompts carry the two-pass "
                         "measurement (defaults to --calib_task)")
    ap.add_argument("--refine", type=int, default=1,
                    help="mode=fit: fixed-point passes (each re-measures the shift that "
                         "is still missing with the current theta active)")
    ap.add_argument("--fit_items", type=int, default=64)
    ap.add_argument("--fit_prompts_jsonl", default="",
                    help="agentic-only (E3): a glob for recorded training rollouts,\n"
                         "e.g. runs/agentic_vllm/alf/<run>/traj_step*.jsonl.\n"
                         "When given, bypasses the single-turn TASKS registry and runs "
                         "the two-pass forward on the recorded real prompts.")
    ap.add_argument("--suffix_cap", type=int, default=128)
    ap.add_argument("--max_teacher_prompt", type=int, default=8192)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--v_target", type=float, default=0.0,
                    help="fit mode: pure-rescale ||V||_F (Frobenius norm of V) to this "
                         "target (direction unchanged, element-wise). Take "
                         "c*steps*lr*sqrt(d_s*r), c~0.35 = a safety margin on the AdamW "
                         "displacement budget. 0 = off. Takes priority over --v_cap when "
                         "both are set.")
    ap.add_argument("--v_cap", type=float, default=0.0,
                    help="fit mode: an upper bound on ||V||_F; if exceeded, re-solve with "
                         "ridge x10 repeatedly until it falls within bounds (the normal "
                         "equations are collected only once; re-solving is pure CPU). "
                         "0 = off (default, bit-for-bit unchanged).")
    ap.add_argument("--allow_product", action="store_true",
                    help="allow SkillOpt's OPTIMIZED skill as the start "
                         "(upper-bound probe only; default refuses)")
    ap.add_argument("--solve", default="v", choices=["v", "w"],
                    help="mode=fit: 'v' (default, unchanged) searches only inside "
                         "range(B); 'w' solves the UNCONSTRAINED write and factors it "
                         "back into (B, V) exactly — measured x8 on the fit objective, "
                         "and it REPLACES B (no longer bitwise the base_init's)")
    ap.add_argument("--inj_cap", type=float, default=0.0,
                    help="mode=fit: after the solve, scale V so the STRONGEST depth's "
                         "injection ratio lands on this value (0 = off). The branch is "
                         "linear in V so the landing is exact (fixed point, 2-3 passes "
                         "because deeper hooks read a stream shallower ones edited). "
                         "Needed on backbones whose read code is degenerate — gpt-oss "
                         "solved to inj 0.474 (‖V‖ 2854) and could not generate.")
    ap.add_argument("--v_per_depth", action="store_true",
                    help="mode=fit: solve one V per injection depth (S2, measured "
                         "x1.58); addressing K stays shared")
    ap.add_argument("--calib_iters", type=int, default=6,
                    help="mode=derive: fixed-point passes for the scale / gate calibration")
    ap.add_argument("--n_probe", type=int, default=4)
    ap.add_argument("--probe_len", type=int, default=512)
    a = ap.parse_args()
    if a.print_seed:
        path, kind = resolve_seed(a.print_seed)
        import os, sys
        if not os.path.isfile(path):
            sys.exit(f"seed text for {a.print_seed!r} not found: {path}")
        print(f"{kind}\t{path}")
        return
    for req in ("base_init", "skill", "out"):
        if getattr(a, req) is None:
            ap.error(f"--{req} is required (unless --print_seed)")
    build_seeded(a.base_init, a.skill, a.out, model_name=a.model,
                 max_tokens=a.max_tokens, inj_target=a.inj_target,
                 calib_task=a.calib_task, n_probe=a.n_probe, probe_len=a.probe_len,
                 equalize=a.equalize, calib_iters=a.calib_iters, mode=a.mode,
                 allow_product=a.allow_product,
                 fit_task=(a.fit_task or a.calib_task), refine=a.refine,
                 fit_items=a.fit_items, suffix_cap=a.suffix_cap,
                 fit_prompts_jsonl=a.fit_prompts_jsonl,
                 max_teacher_prompt=a.max_teacher_prompt, ridge=a.ridge,
                 v_cap=a.v_cap, v_target=a.v_target,
                 solve=a.solve, v_per_depth=a.v_per_depth, inj_cap=a.inj_cap)


if __name__ == "__main__":
    main()
