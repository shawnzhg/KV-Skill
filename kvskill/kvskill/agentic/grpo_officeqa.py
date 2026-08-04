"""Agentic GRPO trainer for the OfficeQA KV-skill: collects G rollouts/item via."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import torch

import kvskill
from kvskill.artifact import KVSkillArtifact
from kvskill.hf.cache import build_learner_cache
from kvskill.hf.batching import _pad_batch, _logprobs_from_hidden
from kvskill.rl.losses import (
    effective_rank,
    grpo_clip_loss,
    group_advantages,
    k3_kl,
    s0_effective_rank,
    s0_head_grad_clip_,
)


ROOT = os.environ.get("KVSKILL_ROOT", str(Path(__file__).resolve().parent.parent.parent))


@dataclass
class AgenticConfig:
    artifact_path: str = ""
    ref_artifact: str = ""

    out_dir: str = ""
    model_name: str = "Qwen/Qwen3.5-4B"


    split_dir: str = f"{ROOT}/data/officeqa_split"
    docs_dir: str = f"{ROOT}/data/officeqa_docs_official"
    eval_python: str = f"{ROOT}/envs/eval/bin/python"
    skillopt_path: str = f"{ROOT}/third_party/SkillOpt"
    kvskill_path: str = f"{ROOT}/code/kvskill"


    steps: int = 200
    prompts_per_step: int = 4
    group_size: int = 6
    max_tool_turns: int = 24
    max_new_tokens: int = 1024

    max_prompt_tokens: int = 32768
    temperature: float = 1.0

    collect_parallel: int = 24


    lr: float = 1e-3
    keys_lr_scale: float = 0.1
    s0_lr_scale: float = 0.3
    delta_rank: int = 0
    delta_lr_scale: float = 0.1
    op_gb_lr: float = 1e-3
    eps_low: float = 0.2
    eps_high: float = 0.28
    beta_kl: float = 0.01
    beta_ent: float = 0.02
    row_clip: float = 1.0
    s0_clip: float = 1.0
    learner_micro_seqs: int = 1


    credit_mode: str = "terminal"


    gamma: float = 1.0

    action_mask: bool = False

    w_think: float = 0.0
    w_plan: float = 0.3

    hier_norm: bool = False


    audit_behavior_ratio: bool = False


    flat_turn_weight: bool = False
    turn_tool_penalty: float = 0.0
    turn_tool_penalty_cap: float = 0.5
    use_behavior_ratio: bool = False


    beh_ratio_cmax: float = 10.0
    max_train_seq_len: int = 0


    replay_path: str = ""


    replay_serialization: str = "action_only"


    lambda_replay: float = 0.0

    replay_batch_actions: int = 8

    replay_warmup_steps: int = 0

    replay_min_em: float = 1.0
    replay_max_seq_len: int = 0
    replay_anchor_frac: float = 0.0


    replay_anchor_max_turns: int = 16


    replay_grad_diag_every: int = 1


    w_replay_tool: float = 1.0
    w_replay_final: float = 1.0
    w_replay_plan: float = 0.3

    w_replay_think: float = 0.0
    w_replay_obs: float = 1.0


    curriculum: bool = False


    curr_frontier_thresh: float = 0.5
    curr_low: float = 0.05
    curr_high: float = 0.95
    curr_mix: str = "0.8,0.1,0.1"


    curr_state: str = ""


    eval_every: int = 20
    eval_split: str = "val"
    eval_limit: int = 24
    eval_max_new_tokens: int = 16384
    eval_temperature: float = 0.7
    vllm_url: str = ""


    skill_file: str = ""
    eval_parallel: int = 24
    save_every: int = 10
    resume: bool = False
    seed: int = 42
    grad_checkpoint: bool = False


    smoke: bool = False
    synthetic_reward: bool = False


    def __post_init__(self):
        if self.smoke:
            self.steps = 3
            self.prompts_per_step = 2
            self.group_size = 4
            self.max_tool_turns = 4
            self.max_new_tokens = 384
            self.eval_every = 3
            self.eval_limit = 4
            self.eval_parallel = 4
            self.eval_max_new_tokens = 768
            self.collect_parallel = 4
            self.synthetic_reward = True


            self.beta_ent = 0.0
            self.max_train_seq_len = 4096


def _turn_position_advantages(rolls, r_used, gamma, meta):
    from kvskill.agentic.credit import turn_returns
    Gs = []
    pen_w = float(meta.get("_turn_tool_penalty", 0.0))
    pen_cap = float(meta.get("_turn_tool_penalty_cap", 0.0))
    for (u, _a_ep, ts) in rolls:
        rew = [0.0] * len(ts)
        if pen_w > 0.0:
            spent = 0.0
            for i, (t, _m, _n) in enumerate(ts):
                if t.get("tool_ok") is False and spent < pen_cap:
                    d = min(pen_w, pen_cap - spent)
                    rew[i] -= d
                    spent += d
            meta["turn_penalty_total"] = meta.get("turn_penalty_total", 0.0) + spent
        if ts:
            rew[-1] += float(r_used[id(u)])
        Gs.append(turn_returns(rew, gamma))
    out = {}
    maxT = max((len(g) for g in Gs), default=0)
    for k in range(1, maxT + 1):
        idxs = [i for i, g in enumerate(Gs) if len(g) >= k]
        keep, a = False, None
        if len(idxs) >= 2:
            vals = torch.tensor([Gs[i][-k] for i in idxs], dtype=torch.float32)
            a, keep = group_advantages(vals)
        for n_, i in enumerate(idxs):
            t_idx = len(Gs[i]) - k
            if keep:
                out[(i, t_idx)] = float(a[n_].item())
            else:
                out[(i, t_idx)] = rolls[i][1]
                meta["adv_fallback_turns"] += 1
    return out


def build_training_turns(units, r_used, cfg, *, tokenizer=None):
    from kvskill.agentic.credit import (ACTION_W_DEFAULT, action_weights,
                                        hierarchical_token_weights)
    from kvskill.agentic.curriculum import degenerate_kind
    action_mask = bool(getattr(cfg, "action_mask", False))
    hier = bool(getattr(cfg, "hier_norm", False))
    turn_credit = str(getattr(cfg, "credit_mode", "terminal")) == "turn"
    assert not action_mask or tokenizer is not None, \
        "--action_mask needs a tokenizer to resolve the </think>/<tool_call> ids"
    w_map = dict(ACTION_W_DEFAULT)
    w_map["think"] = float(getattr(cfg, "w_think", 0.0))
    w_map["plan"] = float(getattr(cfg, "w_plan", 0.3))

    by_ep = {}
    for u in units:
        by_ep.setdefault(u["episode_id"], []).append(u)

    meta = {"n_groups": len(by_ep), "n_groups_kept": 0, "n_skipped_long": 0,
            "zero_action_turns": 0, "adv_fallback_turns": 0,
            "_turn_tool_penalty": float(getattr(cfg, "turn_tool_penalty", 0.0)),
            "_turn_tool_penalty_cap": float(getattr(cfg, "turn_tool_penalty_cap", 0.0)),
            "turn_penalty_total": 0.0,
            "act_frac_sum": 0.0, "act_frac_n": 0,
            "degenerate_groups": 0, "all_zero_groups": 0, "all_one_groups": 0}


    groups = []
    for _ep, group in by_ep.items():
        r = torch.tensor([r_used[id(u)] for u in group], dtype=torch.float32)
        adv, keep = group_advantages(r)
        if not keep:
            meta["degenerate_groups"] += 1
            k = degenerate_kind(r.tolist())
            if k in ("zero", "one"):
                meta[f"all_{k}_groups"] += 1
            continue
        meta["n_groups_kept"] += 1
        rolls = []
        for j, u in enumerate(group):
            ts = []
            for t in u["turns"]:
                if t.get("fallback") or not t["response_token_ids"]:
                    continue
                if cfg.max_train_seq_len and (
                        t["n_prompt"] + t["n_resp"]) > cfg.max_train_seq_len:
                    meta["n_skipped_long"] += 1
                    continue
                resp = t["response_token_ids"]
                mask, n_act = None, len(resp)
                if tokenizer is not None:
                    try:
                        m = action_weights(resp, tokenizer, w_map)
                    except Exception:
                        m = None
                    if m is not None:
                        n_pos = int((m > 0).sum().item())
                        meta["act_frac_sum"] += n_pos / max(1, len(resp))
                        meta["act_frac_n"] += 1
                        if n_pos == 0:
                            meta["zero_action_turns"] += 1
                        if action_mask:
                            if n_pos == 0:
                                continue
                            mask, n_act = m, n_pos
                ts.append((t, mask, n_act))
            rolls.append((u, float(adv[j].item()), ts))
        groups.append(rolls)


    turns_p, turns_r, turns_adv, turns_beh = [], [], [], []
    turn_masks, per_roll_T, per_roll_counts, gs = [], [], [], []
    for rolls in groups:
        pos_adv = (_turn_position_advantages(rolls, r_used, float(getattr(cfg, "gamma", 1.0)),
                                             meta) if turn_credit else None)
        n_contrib = sum(1 for (_, _, ts) in rolls if ts)
        if n_contrib == 0:
            continue
        gs.append(n_contrib)
        for i_r, (_u, a_ep, ts) in enumerate(rolls):
            if not ts:
                continue
            per_roll_T.append(len(ts))
            per_roll_counts.append([n for (_, _, n) in ts])
            for i_t, (t, mask, _n_act) in enumerate(ts):
                turns_p.append(t["prompt_token_ids"])
                turns_r.append(t["response_token_ids"])
                turns_adv.append(pos_adv[(i_r, i_t)] if turn_credit else a_ep)
                turn_masks.append(mask)
                turns_beh.append(t.get("behavior_logprobs"))


    n_seqs = len(turns_p)
    turns_w = None
    if not hier and not action_mask and n_seqs and not getattr(cfg, "flat_turn_weight", False):

        n_roll = len(per_roll_T)
        flat, k = [], 0
        for T_r in per_roll_T:
            for _ in range(T_r):
                flat.append(1.0 / (T_r * n_roll))
                k += 1
        assert k == n_seqs, "uniform-per-rollout weights misaligned with emitted turns"
        turns_w = [torch.full((len(turns_r[j]),), flat[j] / max(1, len(turns_r[j])))
                   for j in range(n_seqs)]
    if hier and n_seqs:
        flat = [w for roll in hierarchical_token_weights(len(gs), gs, per_roll_T,
                                                         per_roll_counts) for w in roll]
        assert len(flat) == n_seqs, "hierarchical weights misaligned with emitted turns"
        turns_w = [(turn_masks[k] * flat[k]) if turn_masks[k] is not None
                   else torch.full((len(turns_r[k]),), flat[k]) for k in range(n_seqs)]
    elif action_mask and n_seqs:
        turns_w = [turn_masks[k] * (1.0 / (len(turns_r[k]) * n_seqs))
                   if turn_masks[k] is not None
                   else torch.full((len(turns_r[k]),), 1.0 / (len(turns_r[k]) * n_seqs))
                   for k in range(n_seqs)]
    meta["per_roll_T"] = list(per_roll_T)
    return turns_p, turns_r, turns_adv, turns_w, turns_beh, meta


class OfficeqaAgenticTrainer:
    def __init__(self, cfg: AgenticConfig):
        assert cfg.credit_mode in ("terminal", "turn"), \
            f"--credit_mode must be 'terminal' or 'turn', got {cfg.credit_mode!r}"


        assert not ((cfg.use_behavior_ratio or cfg.audit_behavior_ratio)
                    and abs(cfg.temperature - 1.0) > 1e-9), \
            ("--use_behavior_ratio requires collect --temperature 1.0 (op_server "
             f"returns raw_logprobs); got {cfg.temperature}")
        assert cfg.lambda_replay == 0.0 or cfg.replay_path, \
            "--lambda_replay > 0 needs --replay_path (a verified trajectory JSONL)"
        assert cfg.replay_warmup_steps == 0 or cfg.replay_path, \
            "--replay_warmup_steps > 0 needs --replay_path"
        self.cfg = cfg
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        torch.manual_seed(cfg.seed)
        import random
        self.rng = random.Random(cfg.seed)


        art0 = KVSkillArtifact.load(cfg.artifact_path)
        self.is_kvskill = bool(art0.meta.get("is_kvskill"))
        if not self.is_kvskill:
            raise RuntimeError(
                "Only KV-Skill artifacts are supported. "
                f"artifact_path={cfg.artifact_path!r} does not have meta.is_kvskill set "
                f"(meta.operator={art0.meta.get('operator')!r}, "
                f"meta.op_gdn={art0.meta.get('op_gdn')!r}). "
                "Use kvskill.init_theta to generate a KV-Skill artifact.")
        if self.is_kvskill:
            from kvskill.dims import FlexAuto
            from kvskill.operator import SkillBranch, SkillTheta
            from kvskill.ref_anchor import resolve_ref_artifact
            bm = art0.meta.get("base_model")
            assert bm == cfg.model_name, (
                f"KV-Skill artifact base_model {bm!r} != --model_name "
                f"{cfg.model_name!r}: the artifact was built for a different "
                f"backbone. The launcher likely omitted --model_name (it defaults "
                f"to Qwen/Qwen3.5-4B). Refusing to load a mismatched base.")
            self.flex = FlexAuto(cfg.model_name)
            self.tokenizer = self.flex.tokenizer
            self.theta = SkillTheta(art0, device="cuda",
                                        compute_dtype=self.flex.dtype, seed=cfg.seed)
            self.theta.gb_lr = cfg.op_gb_lr
            ref_art = resolve_ref_artifact(
                art0, cfg.ref_artifact, cfg.model_name,
                start_path=cfg.artifact_path)
            self.ref = SkillTheta(ref_art, device="cuda",
                                      compute_dtype=self.flex.dtype,
                                      seed=cfg.seed).freeze_()
            self.op_branch = SkillBranch(self.flex, self.theta.depths)
            if cfg.grad_checkpoint:

                self.flex.text_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            print(f"[agentic] KV-SKILL mode: depths={self.theta.depths} "
                  f"d_s={self.theta.d_s} r={self.theta.r} trainable="
                  f"{self.theta.num_trainable()/1e6:.2f}M "
                  f"grad_ckpt={cfg.grad_checkpoint}", flush=True)

        lr_eff = cfg.lr * (cfg.delta_lr_scale if (not self.is_kvskill
                                                  and self.op_branch is not None
                                                  and cfg.delta_rank > 0) else 1.0)
        self.opt = torch.optim.AdamW(
            self.theta.param_groups(lr_eff, cfg.keys_lr_scale, cfg.s0_lr_scale),
            weight_decay=0.0)

        from kvskill.chat import stop_token_ids
        self.eos_ids = stop_token_ids(self.tokenizer,
                                      getattr(self.flex.model, "generation_config", None))
        self.pad_id = (self.tokenizer.pad_token_id
                       if self.tokenizer.pad_token_id is not None else next(iter(self.eos_ids)))


        if self.is_kvskill:
            self.V0 = self.theta.V.detach().float().cpu().clone()
        else:
            self.mid_lin = len(self.theta.s0) // 2
            self.mid_full = len(self.theta.v_master) // 2
            self.s0_0 = self.theta.s0[self.mid_lin].detach().float().cpu().clone()
            self.v0 = self.theta.v_master[self.mid_full].detach().cpu().clone()
            if self.op_branch is not None:
                self.w0_mid = self.theta.op_w_eff(self.mid_full).detach().float().cpu().clone()


        self.train_items = self._load_split("train")
        print(f"[agentic] train items={len(self.train_items)} "
              f"({cfg.eval_split} eval limit={cfg.eval_limit})", flush=True)


        self.curr = self._build_curriculum()


        self.replay, self.replay_anchor = self._build_replay()


        self._resume = None
        if cfg.resume:
            from kvskill.agentic.resume_util import load_resume
            self._resume = load_resume(self.out, opt=self.opt, theta=self.theta,
                                       rng=self.rng)
            if self._resume is not None:
                print(f"[resume] restored state after step {self._resume[0]} "
                      f"(best={self._resume[1]:.4f})", flush=True)


        self.gen_lock = threading.Lock()
        if not cfg.vllm_url:
            raise ValueError("--vllm_url is required; start the rollout server "
                             "per RUN.md Part II Stage 3 / section 7")
        from kvskill.agentic.vllm_rollout import VllmRolloutClient
        self.vllm_client = VllmRolloutClient(cfg.vllm_url, self.out)
        self.vllm_client.wait_healthy()
        self.base_url = self.vllm_client.base_url
        v = self.vllm_client.sync(self.theta)
        print(f"[agentic] external vLLM op_server at {self.base_url} (θ v{v})",
              flush=True)

        self.metrics_f = open(self.out / "metrics.jsonl", "a")
        self.best_val = -1.0


    def _load_split(self, split):
        p = Path(self.cfg.split_dir) / split / "items.json"
        return json.loads(p.read_text())

    def _build_curriculum(self):
        cfg = self.cfg
        if not cfg.curriculum:
            return None
        from kvskill.agentic.curriculum import LearnableFrontier
        c = LearnableFrontier.from_cfg(cfg, [it["id"] for it in self.train_items],
                                       rng=self.rng, out_dir=self.out)
        if cfg.resume:
            c.load()
        elif c.state_path is not None and Path(c.state_path).exists():
            print(f"[curriculum] {c.state_path} exists but --resume was not "
                  f"given: starting cold and overwriting it", flush=True)
        print(f"[curriculum] ON items={len(c.ids)} G={c.G} "
              f"thresh={c.thresh} low={c.low} high={c.high} mix={c.mix} "
              f"state={c.state_path}", flush=True)
        return c

    def _build_replay(self):
        cfg = self.cfg
        import random
        self.replay_rng = random.Random(cfg.seed + 1)
        if not cfg.replay_path:
            return None, None
        from kvskill.agentic.replay import ReplayCorpus
        w = {"tool": cfg.w_replay_tool, "final": cfg.w_replay_final,
             "plan": cfg.w_replay_plan, "think": cfg.w_replay_think,
             "obs": cfg.w_replay_obs}
        corpus = ReplayCorpus.from_jsonl(
            [p for p in cfg.replay_path.split(",") if p.strip()],
            min_em=cfg.replay_min_em, serialization=cfg.replay_serialization,
            tokenizer=self.tokenizer, w_map=w,
            max_seq_len=cfg.replay_max_seq_len or cfg.max_train_seq_len)
        print(corpus.report(), flush=True)
        train, anchor = corpus.split_anchor(cfg.replay_anchor_frac, seed=cfg.seed,
                                            max_turns=cfg.replay_anchor_max_turns)
        (self.out / "replay_corpus.json").write_text(
            json.dumps(corpus.summary(), indent=2))
        if cfg.replay_serialization == "masked_cot_prefix":
            print("[replay] masked_cot_prefix is a train-inference LEAKAGE "
                  "DIAGNOSTIC: the oracle chain of thought stays in every action "
                  "prefix, so a win here must NOT be reported as a method result.",
                  flush=True)
        if cfg.replay_serialization == "with_observation":
            print("[replay] with_observation is the NEGATIVE CONTROL: weighting "
                  "tool-observation tokens is not a valid training signal.", flush=True)
        if anchor is not None:
            print(f"[replay] D_anchor held out: turns={len(anchor)} "
                  f"actions={anchor.n_actions} (never sampled for gradient; "
                  f"action-NLL reported each eval)", flush=True)
        print(f"[replay] λ_replay={cfg.lambda_replay} actions/step="
              f"{cfg.replay_batch_actions} warmup={cfg.replay_warmup_steps} "
              f"ω(tool/final/plan/think)={cfg.w_replay_tool}/{cfg.w_replay_final}/"
              f"{cfg.w_replay_plan}/{cfg.w_replay_think}", flush=True)
        return train, anchor


    def _collector_env(self):
        e = dict(os.environ)
        e["PYTHONPATH"] = f"{self.cfg.kvskill_path}:{self.cfg.skillopt_path}"
        e["HF_HUB_OFFLINE"] = "1"
        e.setdefault("HF_HOME", f"{ROOT}/hf_home")
        return e

    def _run_collector(self, args, tag):
        cmd = [self.cfg.eval_python, "-m", "kvskill.agentic.officeqa_collect"] + args
        print(f"[agentic] spawn collector[{tag}]: {' '.join(str(c) for c in cmd)}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, env=self._collector_env())
        print(f"[agentic] collector[{tag}] rc={r.returncode} in {time.time()-t0:.1f}s", flush=True)
        return r.returncode

    def _collect_train(self, step, items):
        items_json = self.out / f"items_step{step}.json"
        items_json.write_text(json.dumps(items))
        traj = self.out / f"traj_step{step}.jsonl"
        extra = (["--return_logprobs"]
                 if (self.cfg.use_behavior_ratio or self.cfg.audit_behavior_ratio)
                 else [])
        rc = self._run_collector(extra + [
            "--mode", "collect", "--base_url", self.base_url,
            "--items_json", str(items_json), "--docs_dir", self.cfg.docs_dir,
            "--group_size", str(self.cfg.group_size),
            "--temperature", str(self.cfg.temperature),
            "--max_tool_turns", str(self.cfg.max_tool_turns),

            "--max_new_tokens", str(self.cfg.eval_max_new_tokens),
            "--max_parallel", str(self.cfg.collect_parallel),
            "--out", str(traj),
        ], tag=f"train-s{step}")
        if rc != 0 or not traj.exists():
            return []
        return [json.loads(l) for l in traj.read_text().splitlines() if l.strip()]


    def _batched_logprobs(self, theta, prompts, responses, *, grad, want_entropy=False):
        if self.is_kvskill:

            from kvskill.runtime import batched_logprobs as cn_lp
            return cn_lp(self.flex, self.op_branch, theta, prompts, responses,
                         self.pad_id, grad=grad, want_entropy=want_entropy,
                         grad_checkpoint=self.cfg.grad_checkpoint)
        if self.op_branch is not None:
            self.op_branch.bind(theta)
        input_ids, rows, cols, targets = _pad_batch(prompts, responses, self.pad_id, "cuda")
        cache = build_learner_cache(
            self.flex.text_cfg, self.flex.dims,
            s0_params=theta.s0, conv0_bufs=theta.conv0,
            k_params=theta.k_mirror, v_params=theta.v_mirror,
            batch=len(prompts), device="cuda", compute_dtype=self.flex.dtype)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = self.flex.text_model(input_ids=input_ids, past_key_values=cache, use_cache=True)
            return _logprobs_from_hidden(out.last_hidden_state, rows, cols, targets,
                                         self.flex.lm_head, want_entropy=want_entropy)

    def _behavior_olds(self, olds, turns_beh, mb_r, mb_ix, beh):
        vals = []
        for j in range(len(mb_r)):
            lp = turns_beh[mb_ix[j]] if turns_beh else None
            if lp is None or len(lp) != len(mb_r[j]):
                return olds
            vals.append(torch.tensor(lp, dtype=torch.float32))
        b = torch.cat(vals).to(olds.device, olds.dtype)
        if not torch.isfinite(b).all():
            return olds
        with torch.no_grad():
            lw = (olds.float() - b.float())
            w = lw.exp()
            cw = w.clamp(max=self.cfg.beh_ratio_cmax)
            beh["n"] += cw.numel()
            beh["sum"] += float(cw.sum().item())
            beh["sq"] += float((cw * cw).sum().item())
            beh["max"] = max(beh["max"], float(w.max().item()) if w.numel() else 0.0)
            beh["clip"] += int((w > self.cfg.beh_ratio_cmax).sum().item())
            beh["turns"] += len(mb_r)
        return b

    def _micro(self, *lists):
        m = self.cfg.learner_micro_seqs
        for i in range(0, len(lists[0]), m):
            yield tuple(lst[i:i + m] for lst in lists)


    def _replay_active(self) -> bool:
        return (self.replay is not None and len(self.replay) > 0
                and self.cfg.lambda_replay > 0)

    def _opt_params(self):
        return [p for g in self.opt.param_groups for p in g["params"]]

    def _flat_grads(self) -> torch.Tensor:
        return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad.detach())
                          .reshape(-1).float() for p in self._opt_params()])

    def _set_grads(self, flat: torch.Tensor):
        off = 0
        for p in self._opt_params():
            n = p.numel()
            g = flat[off:off + n].view_as(p).to(p.dtype)
            p.grad = g.clone() if p.grad is None else p.grad.copy_(g)
            off += n
        assert off == flat.numel(), "flat gradient size != trainable parameter count"

    def _replay_nll_backward(self, turns, *, scale: float, grad: bool = True) -> dict:
        prompts, targets, weights = self.replay.make_batch(turns)
        tot, ntok, nact = 0.0, 0, sum(len(t.actions) for t in turns)
        lp_sum, lp_n = 0.0, 0
        for (mb_p, mb_t, mb_w) in self._micro(prompts, targets, weights):
            lp = self._batched_logprobs(self.theta, mb_p, mb_t, grad=grad)
            w = torch.cat(mb_w).to(lp.device, lp.dtype)
            loss = -(lp * w).sum()
            if grad:
                (loss * scale).backward()
                self.theta.accumulate_kv_grads()
            tot += float(loss.detach())
            with torch.no_grad():
                sel = w > 0
                lp_sum += float(lp.detach()[sel].sum()); lp_n += int(sel.sum())
            ntok += int(w.numel())
        return {"replay_loss": tot, "replay_nll_tok": -lp_sum / max(1, lp_n),
                "replay_turns": len(turns), "replay_actions": nact,
                "replay_target_tokens": ntok}

    def _replay_term(self, step: int) -> dict:
        cfg = self.cfg
        every = int(cfg.replay_grad_diag_every)
        diag = bool(every) and (step % every == 0)
        turns = self.replay.sample_batch(self.replay_rng, cfg.replay_batch_actions)
        if not turns:
            return {}
        if not diag:
            return self._replay_nll_backward(turns, scale=cfg.lambda_replay)

        g_pg = self._flat_grads()
        self.opt.zero_grad(set_to_none=True)
        out = self._replay_nll_backward(turns, scale=1.0)
        g_rp = self._flat_grads()
        npg, nrp = float(g_pg.norm()), float(g_rp.norm())
        out["g_replay_norm"] = nrp
        out["g_pg_norm"] = npg
        out["g_cos"] = (float(torch.dot(g_pg, g_rp)) / (npg * nrp)
                        if npg > 0 and nrp > 0 else 0.0)
        out["g_norm_ratio"] = nrp / npg if npg > 0 else float("inf")
        self._set_grads(g_pg + cfg.lambda_replay * g_rp)
        return out

    def _anchor_stats(self) -> dict:
        if self.replay_anchor is None or not len(self.replay_anchor):
            return {}
        s = self._replay_nll_backward(self.replay_anchor.turns, scale=0.0, grad=False)
        return {"anchor_nll": s["replay_nll_tok"], "anchor_loss": s["replay_loss"],
                "anchor_turns": s["replay_turns"], "anchor_actions": s["replay_actions"]}

    def _replay_only_update(self, *, scale: float) -> dict:
        cfg = self.cfg
        turns = self.replay.sample_batch(self.replay_rng, cfg.replay_batch_actions)
        if not turns:
            return {}
        self.opt.zero_grad(set_to_none=True)
        st = self._replay_nll_backward(turns, scale=scale)
        with self.gen_lock:
            if hasattr(self.theta, "clip_delta_grads_"):
                self.theta.clip_delta_grads_(cfg.row_clip, s0_max_norm=cfg.s0_clip)
            else:
                s0_head_grad_clip_(self.theta.s0, cfg.s0_clip)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.theta.sync_mirror_from_master()
            if getattr(self, "vllm_client", None) is not None:
                self.vllm_client.sync(self.theta)
        return st

    def replay_warmup(self):
        cfg = self.cfg
        if self.replay is None or cfg.replay_warmup_steps <= 0 or not len(self.replay):
            return
        print(f"[replay] warmup: {cfg.replay_warmup_steps} replay-only steps "
              f"({cfg.replay_batch_actions} actions/step) before any rollout",
              flush=True)
        for i in range(1, cfg.replay_warmup_steps + 1):
            st = self._replay_only_update(scale=1.0)
            if not st:
                break
            rec = dict(st, step=0, warmup_step=i, tag="replay_warmup")
            rec.update(self._collapse_stats())
            self._log(rec)
            print(f"[replay-warmup {i}/{cfg.replay_warmup_steps}] "
                  f"nll={st['replay_nll_tok']:.4f} actions={st['replay_actions']} "
                  f"turns={st['replay_turns']}", flush=True)

    def _sample_train_idxs(self, n_items):
        k = min(self.cfg.prompts_per_step, n_items)
        if self.curr is None:
            return self.rng.sample(range(n_items), k)
        return self.curr.sample_indices(k)

    def train_step(self, step):
        cfg = self.cfg
        idxs = self._sample_train_idxs(len(self.train_items))
        items = [self.train_items[i] for i in idxs]

        t0 = time.time()
        units = self._collect_train(step, items)
        t_roll = time.time() - t0
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        if not units:
            return {"step": step, "skipped": True, "reason": "collector_empty"}

        if self.curr is not None:
            self.curr.observe_units(units, id_key="episode_id", outcome_key="em")
            self.curr.save(step=step)

        em_all = [u["em"] for u in units]

        r_used = {id(u): (1.0 if self.rng.random() < 0.5 else 0.0) if cfg.synthetic_reward
                  else float(u["em"]) for u in units}
        (turns_p, turns_r, turns_adv, turns_w, turns_beh,
         meta) = build_training_turns(units, r_used, cfg, tokenizer=self.tokenizer)
        n_groups_kept = meta["n_groups_kept"]
        n_skipped_long = meta["n_skipped_long"]

        stats = {
            "step": step, "reward_mean": float(sum(em_all) / max(1, len(em_all))),
            "n_units": len(units), "em_units": int(sum(em_all)),
            "n_tool_calls": int(sum(u.get("n_tool_calls", 0) for u in units)),
            "groups_kept": n_groups_kept / max(1, meta["n_groups"]),
            "train_turns": len(turns_p),
            "skipped_long_turns": n_skipped_long,
            "resp_len": float(sum(len(r) for r in turns_r) / max(1, len(turns_r))),
            "t_rollout": t_roll,
            "credit_mode": cfg.credit_mode,
            "adv_fallback_turns": meta["adv_fallback_turns"],
            "zero_action_turns": meta["zero_action_turns"],
            "action_tok_frac": (meta["act_frac_sum"] / meta["act_frac_n"]
                                if meta["act_frac_n"] else 0.0),
            "degenerate_groups": meta["degenerate_groups"],
            "all_zero_groups": meta["all_zero_groups"],
            "all_one_groups": meta["all_one_groups"],
        }
        if self.curr is not None:
            stats.update(self.curr.step_stats())
        if not turns_p:
            stats["skipped"] = True
            stats["reason"] = ("all_turns_over_seqcap" if n_skipped_long
                               else "no_trainable_turns_or_all_degenerate")
            if self._replay_active():
                stats.update(self._replay_only_update(scale=cfg.lambda_replay))
                stats["replay_only_step"] = True
            stats.update(self._collapse_stats())
            return stats

        n_seqs = len(turns_p)
        use_kl = cfg.beta_kl > 0
        ref_lp = []
        if use_kl:
            for (mb_p, mb_r) in self._micro(turns_p, turns_r):
                lp = self._batched_logprobs(self.ref, mb_p, mb_r, grad=False)
                off = 0
                for r in mb_r:
                    ref_lp.append(lp[off:off + len(r)].detach()); off += len(r)

        self.opt.zero_grad(set_to_none=True)
        loss_stats, kl_sum, kl_n = {}, 0.0, 0
        beh = {"n": 0, "sum": 0.0, "sq": 0.0, "max": 0.0, "clip": 0, "turns": 0}
        t0 = time.time()
        for mb in self._micro(turns_p, turns_r,
                              ref_lp if use_kl else [None] * n_seqs,
                              list(range(n_seqs))):
            mb_p, mb_r, mb_ref, mb_ix = mb
            m = len(mb_p)
            if cfg.beta_ent > 0:
                new_lp, new_ent = self._batched_logprobs(self.theta, mb_p, mb_r, grad=True, want_entropy=True)
            else:
                new_lp = self._batched_logprobs(self.theta, mb_p, mb_r, grad=True)


            olds = new_lp.detach()
            if cfg.use_behavior_ratio:
                olds = self._behavior_olds(olds, turns_beh, mb_r, mb_ix, beh)
            elif cfg.audit_behavior_ratio:

                self._behavior_olds(olds, turns_beh, mb_r, mb_ix, beh)
            advs = torch.cat([torch.full((len(mb_r[j]),), turns_adv[mb_ix[j]]) for j in range(m)]).to("cuda")
            if turns_w is None:
                w = torch.cat([torch.full((len(mb_r[j]),), 1.0 / (len(mb_r[j]) * n_seqs)) for j in range(m)]).to("cuda")
            else:
                w = torch.cat([turns_w[mb_ix[j]] for j in range(m)]).to("cuda")

            loss, s = grpo_clip_loss(new_lp, olds, advs, w, cfg.eps_low, cfg.eps_high)
            if cfg.beta_ent > 0:
                loss = loss - cfg.beta_ent * (new_ent * w).sum()
                s["loss_entropy"] = float(new_ent.mean().item())
            if use_kl:
                refs = torch.cat([r for r in mb_ref]).to("cuda")
                kl = k3_kl(new_lp, refs)
                loss = loss + cfg.beta_kl * (kl * w).sum()
                kl_sum += float(kl.mean().item()) * len(kl); kl_n += len(kl)
            loss.backward()
            if step == 1 and mb_ix[0] == 0:
                stats["base_params_with_grad"] = sum(
                    1 for p in self.flex.model.parameters() if p.grad is not None)
            self.theta.accumulate_kv_grads()
            loss_stats = s

        if self._replay_active():
            stats.update(self._replay_term(step))


        with self.gen_lock:
            kv_row_max = 0.0
            s0_head_max = 0.0
            if hasattr(self.theta, "clip_delta_grads_"):
                kv_row_max = self.theta.clip_delta_grads_(cfg.row_clip,
                                                          s0_max_norm=cfg.s0_clip)
            else:
                for g in (self.theta.k_master + self.theta.v_master):
                    if g.grad is not None:
                        row = g.grad.norm(dim=-1, keepdim=True)
                        kv_row_max = max(kv_row_max, row.max().item())
                        g.grad.mul_((cfg.row_clip / (row + 1e-12)).clamp(max=1.0))
                s0_head_max = s0_head_grad_clip_(self.theta.s0, cfg.s0_clip)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.theta.sync_mirror_from_master()
            if getattr(self, "vllm_client", None) is not None:
                self.vllm_client.sync(self.theta)

        stats.update(loss_stats)
        stats.update(kl_ref=kl_sum / max(1, kl_n), kv_grad_row_max=kv_row_max,
                     s0_grad_head_max=s0_head_max, t_learn=time.time() - t0,
                     gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30)
        if beh["n"]:
            stats.update(beh_ratio_mean=beh["sum"] / beh["n"],
                         beh_ratio_max=beh["max"],
                         beh_ratio_clip_frac=beh["clip"] / beh["n"],
                         beh_ratio_ess=(beh["sum"] ** 2) / max(1e-12, beh["sq"]) / beh["n"],
                         beh_turns=beh["turns"])
        stats.update(self._collapse_stats())
        return stats


    def evaluate(self, split, limit, tag):
        cfg = self.cfg
        items = self._load_split(split)
        if limit and limit > 0:
            items = items[:limit]
        items_json = self.out / f"eval_items_{tag}.json"
        items_json.write_text(json.dumps(items))
        out_dir = self.out / f"eval_{tag}"
        args = [
            "--mode", "eval", "--base_url", self.base_url, "--model", cfg.model_name,
            "--items_json", str(items_json), "--docs_dir", cfg.docs_dir,
            "--temperature", str(cfg.eval_temperature),
            "--max_tool_turns", str(cfg.max_tool_turns),
            "--max_new_tokens", str(cfg.eval_max_new_tokens),
            "--max_parallel", str(cfg.eval_parallel),
            "--out", str(out_dir),
        ]
        if cfg.skill_file:
            args += ["--skill_file", cfg.skill_file]
        rc = self._run_collector(args, tag=f"eval-{tag}")
        summ = out_dir / "summary.json"
        if rc != 0 or not summ.exists():
            print(f"[agentic] eval[{tag}] FAILED (rc={rc})", flush=True)
            return 0.0
        return json.loads(summ.read_text())["em"]


    def _collapse_stats(self):
        if self.is_kvskill:
            v = self.theta.V.detach().float().cpu()
            return {"Vnorm": float(v.norm()),
                    "dV_norm": float((v - self.V0).norm()),
                    "cn_bl": [round(float(x), 4) for x in
                              self.theta.bl.detach().float().cpu()],
                    "cn_wg_norm": float(self.theta.wg.detach().norm())}
        ds0 = self.theta.s0[self.mid_lin].detach().float().cpu() - self.s0_0
        out = {"dS0_norm": float(ds0.norm()), "erank_dS0_mid": s0_effective_rank(ds0)}
        if self.op_branch is not None:
            w = self.theta.op_w_eff(self.mid_full).detach().float().cpu()
            dw = w - self.w0_mid
            out.update(dW_norm=float(dw.norm()),
                       erank_dW_mid=effective_rank(dw.reshape(-1, dw.shape[-1])),
                       op_spec_max=float(torch.linalg.matrix_norm(w, ord=2).max()),
                       op_gate_mean=float(torch.sigmoid(torch.cat(
                           [g.detach().float().cpu() for g in self.theta.gate])).mean()))
            return out
        dv = self.theta.v_master[self.mid_full].detach().cpu() - self.v0
        out.update(dKV_norm=float(dv.norm()),
                   erank_dV_mid=effective_rank(dv.flatten(0, 1)))
        return out

    def save(self, tag, step):
        art = self.theta.to_artifact(stage=f"rl-officeqa-{tag}", rl_step=step)
        art.save(self.out / f"artifact-{tag}")

    def _log(self, d):
        self.metrics_f.write(json.dumps(d) + "\n")
        self.metrics_f.flush()

    def run(self):
        cfg = self.cfg
        from kvskill.agentic.resume_util import save_resume
        if self._resume is not None:
            start = self._resume[0] + 1
            self.best_val = self._resume[1]
            print(f"[resume] continuing from step {start}/{cfg.steps} "
                  f"(best {cfg.eval_split}_em={self.best_val:.4f})", flush=True)
        else:
            start = 1
            v0 = self.evaluate(cfg.eval_split, cfg.eval_limit, "step0")
            print(f"[eval] step=0 {cfg.eval_split}_em={v0:.4f} (θ⁰ warm-start)", flush=True)
            rec0 = {"step": 0, "val_em": v0, "tag": "theta0"}
            rec0.update(self._anchor_stats())
            self._log(rec0)
            self.best_val = v0
            self.save("best", 0)
            self.replay_warmup()
        for step in range(start, cfg.steps + 1):
            stats = self.train_step(step)
            self._log(stats)
            print(f"[step {step}] " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in stats.items() if k != "step"), flush=True)
            if step % cfg.eval_every == 0:
                em = self.evaluate(cfg.eval_split, cfg.eval_limit, f"step{step}")
                rec = {"step": step, "val_em": em}
                rec.update(self._anchor_stats())
                self._log(rec)
                print(f"[eval] step={step} {cfg.eval_split}_em={em:.4f}"
                      + (f" anchor_nll={rec['anchor_nll']:.4f}"
                         if "anchor_nll" in rec else ""), flush=True)
                if em > self.best_val:
                    self.best_val = em
                    self.save("best", step)
            if step % cfg.save_every == 0:
                self.save("last", step)
                save_resume(self.out, step=step, opt=self.opt,
                            best_val=self.best_val, rng=self.rng)
        self.save("last", cfg.steps)
        print(f"[done] best {cfg.eval_split}_em={self.best_val:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    for f in AgenticConfig.__dataclass_fields__.values():
        if f.type in (bool, "bool"):
            ap.add_argument(f"--{f.name}", action="store_true")
        else:
            ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    a = ap.parse_args()
    cfg = AgenticConfig(**vars(a))
    assert cfg.artifact_path and cfg.out_dir, "--artifact_path and --out_dir required"
    OfficeqaAgenticTrainer(cfg).run()


if __name__ == "__main__":
    main()
