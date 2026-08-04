"""Agentic GRPO training for the ALFWorld KV-skill: learner and θ-server share."""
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


def _turn_position_advantages(group, r_used, gamma, ep_adv, meta):
    from kvskill.agentic.credit import turn_returns
    idx_map, Gs = [], []
    for j, u in enumerate(group):
        ts = [(ti, t) for ti, t in enumerate(u["turns"])
              if not t.get("fallback") and t["response_token_ids"]]
        rew = []
        for _, t in ts:
            v = t.get("env_reward")
            rew.append(float(v) if v is not None else 0.0)
        if rew:
            rew[-1] += float(r_used[id(u)])
        idx_map.append([ti for ti, _ in ts])
        Gs.append(turn_returns(rew, gamma))
    out = {}
    maxT = max((len(g) for g in Gs), default=0)
    for k in range(1, maxT + 1):
        js = [j for j, g in enumerate(Gs) if len(g) >= k]
        keep, a = False, None
        if len(js) >= 2:
            vals = torch.tensor([Gs[j][-k] for j in js], dtype=torch.float32)
            a, keep = group_advantages(vals)
        for n_, j in enumerate(js):
            local = len(Gs[j]) - k
            out[(j, idx_map[j][local])] = float(a[n_].item()) if keep else ep_adv[j]
            if not keep:
                meta["adv_fallback_turns"] += 1
    return out


def _anchor_state_advantages(group, r_used, gamma, ep_adv, meta, *,
                             illegal=0.1, omega=1.0):
    from collections import defaultdict

    from kvskill.agentic.credit import turn_returns
    idx_map, Gs, anchors = [], [], []
    for j, u in enumerate(group):
        ts = [(ti, t) for ti, t in enumerate(u["turns"])
              if not t.get("fallback") and t["response_token_ids"]]
        rew = []
        for _, t in ts:
            v = t.get("env_reward")
            r = float(v) if v is not None else 0.0
            if illegal and not t.get("action_valid", True):
                r -= float(illegal)
            rew.append(r)
        if rew:
            rew[-1] += float(r_used[id(u)])
        idx_map.append([ti for ti, _ in ts])
        anchors.append([t.get("anchor") for _, t in ts])
        Gs.append(turn_returns(rew, gamma))
    buckets = defaultdict(list)
    for j in range(len(group)):
        for li, a in enumerate(anchors[j]):
            if a:
                buckets[a].append((j, li))
    out = {}
    for a, members in buckets.items():
        done = False
        if len(members) >= 2:
            vals = torch.tensor([Gs[j][li] for j, li in members],
                                dtype=torch.float32)
            s_adv, keep = group_advantages(vals)
            if keep:
                meta["anchor_groups"] += 1
                for n_, (j, li) in enumerate(members):
                    out[(j, idx_map[j][li])] = (ep_adv[j]
                                                + omega * float(s_adv[n_]))
                done = True
        if not done:
            for j, li in members:
                out[(j, idx_map[j][li])] = ep_adv[j]
                meta["anchor_fallback_turns"] += 1
    for j in range(len(group)):
        for li, a in enumerate(anchors[j]):
            if not a:
                out[(j, idx_map[j][li])] = ep_adv[j]
                meta["anchor_fallback_turns"] += 1
    return out


@dataclass
class AgenticConfig:
    artifact_path: str = ""
    ref_artifact: str = ""

    out_dir: str = ""
    model_name: str = "Qwen/Qwen3.5-4B"


    split_dir: str = f"{ROOT}/third_party/SkillOpt/data/alfworld_path_split"
    alfworld_data: str = f"{ROOT}/data/alfworld_data"
    alfworld_python: str = f"{ROOT}/envs/alfworld/bin/python"
    skillopt_path: str = f"{ROOT}/third_party/SkillOpt"
    kvskill_path: str = f"{ROOT}/code/kvskill"


    steps: int = 200
    prompts_per_step: int = 6
    group_size: int = 6


    max_steps: int = 50
    max_new_tokens: int = 16384
    train_max_new_tokens: int = 0


    max_prompt_tokens: int = 16384
    temperature: float = 0.8

    collect_parallel: int = 12


    lr: float = 2e-3
    keys_lr_scale: float = 0.1
    s0_lr_scale: float = 0.3
    delta_rank: int = 0
    delta_lr_scale: float = 0.1
    op_gb_lr: float = 1e-3
    eps_low: float = 0.2
    eps_high: float = 0.28
    beta_kl: float = 0.0
    beta_ent: float = 3e-3
    row_clip: float = 1.0
    s0_clip: float = 1.0
    learner_micro_seqs: int = 1
    max_train_seq_len: int = 8192


    credit_mode: str = "terminal"
    illegal_penalty: float = 0.1
    gigpo_omega: float = 1.0
    snapshot_every: int = 0
    gamma: float = 0.95


    curriculum: bool = False

    curr_frontier_thresh: float = 0.5
    curr_low: float = 0.05
    curr_high: float = 0.95
    curr_mix: str = "0.8,0.1,0.1"

    curr_state: str = ""


    eval_every: int = 10
    eval_split: str = "val"
    eval_limit: int = 18
    eval_temperature: float = 0.7
    vllm_url: str = ""

    eval_max_steps: int = 50
    eval_parallel: int = 18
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
            self.max_steps = 20


            self.eval_max_steps = min(self.eval_max_steps, self.max_steps)
            self.eval_every = 3
            self.eval_limit = 4
            self.eval_parallel = 4
            self.collect_parallel = 8
            self.synthetic_reward = True


class AlfworldAgenticTrainer:
    def __init__(self, cfg: AgenticConfig):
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


        self.train_eps = self._load_split("train")
        print(f"[agentic] train episodes={len(self.train_eps)} "
              f"({cfg.eval_split} eval limit={cfg.eval_limit})", flush=True)


        self.curr = self._build_curriculum()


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
        c = LearnableFrontier.from_cfg(cfg, [e["id"] for e in self.train_eps],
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


    def _collector_env(self):
        e = dict(os.environ)
        e["ALFWORLD_DATA"] = self.cfg.alfworld_data
        e["TMPDIR"] = "/tmp"
        e["PYTHONPATH"] = f"{self.cfg.kvskill_path}:{self.cfg.skillopt_path}"
        e["HF_HUB_OFFLINE"] = "1"
        return e

    def _run_collector(self, args, tag):
        cmd = [self.cfg.alfworld_python, "-m", "kvskill.agentic.alfworld_collect"] + args
        print(f"[agentic] spawn collector[{tag}]: {' '.join(str(c) for c in cmd)}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, env=self._collector_env())
        print(f"[agentic] collector[{tag}] rc={r.returncode} in {time.time()-t0:.1f}s", flush=True)
        return r.returncode

    def _collect_train(self, step, episodes):
        _tmn = self.cfg.train_max_new_tokens or self.cfg.max_new_tokens
        assert _tmn >= self.cfg.max_new_tokens and \
               self.cfg.max_steps >= self.cfg.eval_max_steps, (
            f"collect budget must be >= eval budget, else training scores a failure "
            f"where eval scores a success: collect(steps={self.cfg.max_steps}, "
            f"max_new={_tmn}) vs eval(steps={self.cfg.eval_max_steps}, "
            f"max_new={self.cfg.max_new_tokens})")
        eps_json = self.out / f"episodes_step{step}.json"
        eps_json.write_text(json.dumps(episodes))
        traj = self.out / f"traj_step{step}.jsonl"
        rc = self._run_collector([
            "--mode", "collect", "--base_url", self.base_url,
            "--episodes_json", str(eps_json),
            "--group_size", str(self.cfg.group_size),
            "--temperature", str(self.cfg.temperature),
            "--max_steps", str(self.cfg.max_steps),
            "--max_new_tokens", str(self.cfg.train_max_new_tokens
                                    or self.cfg.max_new_tokens),
            "--max_parallel", str(self.cfg.collect_parallel),
            "--seed", str(self.cfg.seed + step),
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

    def _micro(self, *lists):
        m = self.cfg.learner_micro_seqs
        for i in range(0, len(lists[0]), m):
            yield tuple(lst[i:i + m] for lst in lists)

    def _sample_train_idxs(self, n_items):
        k = min(self.cfg.prompts_per_step, n_items)
        if self.curr is None:
            return self.rng.sample(range(n_items), k)
        return self.curr.sample_indices(k)

    def train_step(self, step):
        cfg = self.cfg
        idxs = self._sample_train_idxs(len(self.train_eps))
        episodes = [self.train_eps[i] for i in idxs]

        t0 = time.time()
        units = self._collect_train(step, episodes)
        t_roll = time.time() - t0
        torch.cuda.empty_cache()
        if not units:
            return {"step": step, "skipped": True, "reason": "collector_empty"}


        if self.curr is not None:
            self.curr.observe_units(units, id_key="episode_id", outcome_key="won")
            self.curr.save(step=step)


        by_ep = {}
        for u in units:
            by_ep.setdefault(u["episode_id"], []).append(u)
        won_all = [u["won"] for u in units]

        r_used = {id(u): (1.0 if self.rng.random() < 0.5 else 0.0) if cfg.synthetic_reward
                  else float(u["won"]) for u in units}
        turns_p, turns_r, turns_adv, per_roll_T = [], [], [], []
        n_groups_kept = 0

        from kvskill.agentic.curriculum import degenerate_kind
        n_deg = {"zero": 0, "one": 0, "tie": 0}
        meta_deg = {"adv_fallback_turns": 0, "anchor_groups": 0,
                    "anchor_fallback_turns": 0}
        cmode = str(getattr(cfg, "credit_mode", "terminal"))
        for ep, group in by_ep.items():
            r = torch.tensor([r_used[id(u)] for u in group], dtype=torch.float32)
            adv, keep = group_advantages(r)
            if not keep:
                n_deg[degenerate_kind(r.tolist())] += 1
                if cmode != "gigpo":
                    continue


                adv = torch.zeros(len(group))
            else:
                n_groups_kept += 1
            pos_adv = None
            if cmode == "turn":
                pos_adv = _turn_position_advantages(
                    group, r_used, float(getattr(cfg, "gamma", 0.95)),
                    [adv[j].item() for j in range(len(group))], meta_deg)
            elif cmode == "gigpo":
                pos_adv = _anchor_state_advantages(
                    group, r_used, float(getattr(cfg, "gamma", 0.95)),
                    [adv[j].item() for j in range(len(group))], meta_deg,
                    illegal=float(getattr(cfg, "illegal_penalty", 0.1)),
                    omega=float(getattr(cfg, "gigpo_omega", 1.0)))
            for j, u in enumerate(group):
                a = adv[j].item()
                n_before = len(turns_p)
                for ti, t in enumerate(u["turns"]):
                    if t.get("fallback") or not t["response_token_ids"]:
                        continue
                    if cfg.max_train_seq_len and (
                            len(t["prompt_token_ids"])
                            + len(t["response_token_ids"])) > cfg.max_train_seq_len:
                        continue
                    turns_p.append(t["prompt_token_ids"])
                    turns_r.append(t["response_token_ids"])
                    turns_adv.append(a if pos_adv is None
                                     else pos_adv.get((j, ti), a))
                if len(turns_p) > n_before:
                    per_roll_T.append(len(turns_p) - n_before)

        stats = {
            "step": step, "reward_mean": float(sum(won_all) / max(1, len(won_all))),
            "adv_fallback_turns": meta_deg["adv_fallback_turns"],
            "anchor_groups": meta_deg["anchor_groups"],
            "anchor_fallback_turns": meta_deg["anchor_fallback_turns"],
            "credit_mode": str(getattr(cfg, "credit_mode", "terminal")),
            "n_units": len(units), "won_units": int(sum(won_all)),
            "groups_kept": n_groups_kept / max(1, len(by_ep)),
            "train_turns": len(turns_p),
            "resp_len": float(sum(len(r) for r in turns_r) / max(1, len(turns_r))),
            "t_rollout": t_roll,

            "degenerate_groups": sum(n_deg.values()),
            "all_zero_groups": n_deg["zero"], "all_one_groups": n_deg["one"],
        }
        if self.curr is not None:
            stats.update(self.curr.step_stats())
        if not turns_p:
            stats["skipped"] = True
            stats["reason"] = "no_trainable_turns_or_all_degenerate"
            stats.update(self._collapse_stats())
            return stats

        n_seqs = len(turns_p)
        n_roll = max(1, len(per_roll_T))
        turn_w = [1.0 / (T_r * n_roll) for T_r in per_roll_T for _ in range(T_r)]
        assert len(turn_w) == n_seqs, "per-rollout weights misaligned with turns"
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
            advs = torch.cat([torch.full((len(mb_r[j]),), turns_adv[mb_ix[j]]) for j in range(m)]).to("cuda")

            w = torch.cat([torch.full((len(mb_r[j]),), turn_w[mb_ix[j]] / max(1, len(mb_r[j])))
                           for j in range(m)]).to("cuda")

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
        stats.update(self._collapse_stats())
        return stats


    def evaluate(self, split, limit, tag):
        cfg = self.cfg
        eps = self._load_split(split)
        if limit and limit > 0:
            eps = eps[:limit]
        eps_json = self.out / f"eval_eps_{tag}.json"
        eps_json.write_text(json.dumps(eps))
        out_dir = self.out / f"eval_{tag}"
        rc = self._run_collector([
            "--mode", "eval", "--base_url", self.base_url, "--model", cfg.model_name,
            "--episodes_json", str(eps_json),
            "--temperature", str(cfg.eval_temperature),
            "--max_steps", str(cfg.eval_max_steps),
            "--max_new_tokens", str(cfg.max_new_tokens),
            "--max_parallel", str(cfg.eval_parallel),
            "--seed", str(cfg.seed),
            "--out", str(out_dir),
        ], tag=f"eval-{tag}")
        summ = out_dir / "summary.json"
        if rc != 0 or not summ.exists():
            print(f"[agentic] eval[{tag}] FAILED (rc={rc})", flush=True)
            return 0.0
        return json.loads(summ.read_text())["success_rate"]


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
        art = self.theta.to_artifact(stage=f"rl-alfworld-{tag}", rl_step=step)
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
                  f"(best {cfg.eval_split}_won={self.best_val:.4f})", flush=True)
        else:
            start = 1
            v0 = self.evaluate(cfg.eval_split, cfg.eval_limit, "step0")
            print(f"[eval] step=0 {cfg.eval_split}_won={v0:.4f} (θ⁰ warm-start)", flush=True)
            self._log({"step": 0, "val_won": v0, "tag": "theta0"})
            self.best_val = v0
            self.save("best", 0)
        for step in range(start, cfg.steps + 1):
            stats = self.train_step(step)
            self._log(stats)
            print(f"[step {step}] " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in stats.items() if k != "step"), flush=True)
            if step % cfg.eval_every == 0:
                em = self.evaluate(cfg.eval_split, cfg.eval_limit, f"step{step}")
                self._log({"step": step, "val_won": em})
                print(f"[eval] step={step} {cfg.eval_split}_won={em:.4f}", flush=True)
                if em > self.best_val:
                    self.best_val = em
                    self.save("best", step)
            if step % cfg.save_every == 0:
                self.save("last", step)
            if getattr(cfg, "snapshot_every", 0) and step % cfg.snapshot_every == 0:
                self.save(f"step{step}", step)
                save_resume(self.out, step=step, opt=self.opt,
                            best_val=self.best_val, rng=self.rng)
        self.save("last", cfg.steps)
        print(f"[done] best {cfg.eval_split}_won={self.best_val:.4f}", flush=True)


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
    AlfworldAgenticTrainer(cfg).run()


if __name__ == "__main__":
    main()
