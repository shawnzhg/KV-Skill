"""Agentic GRPO trainer for the SpreadsheetBench KV-skill agent: collects G."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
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
    resolve_kl_reference,
    s0_effective_rank,
    s0_head_grad_clip_,
)


ROOT = os.environ.get("KVSKILL_ROOT", str(Path(__file__).resolve().parent.parent.parent))


@dataclass
class SSBConfig:
    artifact_path: str = ""
    out_dir: str = ""
    model_name: str = "Qwen/Qwen3.5-4B"


    ref_artifact: str = ""


    split_dir: str = f"{ROOT}/data/spreadsheetbench_split"
    data_root: str = f"{ROOT}/data/spreadsheetbench_verified_400"
    skillopt_path: str = f"{ROOT}/third_party/SkillOpt"
    kvskill_path: str = f"{ROOT}/code/kvskill"
    skill_file: str = ""


    codegen_mode: str = "multi"
    max_turns: int = 30
    gold_feedback: bool = False


    steps: int = 200
    prompts_per_step: int = 6
    group_size: int = 6
    max_new_tokens: int = 16384
    max_prompt_tokens: int = 32768
    temperature: float = 1.0

    exec_timeout: int = 120
    collect_parallel: int = 18


    lr: float = 1e-4
    keys_lr_scale: float = 0.1
    s0_lr_scale: float = 0.3
    delta_rank: int = 0
    delta_lr_scale: float = 0.1
    op_gb_lr: float = 1e-3
    eps_low: float = 0.2
    eps_high: float = 0.28
    beta_kl: float = 0.02
    beta_ent: float = 0.02
    row_clip: float = 1.0
    s0_clip: float = 1.0
    learner_micro_seqs: int = 1


    update_epochs: int = 1
    max_train_seq_len: int = 8192


    curriculum: bool = False

    curr_frontier_thresh: float = 0.5
    curr_low: float = 0.05
    curr_high: float = 0.95
    curr_mix: str = "0.8,0.1,0.1"

    curr_state: str = ""


    eval_every: int = 20
    eval_split: str = "val"
    eval_limit: int = 20
    eval_parallel: int = 20
    eval_temperature: float = 1.0
    vllm_url: str = ""


    save_every: int = 10
    resume: bool = False
    seed: int = 42
    grad_checkpoint: bool = False


    smoke: bool = False
    use_soft_reward: bool = False


    synthetic_reward: bool = False


    exec_bonus: float = 0.0

    def __post_init__(self):
        if self.smoke:
            self.steps = 3
            self.prompts_per_step = 2
            self.group_size = 4
            self.max_new_tokens = 3072
            self.eval_every = 3
            self.eval_limit = 4
            self.eval_parallel = 4
            self.collect_parallel = 4
            self.synthetic_reward = True


def unit_exec_ok(u: dict) -> int:
    n_cases = int(u.get("n_cases", 0) or 0)
    return int(n_cases > 0 and int(u.get("n_exec_pass", 0) or 0) >= n_cases)


class SSBAgenticTrainer:
    def __init__(self, cfg: SSBConfig):
        assert cfg.update_epochs >= 1, \
            (f"--update_epochs must be >= 1 (1 = one optimizer step per rollout "
             f"batch, the historical contract); got {cfg.update_epochs}")
        self.cfg = cfg


        self.dev = "cuda"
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


            bm = art0.meta.get("base_model")
            assert bm == cfg.model_name, (
                f"KV-Skill artifact base_model {bm!r} != --model_name "
                f"{cfg.model_name!r}: the artifact was built for a different "
                f"backbone. The launcher likely omitted --model_name (it defaults "
                f"to Qwen/Qwen3.5-4B). Refusing to load a mismatched base.")
            self.flex = FlexAuto(cfg.model_name)
            self.tokenizer = self.flex.tokenizer
            self.theta = SkillTheta(art0, device=self.dev,
                                        compute_dtype=self.flex.dtype, seed=cfg.seed)
            self.theta.gb_lr = cfg.op_gb_lr


            ref_art, note = resolve_kl_reference(art0, cfg.ref_artifact,
                                                 start_path=cfg.artifact_path)
            if note:
                print(f"[ssb] {note}", flush=True)
                if cfg.beta_kl <= 0:
                    print("[ssb] --ref_artifact given but beta_kl <= 0: the KL term "
                          "is off, so the reference θ is never consulted", flush=True)
            self.ref = SkillTheta(ref_art, device=self.dev,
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


        from skillopt.envs.spreadsheetbench.rollout import _find_test_cases
        n0 = len(self.train_items)
        kept = []
        for it in self.train_items:
            sp = it.get("spreadsheet_path", f"spreadsheet/{it['id']}")
            td = sp if os.path.isabs(sp) else os.path.join(cfg.data_root, sp)
            if _find_test_cases(td):
                kept.append(it)
        self.train_items = kept
        if len(kept) < n0:
            print(f"[ssb] train items: {n0} -> {len(kept)} "
                  f"({n0 - len(kept)} unscoreable no-test-case items excluded "
                  f"from TRAIN sampling only)", flush=True)
        print(f"[ssb] train items={len(self.train_items)} "
              f"({cfg.eval_split} eval limit={cfg.eval_limit}) codegen={cfg.codegen_mode}",
              flush=True)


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


    def _collector_env(self):
        e = dict(os.environ)
        e["PYTHONPATH"] = f"{self.cfg.kvskill_path}:{self.cfg.skillopt_path}"
        e["HF_HUB_OFFLINE"] = "1"
        e.setdefault("TMPDIR", "/tmp")
        return e

    def _run_collector(self, args, tag):
        cmd = [sys.executable, "-m", "kvskill.agentic.ssb_collect"] + args
        print(f"[ssb] spawn collector[{tag}]: {' '.join(str(c) for c in cmd)}", flush=True)
        t0 = time.time()


        sandbox = self.out / "sandbox_cwd"
        sandbox.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(cmd, env=self._collector_env(), cwd=str(sandbox))
        print(f"[ssb] collector[{tag}] rc={r.returncode} in {time.time()-t0:.1f}s", flush=True)
        return r.returncode

    def _common_args(self):
        args = ["--base_url", self.base_url, "--model", self.cfg.model_name,
                "--data_root", self.cfg.data_root,
                "--codegen_mode", self.cfg.codegen_mode,
                "--max_turns", str(self.cfg.max_turns),
                "--max_new_tokens", str(self.cfg.max_new_tokens),
                "--exec_timeout", str(self.cfg.exec_timeout)]
        if self.cfg.skill_file:
            args += ["--skill_file", self.cfg.skill_file]
        return args

    def _collect_train(self, step, items):
        items_json = self.out / f"items_step{step}.json"
        items_json.write_text(json.dumps(items))
        traj = self.out / f"traj_step{step}.jsonl"
        args = [
            "--mode", "collect", "--items_json", str(items_json),
            "--group_size", str(self.cfg.group_size),
            "--temperature", str(self.cfg.temperature),
            "--max_parallel", str(self.cfg.collect_parallel),
            "--out", str(traj),
        ] + self._common_args()
        if self.cfg.gold_feedback:
            args.append("--gold_feedback")
        rc = self._run_collector(args, tag=f"train-s{step}")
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


    def _learner_epochs(self, *, turns_p, turns_r, turns_adv, turns_w,
                        ref_lp, use_kl, step, stats):
        cfg = self.cfg
        K = max(1, int(getattr(cfg, "update_epochs", 1)))
        dev = getattr(self, "dev", "cuda")
        n_seqs = len(turns_p)
        olds_fixed: list = [None] * n_seqs
        loss_stats, kl_ref, clip_max, s0_max = {}, 0.0, 0.0, 0.0
        ep_rows = []
        for ep_i in range(K):
            self.opt.zero_grad(set_to_none=True)
            kl_sum, kl_n = 0.0, 0
            agg = {"n_tok": 0, "ratio": 0.0, "ratio_max": 0.0, "clip": 0.0, "akl": 0.0}
            for mb in self._micro(turns_p, turns_r,
                                  ref_lp if use_kl else [None] * n_seqs,
                                  list(range(n_seqs))):
                mb_p, mb_r, mb_ref, mb_ix = mb
                m = len(mb_p)
                if cfg.beta_ent > 0:
                    new_lp, new_ent = self._batched_logprobs(self.theta, mb_p, mb_r, grad=True, want_entropy=True)
                else:
                    new_lp = self._batched_logprobs(self.theta, mb_p, mb_r, grad=True)
                if ep_i == 0:
                    olds = new_lp.detach()
                    if K > 1:
                        off = 0
                        for j in range(m):
                            n_j = len(mb_r[j])
                            olds_fixed[mb_ix[j]] = olds[off:off + n_j].clone()
                            off += n_j
                else:
                    olds = torch.cat([olds_fixed[mb_ix[j]] for j in range(m)])
                advs = torch.cat([torch.full((len(mb_r[j]),), turns_adv[mb_ix[j]]) for j in range(m)]).to(dev)
                w = torch.cat([turns_w[mb_ix[j]] for j in range(m)]).to(dev)

                loss, s = grpo_clip_loss(new_lp, olds, advs, w, cfg.eps_low, cfg.eps_high)
                if cfg.beta_ent > 0:
                    loss = loss - cfg.beta_ent * (new_ent * w).sum()
                    s["loss_entropy"] = float(new_ent.mean().item())
                if use_kl:
                    refs = torch.cat([r for r in mb_ref]).to(dev)
                    kl = k3_kl(new_lp, refs)
                    loss = loss + cfg.beta_kl * (kl * w).sum()
                    kl_sum += float(kl.mean().item()) * len(kl); kl_n += len(kl)
                loss.backward()
                if step == 1 and ep_i == 0 and mb_ix[0] == 0:
                    stats["base_params_with_grad"] = sum(
                        1 for p in self.flex.model.parameters() if p.grad is not None)
                self.theta.accumulate_kv_grads()
                loss_stats = s
                nt = int(new_lp.numel())
                agg["n_tok"] += nt
                agg["ratio"] += s["ratio_mean"] * nt
                agg["ratio_max"] = max(agg["ratio_max"], s["ratio_max"])
                agg["clip"] += s["clip_frac"] * nt
                agg["akl"] += s["approx_kl_old"] * nt


            with self.gen_lock:
                if hasattr(self.theta, "clip_delta_grads_"):
                    clip_max = max(clip_max, self.theta.clip_delta_grads_(
                        cfg.row_clip, s0_max_norm=cfg.s0_clip))
                else:
                    for g in (self.theta.k_master + self.theta.v_master):
                        if g.grad is not None:
                            row = g.grad.norm(dim=-1, keepdim=True)
                            clip_max = max(clip_max, row.max().item())
                            g.grad.mul_((cfg.row_clip / (row + 1e-12)).clamp(max=1.0))
                    s0_max = max(s0_max, s0_head_grad_clip_(self.theta.s0, cfg.s0_clip))
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                self.theta.sync_mirror_from_master()


                if ep_i == K - 1 and getattr(self, "vllm_client", None) is not None:
                    self.vllm_client.sync(self.theta)
            kl_ref = kl_sum / max(1, kl_n)
            nt = max(1, agg["n_tok"])
            ep_rows.append({"epoch": ep_i, "n_tok": agg["n_tok"],
                            "ratio_mean": agg["ratio"] / nt,
                            "ratio_max": agg["ratio_max"],
                            "clip_frac": agg["clip"] / nt,
                            "approx_kl_old": agg["akl"] / nt,
                            "kl_ref": kl_ref})
        return loss_stats, {"kl_ref": kl_ref, "kv_grad_row_max": clip_max,
                            "s0_grad_head_max": s0_max,
                            "epochs": ep_rows if K > 1 else None}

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
        torch.cuda.empty_cache()
        if not units:
            return {"step": step, "skipped": True, "reason": "collector_empty"}


        if self.curr is not None:
            self.curr.observe_units(units, id_key="episode_id", outcome_key="hard")
            self.curr.save(step=step)


        by_ep = {}
        for u in units:
            by_ep.setdefault(u["episode_id"], []).append(u)
        hard_all = [u["hard"] for u in units]
        soft_all = [u["soft"] for u in units]


        exec_ok = {id(u): unit_exec_ok(u) for u in units}

        r_used = {id(u): (1.0 if self.rng.random() < 0.5 else 0.0) if cfg.synthetic_reward
                  else float(u["soft"] if cfg.use_soft_reward else u["hard"]) for u in units}
        if cfg.exec_bonus:


            r_used = {k: r + cfg.exec_bonus * exec_ok[k] for k, r in r_used.items()}
        turns_p, turns_r, turns_adv, per_roll_T = [], [], [], []
        n_groups_kept, n_skipped_len = 0, 0
        for ep, group in by_ep.items():
            r = torch.tensor([r_used[id(u)] for u in group], dtype=torch.float32)
            adv, keep = group_advantages(r)
            if not keep:
                continue
            n_groups_kept += 1
            for j, u in enumerate(group):
                a = adv[j].item()
                n_before = len(turns_p)
                for t in u["turns"]:
                    if t.get("fallback") or not t["response_token_ids"]:
                        continue


                    if cfg.max_train_seq_len and (
                            t["n_prompt"] + t["n_resp"]) > cfg.max_train_seq_len:
                        n_skipped_len += 1
                        continue
                    turns_p.append(t["prompt_token_ids"])
                    turns_r.append(t["response_token_ids"])
                    turns_adv.append(a)
                if len(turns_p) > n_before:
                    per_roll_T.append(len(turns_p) - n_before)

        stats = {
            "step": step,
            "reward_mean": float(sum(hard_all) / max(1, len(hard_all))),
            "soft_mean": float(sum(soft_all) / max(1, len(soft_all))),
            "n_units": len(units), "pass_units": int(sum(hard_all)),
            "exec_ok_rate": float(sum(exec_ok.values()) / max(1, len(units))),
            "groups_kept": n_groups_kept / max(1, len(by_ep)),
            "train_turns": len(turns_p), "skipped_len": n_skipped_len,
            "resp_len": float(sum(len(r) for r in turns_r) / max(1, len(turns_r))),
            "t_rollout": t_roll,
        }
        if self.curr is not None:
            stats.update(self.curr.step_stats())
        if not turns_p:
            stats["skipped"] = True


            stats["reason"] = ("all_turns_over_seqcap" if n_skipped_len
                               else "no_trainable_turns_or_all_degenerate")
            stats.update(self._collapse_stats())
            return stats

        n_seqs = len(turns_p)
        n_roll = max(1, len(per_roll_T))
        turn_w = [1.0 / (T_r * n_roll) for T_r in per_roll_T for _ in range(T_r)]
        assert len(turn_w) == n_seqs, "per-rollout weights misaligned with turns"


        turns_w = [torch.full((len(turns_r[k]),), turn_w[k] / max(1, len(turns_r[k])))
                   for k in range(n_seqs)]
        use_kl = cfg.beta_kl > 0
        ref_lp = []
        if use_kl:
            for (mb_p, mb_r) in self._micro(turns_p, turns_r):
                lp = self._batched_logprobs(self.ref, mb_p, mb_r, grad=False)
                off = 0
                for r in mb_r:
                    ref_lp.append(lp[off:off + len(r)].detach()); off += len(r)

        t0 = time.time()
        loss_stats, ex = self._learner_epochs(
            turns_p=turns_p, turns_r=turns_r, turns_adv=turns_adv, turns_w=turns_w,
            ref_lp=ref_lp, use_kl=use_kl, step=step, stats=stats)

        stats.update(loss_stats)
        stats.update(kl_ref=ex["kl_ref"], kv_grad_row_max=ex["kv_grad_row_max"],
                     s0_grad_head_max=ex["s0_grad_head_max"],
                     t_learn=time.time() - t0,
                     gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30)
        if ex["epochs"] is not None:


            stats["update_epoch_stats"] = ex["epochs"]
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
        rc = self._run_collector([
            "--mode", "eval", "--items_json", str(items_json),
            "--temperature", str(cfg.eval_temperature),
            "--max_parallel", str(cfg.eval_parallel),
            "--out", str(out_dir),
        ] + self._common_args(), tag=f"eval-{tag}")
        summ = out_dir / "summary.json"
        if rc != 0 or not summ.exists():
            print(f"[ssb] eval[{tag}] FAILED (rc={rc})", flush=True)
            return 0.0, 0.0
        d = json.loads(summ.read_text())
        return d["hard_rate"], d["soft_mean"]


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
        art = self.theta.to_artifact(stage=f"rl-ssb-{tag}", rl_step=step)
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
                  f"(best {cfg.eval_split}_hard={self.best_val:.4f})", flush=True)
        else:
            start = 1
            h0, s0 = self.evaluate(cfg.eval_split, cfg.eval_limit, "step0")
            print(f"[eval] step=0 {cfg.eval_split} hard={h0:.4f} soft={s0:.4f} (θ⁰ warm-start)", flush=True)
            self._log({"step": 0, "val_hard": h0, "val_soft": s0, "tag": "theta0"})
            self.best_val = h0
            self.save("best", 0)
        for step in range(start, cfg.steps + 1):
            stats = self.train_step(step)
            self._log(stats)
            print(f"[step {step}] " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in stats.items() if k != "step"), flush=True)
            if step % cfg.eval_every == 0:
                eh, es = self.evaluate(cfg.eval_split, cfg.eval_limit, f"step{step}")
                self._log({"step": step, "val_hard": eh, "val_soft": es})
                print(f"[eval] step={step} {cfg.eval_split} hard={eh:.4f} soft={es:.4f}", flush=True)
                if eh > self.best_val:
                    self.best_val = eh
                    self.save("best", step)
            if step % cfg.save_every == 0:
                self.save("last", step)
                save_resume(self.out, step=step, opt=self.opt,
                            best_val=self.best_val, rng=self.rng)
        self.save("last", cfg.steps)
        print(f"[done] best {cfg.eval_split}_hard={self.best_val:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    for f in SSBConfig.__dataclass_fields__.values():
        if f.type in (bool, "bool"):
            ap.add_argument(f"--{f.name}", action="store_true")
        else:
            ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    a = ap.parse_args()
    cfg = SSBConfig(**vars(a))
    assert cfg.artifact_path and cfg.out_dir, "--artifact_path and --out_dir required"
    SSBAgenticTrainer(cfg).run()


if __name__ == "__main__":
    main()
