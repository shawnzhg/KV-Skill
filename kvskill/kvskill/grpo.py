"""GRPO trainer for the KV-Skill operator."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

import kvskill
from kvskill.artifact import KVSkillArtifact
from kvskill.dims import FlexAuto
from kvskill.operator import SkillBranch, SkillTheta
from kvskill.runtime import (
    batched_logprobs,
    cut_at_answer,
    decode_for_reward,
    generate_batch,
)
from kvskill.rl.losses import (
    effective_rank,
    grpo_clip_loss,
    group_advantages,
    k3_kl,
    tis_weights,
)
from kvskill.rl.tasks import get_task


@dataclass
class SkillConfig:
    task: str = "searchqa"


    reward_aux_w: float = 0.0
    model_name: str = "Qwen/Qwen3.5-4B"
    artifact_path: str = ""

    ref_artifact: str = ""


    gain: bool = False
    out_dir: str = ""
    steps: int = 300
    prompts_per_step: int = 8
    group_size: int = 8
    temperature: float = 1.0
    max_new_tokens: int = 1024
    max_prompt_tokens: int = 3072
    lr: float = 1e-4
    op_gb_lr: float = 1e-3
    eps_low: float = 0.2
    eps_high: float = 0.28
    beta_kl: float = 0.01
    beta_ent: float = 0.05
    row_clip: float = 1.0
    learner_micro_seqs: int = 1
    rollout_chunk: int = 32


    mm_rollout_chunk: int = 1

    mm_cache_items: int = 64
    eval_every: int = 10
    save_every: int = 25
    eval_split: str = "val"
    eval_only: bool = False
    eval_max_new: int = 0
    eval_limit: int = 0
    eval_skill: str = ""


    reasoning_effort: str = ""
    grad_checkpoint: bool = False
    probe_every: int = 10


    rollout_backend: str = "hf"
    vllm_url: str = ""
    tis_cap: float = 2.0
    eval_hf: bool = False
    vllm_sleep: bool = False
    seed: int = 42
    smoke: bool = False
    synthetic_reward: bool = False

    def __post_init__(self):
        if self.smoke:
            self.steps = 3
            self.prompts_per_step = 2
            self.group_size = 4
            self.max_new_tokens = 128
            self.eval_every = 3
            self.eval_limit = self.eval_limit or 4
            self.synthetic_reward = True


class SkillTrainer:
    def __init__(self, cfg: SkillConfig):
        self.cfg = cfg
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        self.rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        assert cfg.temperature == 1.0, "GRPO ratios assume sampling temperature 1.0"

        self.task = get_task(cfg.task, reward_aux_w=getattr(cfg, "reward_aux_w", 0.0))


        self.mm = bool(getattr(self.task, "is_multimodal", False))

        self._cut = (cut_at_answer
                     if getattr(self.task, "cut_first_answer", True)
                     else (lambda t: t))
        self.flex = FlexAuto(cfg.model_name, multimodal=self.mm)
        self.tokenizer = self.flex.tokenizer
        art0 = KVSkillArtifact.load(cfg.artifact_path)
        assert art0.meta.get("is_kvskill"), \
            "kvskill.grpo needs a KV-Skill artifact (meta.is_kvskill)"
        assert art0.meta.get("base_model") == cfg.model_name, (
            f"artifact base_model {art0.meta.get('base_model')!r} != "
            f"--model_name {cfg.model_name!r}")
        self.theta = SkillTheta(art0, device=self.flex.device,
                                    compute_dtype=self.flex.dtype, seed=cfg.seed,
                                    gain=cfg.gain)
        self.theta.gb_lr = cfg.op_gb_lr
        ref_art = art0
        if cfg.ref_artifact:
            ref_art = KVSkillArtifact.load(cfg.ref_artifact)
            assert ref_art.meta.get("is_kvskill"), \
                f"--ref_artifact {cfg.ref_artifact} is not a KV-Skill artifact"
            assert ref_art.meta.get("base_model") == cfg.model_name, (
                f"--ref_artifact base_model {ref_art.meta.get('base_model')!r} != "
                f"--model_name {cfg.model_name!r}")

            assert list(ref_art.meta["cn_depths"]) == list(art0.meta["cn_depths"]), (
                f"--ref_artifact depths {ref_art.meta['cn_depths']} != start "
                f"{art0.meta['cn_depths']}")
            assert (int(ref_art.meta["cn_ds"]), int(ref_art.meta["cn_r"])) == \
                   (int(art0.meta["cn_ds"]), int(art0.meta["cn_r"])), \
                "--ref_artifact (d_s, r) must match the starting artifact"
            print(f"[KV-Skill] KL ANCHOR SPLIT FROM THE START (T1): "
                  f"start={cfg.artifact_path} ‖V‖={float(art0.cn_v.norm()):.4f} | "
                  f"ref={cfg.ref_artifact} ‖V‖={float(ref_art.cn_v.norm()):.4f}. "
                  f"beta_kl now bounds the distance to the REFERENCE, not to the "
                  f"start.", flush=True)
        self.ref = SkillTheta(ref_art, device=self.flex.device,
                                  compute_dtype=self.flex.dtype).freeze_()
        self.branch = SkillBranch(self.flex, self.theta.depths)
        print(f"[KV-Skill] {self.flex} depths={self.theta.depths} "
              f"d_s={self.theta.d_s} r={self.theta.r} "
              f"trainable={self.theta.num_trainable()/1e6:.3f}M", flush=True)

        self.opt = torch.optim.AdamW(
            self.theta.param_groups(cfg.lr, 1.0, 1.0), weight_decay=0.0)

        if cfg.grad_checkpoint:
            self.flex.text_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            print("[KV-Skill] gradient checkpointing ON (learner forward)", flush=True)

        from kvskill.chat import is_harmony, stop_token_ids
        self.eos_ids = stop_token_ids(
            self.tokenizer, getattr(self.flex.model, "generation_config", None))
        self.pad_id = self.tokenizer.pad_token_id or next(iter(self.eos_ids))
        self.harmony = is_harmony(self.tokenizer)
        self.effort = cfg.reasoning_effort or None


        self._eval_skill = open(cfg.eval_skill).read() if cfg.eval_skill else ""
        if self._eval_skill:
            print(f"[KV-Skill] EVAL text-skill ON: {cfg.eval_skill} "
                  f"({len(self._eval_skill)} chars in system block)", flush=True)
        if self.harmony:
            print(f"[KV-Skill] harmony: reward on final channel, "
                  f"reasoning_effort={self.effort or 'template default'}", flush=True)

        self.v0 = self.theta.V.detach().cpu().clone()
        self.offloader = None
        if cfg.vllm_sleep:
            assert cfg.rollout_backend == "vllm" and cfg.vllm_url, \
                "--vllm_sleep requires --rollout_backend vllm and --vllm_url"
            from kvskill.rl.offload import BaseWeightOffloader
            self.offloader = BaseWeightOffloader(self.flex.model)
            print(f"[sleep-colocate] learner offloader armed: "
                  f"{self.offloader.bytes/2**30:.1f} GiB in "
                  f"{len(self.offloader.entries)} params", flush=True)
        self.t_wake_last = self.t_sleep_last = 0.0
        self._audited = False
        self.metrics_f = open(self.out / "metrics.jsonl", "a")
        self.best_val = -1.0
        self.last_eval: dict = {}
        self._mm_cache: dict = {}


    def _post(self, ep, payload, timeout):
        import urllib.request
        req = urllib.request.Request(
            self.cfg.vllm_url.rstrip("/") + ep, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"cn-server {ep} -> HTTP {e.code}; "
                               f"{e.read().decode(errors='replace')[:4000]}") from e

    def _wake(self):
        if self.offloader is None:
            return
        t0 = time.time(); self.offloader.offload()
        self._post("/wake", {}, timeout=1800); self.t_wake_last = time.time() - t0

    def _sleep(self):
        if self.offloader is None:
            return
        t0 = time.time(); self._post("/sleep", {"level": 1}, timeout=1800)
        self.offloader.restore(); self.t_sleep_last = time.time() - t0

    def _reload(self):
        from kvskill.export import export_from_theta
        p = str(self.out / "theta_payload.safetensors")
        export_from_theta(self.theta, p)
        self._post("/reload", {"path": p}, timeout=600)

    def _server_generate(self, prompts, *, max_new_tokens, temperature):


        key, rows = "prompts", prompts
        if self.mm:
            key = "mm_prompts"
            rows = [{"text": p.text, "images": p.images} for p in prompts]
        return self._post("/generate", {
            key: rows, "max_new_tokens": max_new_tokens,
            "temperature": temperature, "stop_token_ids": sorted(self.eos_ids),
        }, timeout=7200)["results"]

    def _rollout(self, prompts, *, max_new_tokens, temperature):
        if self.cfg.rollout_backend != "vllm":
            self.branch.bind(self.theta)
            if self.mm:
                from kvskill.mm import generate_mm
                return generate_mm(
                    self.flex, prompts, eos_ids=self.eos_ids, pad_id=self.pad_id,
                    max_new_tokens=max_new_tokens, temperature=temperature,
                    chunk=self.cfg.mm_rollout_chunk), None
            return generate_batch(
                self.flex, prompt_rows=prompts, eos_ids=self.eos_ids,
                pad_id=self.pad_id, max_new_tokens=max_new_tokens,
                temperature=temperature, chunk=self.cfg.rollout_chunk), None
        self._wake(); self._reload()
        res = self._server_generate(prompts, max_new_tokens=max_new_tokens,
                                    temperature=temperature)
        self._sleep()
        return ([r["token_ids"] for r in res],
                [torch.tensor(r["logprobs"], dtype=torch.float32) for r in res])


    def _prompt(self, item, enforce_cap=True, tensors=True):
        from kvskill.chat import tokenize_prompt


        msgs = (self.task._mod.build_messages(item, skill_content=self._eval_skill)
                if self._eval_skill else self.task.build_messages(item))
        cap = self.cfg.max_prompt_tokens if enforce_cap else None
        if self.mm:
            from kvskill.mm import build_mm_prompt

            return build_mm_prompt(self.flex, msgs, max_tokens=cap,
                                   enable_thinking=False, tensors=tensors)
        return tokenize_prompt(
            self.tokenizer, msgs, enable_thinking=False,
            reasoning_effort=self.effort, max_tokens=cap)

    def _train_prompt(self, i):
        if not self.mm or self.cfg.mm_cache_items <= 0:
            return self._prompt(self.task.train_items[i])
        p = self._mm_cache.get(i)
        if p is None:
            p = self._prompt(self.task.train_items[i])
            if len(self._mm_cache) >= self.cfg.mm_cache_items:
                self._mm_cache.pop(next(iter(self._mm_cache)))
            self._mm_cache[i] = p
        return p

    def _micro(self, *lists):
        m = self.cfg.learner_micro_seqs
        for i in range(0, len(lists[0]), m):
            yield tuple(lst[i:i + m] for lst in lists)

    def _lp(self, theta, prompts, responses, *, grad, want_entropy=False):
        return batched_logprobs(self.flex, self.branch, theta, prompts, responses,
                                self.pad_id, grad=grad, want_entropy=want_entropy,
                                grad_checkpoint=self.cfg.grad_checkpoint,
                                mm_prompts=prompts if self.mm else None)


    def train_step(self, step):
        from kvskill.chat import PromptTooLongError
        cfg = self.cfg
        idxs = self.rng.sample(range(len(self.task.train_items)),
                               min(cfg.prompts_per_step, len(self.task.train_items)))
        prompt_ids, items = [], []
        for i in idxs:
            try:
                prompt_ids.append(self._train_prompt(i))
                items.append(self.task.train_items[i])
            except PromptTooLongError as e:
                print(f"[warn] skip over-long prompt ({e})", flush=True)
        if not items:
            return {"step": step, "skipped": True, "reason": "all_prompts_filtered"}

        G = cfg.group_size
        flat_p = [p for p in prompt_ids for _ in range(G)]
        flat_it = [it for it in items for _ in range(G)]
        t0 = time.time()
        resp, behavior_lp = self._rollout(flat_p, max_new_tokens=cfg.max_new_tokens,
                                          temperature=cfg.temperature)
        t_roll = time.time() - t0

        rewards = torch.tensor([
            self.task.reward(self._cut(decode_for_reward(
                self.tokenizer, r, harmony=self.harmony)), it)
            for r, it in zip(resp, flat_it)])
        reward_mean_real = float(rewards.mean())
        if cfg.synthetic_reward:
            rewards = torch.tensor([float(self.rng.random() < 0.5) for _ in resp])

        keep_idx, adv_seq = [], []
        for g in range(len(items)):
            adv, keep = group_advantages(rewards[g * G:(g + 1) * G])
            if keep:
                for j in range(G):
                    if len(resp[g * G + j]) > 0:
                        keep_idx.append(g * G + j)
                        adv_seq.append(adv[j].item())
        stats = {"step": step, "reward_mean": reward_mean_real,
                 "groups_kept": len(adv_seq) / max(1, len(items) * G),
                 "resp_len": sum(len(r) for r in resp) / max(1, len(resp)),
                 "t_rollout": t_roll}
        if self.offloader is not None:
            stats.update(t_wake=self.t_wake_last, t_sleep=self.t_sleep_last)
        if not keep_idx:
            stats["skipped"] = True
            stats.update(self._op_stats())
            return stats

        k_p = [flat_p[i] for i in keep_idx]
        k_r = [resp[i] for i in keep_idx]
        k_behavior = ([behavior_lp[i] for i in keep_idx]
                      if behavior_lp is not None else None)
        n_seqs = len(k_p)
        use_kl = cfg.beta_kl > 0
        ref_lp = []
        if use_kl:
            for mb_p, mb_r in self._micro(k_p, k_r):
                lp = self._lp(self.ref, mb_p, mb_r, grad=False)
                off = 0
                for r in mb_r:
                    ref_lp.append(lp[off:off + len(r)].detach()); off += len(r)

        self.opt.zero_grad(set_to_none=True)
        t0 = time.time()
        loss_stats, kl_sum, kl_n = {}, 0.0, 0
        tis_agg: dict = {}
        probe = (step % max(1, cfg.probe_every) == 0)
        for mb in self._micro(k_p, k_r, ref_lp if use_kl else [None] * n_seqs,
                              list(range(n_seqs))):
            mb_p, mb_r, mb_ref, mb_ix = mb
            m = len(mb_p)
            self.branch.probe = probe and mb_ix[0] == 0
            if cfg.beta_ent > 0:
                new_lp, new_ent = self._lp(self.theta, mb_p, mb_r, grad=True,
                                           want_entropy=True)
            else:
                new_lp = self._lp(self.theta, mb_p, mb_r, grad=True)
            self.branch.probe = False
            olds = new_lp.detach()
            advs = torch.cat([torch.full((len(mb_r[j]),), adv_seq[mb_ix[j]])
                              for j in range(m)]).to(self.flex.device)
            w = torch.cat([torch.full((len(mb_r[j]),), 1.0 / (len(mb_r[j]) * n_seqs))
                           for j in range(m)]).to(self.flex.device)
            if k_behavior is not None:

                bl = torch.cat([k_behavior[ix] for ix in mb_ix]).to(self.flex.device)
                assert bl.shape == new_lp.shape, (bl.shape, new_lp.shape)
                tw, tis_s = tis_weights(new_lp, bl, cfg.tis_cap)
                w = w * tw
                for k_, v_ in tis_s.items():
                    tis_agg[k_] = tis_agg.get(k_, 0.0) + v_ * len(tw)
                tis_agg["_n"] = tis_agg.get("_n", 0) + len(tw)
            loss, s = grpo_clip_loss(new_lp, olds, advs, w, cfg.eps_low, cfg.eps_high)
            if cfg.beta_ent > 0:
                loss = loss - cfg.beta_ent * (new_ent * w).sum()
                s["loss_entropy"] = float(new_ent.mean())
            if use_kl:
                refs = torch.cat([r for r in mb_ref]).to(self.flex.device)
                kl = k3_kl(new_lp, refs)
                loss = loss + cfg.beta_kl * (kl * w).sum()
                kl_sum += float(kl.mean()) * len(kl); kl_n += len(kl)
            loss.backward()
            if not self._audited:


                self._audited = True
                stats["base_params_with_grad"] = sum(
                    1 for p in self.flex.model.parameters() if p.grad is not None)
            loss_stats = s
        gmax = self.theta.clip_delta_grads_(cfg.row_clip)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        stats.update(loss_stats)
        stats.update(kl_ref=kl_sum / max(1, kl_n), grad_max=gmax,
                     t_learn=time.time() - t0,
                     gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30)
        if tis_agg.get("_n"):
            n_t = tis_agg.pop("_n")
            stats.update({k: v / n_t for k, v in tis_agg.items()})
        stats.update(self._op_stats(probe))
        return stats

    def _op_stats(self, probe=False):
        V = self.theta.V.detach().cpu()
        out = {"Vnorm": float(V.norm()),
               "dV_norm": float((V - self.v0).norm()),
               "erank_dV": effective_rank(V - self.v0),
               "gate_bias": [round(float(b), 3) for b in self.theta.bl.detach().cpu()],
               "wg_norm": float(self.theta.wg.detach().norm())}
        if self.theta.gl is not None:
            out["gamma"] = [round(float(x), 4)
                            for x in self.theta.gl.detach().exp().cpu()]
        if probe and self.branch.scales:
            out["inj"] = {int(k): round(v, 5) for k, v in sorted(self.branch.scales.items())}
            out["gate"] = {int(k): round(v, 4) for k, v in sorted(self.branch.gates.items())}
        return out


    @torch.no_grad()
    def evaluate(self, split=None, dump_path=None):
        cfg = self.cfg
        split = split or cfg.eval_split
        if split == "test" and not hasattr(self.task, "test_items"):
            raise RuntimeError("task has no test_items — refusing to score val as test")
        pool = {"train": self.task.train_items, "val": self.task.val_items,
                "test": getattr(self.task, "test_items", None)}[split]
        items = pool[:4] if cfg.smoke else pool
        if cfg.eval_limit:
            items = items[: cfg.eval_limit]
        max_new = cfg.eval_max_new or cfg.max_new_tokens
        remote = bool(cfg.rollout_backend == "vllm" and cfg.vllm_url
                      and not cfg.eval_hf)
        prompts = [self._prompt(it, enforce_cap=False, tensors=not remote)
                   for it in items]
        if remote:
            self._wake(); self._reload()
            resp = [r["token_ids"] for r in self._server_generate(
                prompts, max_new_tokens=max_new, temperature=0.0)]
            self._sleep()
        elif self.mm:
            from kvskill.mm import generate_mm
            self.branch.bind(self.theta)
            resp = generate_mm(self.flex, prompts, eos_ids=self.eos_ids,
                               pad_id=self.pad_id, max_new_tokens=max_new,
                               temperature=0.0, chunk=cfg.mm_rollout_chunk)
        else:
            self.branch.bind(self.theta)
            resp = generate_batch(self.flex, prompt_rows=prompts, eos_ids=self.eos_ids,
                                  pad_id=self.pad_id, max_new_tokens=max_new,
                                  temperature=0.0, chunk=cfg.rollout_chunk)
        hard_fn = getattr(self.task, "hard_metric", None)
        correct, hard_sum, n_trunc, rows = 0.0, 0.0, 0, []
        for it, r in zip(items, resp):
            text = self._cut(decode_for_reward(self.tokenizer, r,
                                               harmony=self.harmony))
            em = self.task.metric(text, it)
            correct += em
            row = {"id": it.get("id"), "em": em, "resp_len": len(r),
                   "resp": text[-200:]}
            if hard_fn is not None:
                h = hard_fn(text, it)
                hard_sum += h
                row["hard"] = h
            if len(r) >= max_new:
                n_trunc += 1
            rows.append(row)
        if dump_path is not None:
            with open(dump_path, "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        n = max(1, len(items))
        self.last_eval = {"n": len(items), "metric": correct / n,
                          "truncated": n_trunc / n}
        if hard_fn is not None:

            self.last_eval["hard"] = hard_sum / n
        return correct / n

    def save(self, tag, step):
        self.theta.to_artifact(stage=f"rl-{tag}", rl_step=step).save(
            self.out / f"artifact-{tag}")

    def run(self):
        cfg = self.cfg
        v0 = self.evaluate()
        print(f"[eval] step=0 val_em={v0:.4f} (θ⁰ = distilled KV-Skill)", flush=True)
        self._log({"step": 0, "val_em": v0, "tag": "theta0"})
        for step in range(1, cfg.steps + 1):
            stats = self.train_step(step)
            self._log(stats)
            print(f"[step {step}] " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in stats.items() if k != "step"), flush=True)
            if step % cfg.eval_every == 0:
                em = self.evaluate()
                self._log({"step": step, "val_em": em})
                print(f"[eval] step={step} val_em={em:.4f}", flush=True)
                if em > self.best_val:
                    self.best_val = em
                    self.save("best", step)
            if step % cfg.save_every == 0:
                self.save("last", step)
        self.save("last", cfg.steps)
        print(f"[done] best val_em={self.best_val:.4f}", flush=True)

    def _log(self, d):
        self.metrics_f.write(json.dumps(d) + "\n")
        self.metrics_f.flush()


def main():
    ap = argparse.ArgumentParser()
    for f in SkillConfig.__dataclass_fields__.values():
        if f.type in (bool, "bool"):
            ap.add_argument(f"--{f.name}", action="store_true")
        else:
            ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    a = ap.parse_args()
    cfg = SkillConfig(**vars(a))
    assert cfg.artifact_path and cfg.out_dir, "--artifact_path and --out_dir required"
    assert not (cfg.eval_skill and not cfg.eval_only), \
        "--eval_skill is an EVAL-ONLY knob (it would leak the skill into training prompts)"
    tr = SkillTrainer(cfg)
    if cfg.eval_only:
        dump = Path(cfg.out_dir) / f"per_item_{cfg.eval_split}.jsonl"
        em = tr.evaluate(cfg.eval_split, dump_path=str(dump))
        max_new = cfg.eval_max_new or cfg.max_new_tokens
        extra = " ".join(f"{k}={v:.4f}" for k, v in tr.last_eval.items()
                         if k not in ("metric", "n"))
        print(f"[eval-only] split={cfg.eval_split} max_new={max_new} em={em:.4f} "
              f"{extra}", flush=True)
        (Path(cfg.out_dir) / f"eval_{cfg.eval_split}.json").write_text(json.dumps(
            {"split": cfg.eval_split, "em": em, "artifact": cfg.artifact_path,
             "max_new": max_new, "skill": cfg.eval_skill, **tr.last_eval}))
    else:
        tr.run()


if __name__ == "__main__":
    main()
