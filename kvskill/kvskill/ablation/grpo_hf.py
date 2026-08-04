"""HF-rollout single-turn GRPO training for the ablation carriers."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

import kvskill
from kvskill.runtime import cut_at_answer, decode_for_reward
from kvskill.rl.losses import grpo_clip_loss, group_advantages, k3_kl
from kvskill.ablation.carriers import (
    SkillCarrier,
    LoRACarrier,
    PrefixKVCarrier,
    SoftPrefixCarrier,
)


TRAIN_MAXNEW = {"searchqa": 1024, "livemath": 1024, "docvqa": 512}
VAL_MAXNEW = {"searchqa": 0, "livemath": 8000, "docvqa": 2048}
MAX_PROMPT_TOKENS = {"docvqa": 20480}
BENCHES = ("searchqa", "livemath", "docvqa")


@dataclass
class AblationConfig:
    carrier: str = "softprefix"
    bench: str = "searchqa"
    model_name: str = "Qwen/Qwen3.5-4B"
    out_dir: str = ""
    steps: int = 300
    pps: int = 8
    group_size: int = 8
    temperature: float = 1.0
    max_new: int = 0
    max_prompt_tokens: int = 3072
    lr: float = 1e-3
    op_gb_lr: float = 1e-3
    eps_low: float = 0.2
    eps_high: float = 0.28
    beta_kl: float = 0.01
    beta_ent: float = 0.05
    row_clip: float = 1.0
    learner_micro_seqs: int = 1
    rollout_chunk: int = 32


    mm_rollout_chunk: int = 0
    mm_cache_items: int = 128
    eval_every: int = 10
    save_every: int = 25
    eval_split: str = "val"
    eval_max_new: int = 0
    eval_limit: int = 0

    n_tokens: int = 32
    prefix_init: str = "random"
    prefix_std: float = 0.02

    rank: int = 8
    lora_alpha: float = 0.0

    plen: int = -1

    artifact_path: str = ""
    d_s: int = 256
    r: int = 32
    grad_checkpoint: bool = False
    seed: int = 42
    smoke: bool = False
    synthetic_reward: bool = False

    def __post_init__(self):
        if self.smoke:
            self.steps = 3
            self.pps = 2
            self.group_size = 4
            self.max_new = 128
            self.eval_every = 3
            self.eval_limit = self.eval_limit or 4
            self.synthetic_reward = True


def build_carrier(cfg, flex, out_dir):
    if cfg.carrier == "softprefix":
        seed_path = ""
        if cfg.prefix_init == "seed":
            from kvskill.seed_init import resolve_seed
            seed_path, kind = resolve_seed(cfg.bench)
            print(f"[ablation] prefix seed text: {kind}\t{seed_path}",
                  flush=True)
        return SoftPrefixCarrier(flex, n_tokens=cfg.n_tokens,
                                 init=cfg.prefix_init,
                                 init_std=cfg.prefix_std, seed=cfg.seed,
                                 seed_text_path=seed_path)
    if cfg.carrier == "lora":
        return LoRACarrier(flex, rank=cfg.rank, alpha=cfg.lora_alpha,
                           seed=cfg.seed)
    if cfg.carrier == "prefixkv":
        seed_path = ""
        if cfg.prefix_init == "text":
            from kvskill.seed_init import resolve_seed
            seed_path, kind = resolve_seed(cfg.bench)
            print(f"[ablation] prefixkv seed text: {kind}\t{seed_path}",
                  flush=True)
        return PrefixKVCarrier(flex, plen=cfg.plen,
                               init=cfg.prefix_init,
                               init_std=cfg.prefix_std, seed=cfg.seed,
                               seed_text_path=seed_path)
    if cfg.carrier == "KV-Skill":
        path = cfg.artifact_path
        if not path:

            from kvskill.init_theta import build_theta
            path = str(Path(out_dir) / f"theta0-r{cfg.r}")
            build_theta(path, model_name=cfg.model_name, d_s=cfg.d_s,
                            r=cfg.r, seed=0)
        return SkillCarrier(flex, path, seed=cfg.seed,
                                gb_lr=cfg.op_gb_lr)
    raise ValueError(f"unknown --carrier {cfg.carrier!r} "
                     "(softprefix|lora|prefixkv|KV-Skill)")


class AblationTrainer:

    def __init__(self, cfg: AblationConfig, *, flex=None, task=None,
                 carrier=None):
        self.cfg = cfg
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        self.rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        assert cfg.temperature == 1.0, \
            "GRPO ratios assume sampling temperature 1.0"

        if task is None:
            from kvskill.rl.tasks import get_task
            assert cfg.bench in BENCHES, \
                f"ablation trainer covers the single-turn cells {BENCHES}, got {cfg.bench!r}"
            task = get_task(cfg.bench)
        self.task = task
        self._cut = (cut_at_answer
                     if getattr(self.task, "cut_first_answer", True)
                     else (lambda t: t))
        self.mm = bool(getattr(self.task, "is_multimodal", False))
        if self.mm and cfg.max_prompt_tokens == AblationConfig.max_prompt_tokens:
            cfg.max_prompt_tokens = MAX_PROMPT_TOKENS.get(cfg.bench,
                                                          cfg.max_prompt_tokens)
            print(f"[ablation] {cfg.bench}: max_prompt_tokens -> "
                  f"{cfg.max_prompt_tokens} (once the image is expanded the prompt "
                  f"can reach 16k)", flush=True)
        if flex is None:
            from kvskill.dims import FlexAuto
            flex = FlexAuto(cfg.model_name, multimodal=self.mm)
        self.flex = flex
        self._mm_cache: dict = {}
        self.tokenizer = flex.tokenizer

        from kvskill.chat import is_harmony, stop_token_ids
        self.eos_ids = stop_token_ids(
            self.tokenizer, getattr(self.flex.model, "generation_config", None))
        self.pad_id = self.tokenizer.pad_token_id or next(iter(self.eos_ids))
        self.harmony = is_harmony(self.tokenizer)

        self.carrier = carrier if carrier is not None else self._build_carrier()
        if self.mm:
            from kvskill.ablation.mm_bridge import MMCarrier
            self.carrier = MMCarrier(self.flex, self.carrier,
                                     chunk=cfg.mm_rollout_chunk or cfg.group_size)
            print(f"[ablation] multimodal: MMCarrier(rollout chunk="
                  f"{self.carrier.chunk}, eval face chunk={self.carrier.eval_chunk})",
                  flush=True)
        n = self.carrier.num_trainable()
        print(f"[ablation] carrier={self.carrier.name} bench={cfg.bench} "
              f"model={cfg.model_name} trainable={n:,} ({n/1e6:.3f}M)", flush=True)

        self.train_max_new = cfg.max_new or TRAIN_MAXNEW.get(cfg.bench)
        assert self.train_max_new, \
            f"--max_new required for bench {cfg.bench!r} (no registered face)"
        vm = cfg.eval_max_new or VAL_MAXNEW.get(cfg.bench, 0)
        self.val_max_new = vm or self.train_max_new
        print(f"[ablation] training face: thinking=OFF temperature={cfg.temperature} "
              f"max_new={self.train_max_new} max_prompt_tokens="
              f"{cfg.max_prompt_tokens} | val face: greedy "
              f"max_new={self.val_max_new}"
              + (f" | metric: {getattr(self.task, 'name', cfg.bench)} metric"
                 + (" + hard" if hasattr(self.task, "hard_metric") else "")
                 if self.mm else ""), flush=True)

        self.opt = torch.optim.AdamW(self.carrier.param_groups(cfg.lr),
                                     weight_decay=0.0)
        if cfg.grad_checkpoint:
            self.flex.text_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            print("[ablation] gradient checkpointing ON (learner forward)",
                  flush=True)

        self._audited = False
        self.metrics_f = open(self.out / "metrics.jsonl", "a")
        self.best_val = -1.0
        self.last_eval: dict = {}

    def _build_carrier(self):
        return build_carrier(self.cfg, self.flex, self.out)


    def _prompt(self, item, enforce_cap=True):
        cap = self.cfg.max_prompt_tokens if enforce_cap else None
        if self.mm:
            from kvskill.ablation.mm_bridge import build_prompt
            return build_prompt(self.flex, self.task, item, max_tokens=cap)
        from kvskill.chat import tokenize_prompt
        return tokenize_prompt(
            self.tokenizer, self.task.build_messages(item),
            enable_thinking=False, max_tokens=cap)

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

    def _lp(self, prompts, responses, *, grad, want_entropy=False, ref=False):
        return self.carrier.logprobs(prompts, responses, self.pad_id,
                                     grad=grad, want_entropy=want_entropy,
                                     grad_checkpoint=self.cfg.grad_checkpoint,
                                     ref=ref)


    def train_step(self, step):
        from kvskill.chat import PromptTooLongError
        cfg = self.cfg
        idxs = self.rng.sample(range(len(self.task.train_items)),
                               min(cfg.pps, len(self.task.train_items)))
        prompt_ids, items = [], []
        for i in idxs:
            try:
                prompt_ids.append(self._train_prompt(i))
                items.append(self.task.train_items[i])
            except PromptTooLongError as e:
                print(f"[warn] skip over-long prompt ({e})", flush=True)
        if not items:
            return {"step": step, "skipped": True,
                    "reason": "all_prompts_filtered"}

        G = cfg.group_size
        flat_p = [p for p in prompt_ids for _ in range(G)]
        flat_it = [it for it in items for _ in range(G)]
        t0 = time.time()
        resp = self.carrier.generate(flat_p, eos_ids=self.eos_ids,
                                     pad_id=self.pad_id,
                                     max_new_tokens=self.train_max_new,
                                     temperature=cfg.temperature,
                                     chunk=cfg.rollout_chunk)
        t_roll = time.time() - t0

        rewards = torch.tensor([
            self.task.reward(self._cut(decode_for_reward(
                self.tokenizer, r, harmony=self.harmony)), it)
            for r, it in zip(resp, flat_it)])
        reward_mean_real = float(rewards.mean())
        if cfg.synthetic_reward:
            rewards = torch.tensor([float(self.rng.random() < 0.5)
                                    for _ in resp])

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
        if not keep_idx:
            stats["skipped"] = True
            stats.update(self.carrier.stats())
            return stats

        k_p = [flat_p[i] for i in keep_idx]
        k_r = [resp[i] for i in keep_idx]
        n_seqs = len(k_p)
        use_kl = cfg.beta_kl > 0
        ref_lp = []
        if use_kl:
            for mb_p, mb_r in self._micro(k_p, k_r):
                lp = self._lp(mb_p, mb_r, grad=False, ref=True)
                off = 0
                for r in mb_r:
                    ref_lp.append(lp[off:off + len(r)].detach())
                    off += len(r)

        self.opt.zero_grad(set_to_none=True)
        t0 = time.time()
        loss_stats, kl_sum, kl_n = {}, 0.0, 0
        for mb in self._micro(k_p, k_r, ref_lp if use_kl else [None] * n_seqs,
                              list(range(n_seqs))):
            mb_p, mb_r, mb_ref, mb_ix = mb
            m = len(mb_p)
            if cfg.beta_ent > 0:
                new_lp, new_ent = self._lp(mb_p, mb_r, grad=True,
                                           want_entropy=True)
            else:
                new_lp = self._lp(mb_p, mb_r, grad=True)

            olds = new_lp.detach()
            advs = torch.cat([torch.full((len(mb_r[j]),), adv_seq[mb_ix[j]])
                              for j in range(m)]).to(self.flex.device)
            w = torch.cat([torch.full((len(mb_r[j]),),
                                      1.0 / (len(mb_r[j]) * n_seqs))
                           for j in range(m)]).to(self.flex.device)
            loss, s = grpo_clip_loss(new_lp, olds, advs, w,
                                     cfg.eps_low, cfg.eps_high)
            if cfg.beta_ent > 0:
                loss = loss - cfg.beta_ent * (new_ent * w).sum()
                s["loss_entropy"] = float(new_ent.detach().mean())
            if use_kl:
                refs = torch.cat([r for r in mb_ref]).to(self.flex.device)
                kl = k3_kl(new_lp, refs)
                loss = loss + cfg.beta_kl * (kl * w).sum()
                kl_sum += float(kl.mean()) * len(kl)
                kl_n += len(kl)
            loss.backward()
            if not self._audited:
                self._audited = True
                own = {id(p) for p in self.carrier.trainable()}
                stats["base_params_with_grad"] = sum(
                    1 for p in self.flex.model.parameters()
                    if p.grad is not None and id(p) not in own)
            loss_stats = s
        gmax = self.carrier.clip_grads_(cfg.row_clip)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        stats.update(loss_stats)
        stats.update(kl_ref=kl_sum / max(1, kl_n), grad_max=gmax,
                     t_learn=time.time() - t0)
        if torch.cuda.is_available():
            stats["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        stats.update(self.carrier.stats())
        return stats


    @torch.no_grad()
    def evaluate(self, split=None, dump_path=None, max_new=None):
        cfg = self.cfg
        split = split or cfg.eval_split
        if split == "test" and not hasattr(self.task, "test_items"):
            raise RuntimeError("task has no test_items — refusing to score "
                               "val as test")
        pool = {"train": self.task.train_items, "val": self.task.val_items,
                "test": getattr(self.task, "test_items", None)}[split]
        items = pool[:4] if cfg.smoke else pool
        if cfg.eval_limit:
            items = items[: cfg.eval_limit]
        max_new = max_new or self.val_max_new


        prompts = ([(lambda it=it: self._prompt(it, enforce_cap=False))
                    for it in items] if self.mm
                   else [self._prompt(it, enforce_cap=False) for it in items])
        resp = self.carrier.generate(prompts, eos_ids=self.eos_ids,
                                     pad_id=self.pad_id,
                                     max_new_tokens=max_new, temperature=0.0,
                                     chunk=cfg.rollout_chunk)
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
        self.carrier.save(self.out / f"artifact-{tag}", step=step,
                          extra={"bench": self.cfg.bench,
                                 "ablation_lr": self.cfg.lr,
                                 "ablation_seed": self.cfg.seed})

    def run(self):
        cfg = self.cfg
        v0 = self.evaluate()
        print(f"[eval] step=0 val_em={v0:.4f} (carrier init)", flush=True)
        self._log({"step": 0, "val_em": v0, "tag": "init"})
        for step in range(1, cfg.steps + 1):
            stats = self.train_step(step)
            self._log(stats)
            print(f"[step {step}] " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in stats.items() if k != "step"), flush=True)
            if step % cfg.eval_every == 0:
                em = self.evaluate()
                extra = ({"val_hard": self.last_eval["hard"]}
                         if "hard" in self.last_eval else {})
                self._log({"step": step, "val_em": em, **extra})
                print(f"[eval] step={step} val_em={em:.4f}"
                      + (f" val_hard={extra['val_hard']:.4f}" if extra else ""),
                      flush=True)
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
    for f in AblationConfig.__dataclass_fields__.values():
        if f.type in (bool, "bool"):
            ap.add_argument(f"--{f.name}", action="store_true")
        else:
            ap.add_argument(f"--{f.name}", type=type(f.default),
                            default=f.default)
    a = ap.parse_args()
    cfg = AblationConfig(**vars(a))
    assert cfg.out_dir, "--out_dir required"
    AblationTrainer(cfg).run()


if __name__ == "__main__":
    main()
