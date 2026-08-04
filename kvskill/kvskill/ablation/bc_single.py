"""Behaviour-cloning (BC) trainer on single-turn benchmarks: teacher-forced."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

import kvskill
from kvskill.ablation.grpo_hf import (
    BENCHES,
    MAX_PROMPT_TOKENS,
    TRAIN_MAXNEW,
    build_carrier,
)
from kvskill.runtime import cut_at_answer, decode_for_reward


BC_MAX_TARGET = {"searchqa": 64, "livemath": 16, "docvqa": 64}


def gold_answer_text(bench: str, item: dict) -> str:
    if bench in ("searchqa", "docvqa"):
        answers = item.get("answers") or []
        return str(answers[0] if answers else item.get("answer", "")).strip()
    if bench == "livemath":
        return str((item.get("correct_choice") or {}).get("label", "")).strip()
    raise ValueError(f"bc gold target undefined for bench {bench!r} "
                     f"(known: searchqa|livemath|docvqa)")


def gold_target_text(bench: str, item: dict) -> str:
    return f"<answer>{gold_answer_text(bench, item)}</answer>"


def encode_text(tokenizer, text: str) -> list[int]:
    out = tokenizer(text, add_special_tokens=False)
    ids = out["input_ids"] if hasattr(out, "__getitem__") and not isinstance(
        out, (list, tuple)) else out
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(t) for t in ids]


def render_gold_target(tokenizer, bench: str, item: dict, *, eos_id: int,
                       max_target_tokens: int) -> tuple[list[int], bool]:
    body = encode_text(tokenizer, gold_target_text(bench, item))
    cut = False
    if max_target_tokens and len(body) > max_target_tokens - 1:
        body = body[: max_target_tokens - 1]
        cut = True
    return body + [int(eos_id)], cut


def score_target(task, tokenizer, ids, item, *, harmony: bool) -> float:
    text = decode_for_reward(tokenizer, list(ids), harmony=harmony)
    if getattr(task, "cut_first_answer", True):
        text = cut_at_answer(text)
    return float(task.metric(text, item))


@dataclass
class BCConfig:
    carrier: str = "KV-Skill"
    bench: str = "searchqa"
    model_name: str = "Qwen/Qwen3.6-35B-A3B"
    out_dir: str = ""
    bc_mode: str = "gold"
    epochs: int = 3
    batch_turns: int = 8
    micro_seqs: int = 1
    lr: float = 1e-3
    op_gb_lr: float = 1e-3
    row_clip: float = 1.0
    max_prompt_tokens: int = 3072
    max_target_tokens: int = 0
    holdout_frac: float = 0.1
    verify_min: float = 0.999
    verify_max_drop: float = 0.05
    max_items: int = 0
    max_steps_per_epoch: int = 0
    log_every: int = 10
    seed: int = 42
    grad_checkpoint: bool = False
    smoke: bool = False

    n_tokens: int = 32
    prefix_init: str = "random"
    prefix_std: float = 0.02
    rank: int = 8
    lora_alpha: float = 0.0
    plen: int = -1
    artifact_path: str = ""
    d_s: int = 256
    r: int = 32
    mm_rollout_chunk: int = 0
    mm_cache_items: int = 32

    rs_group: int = 4
    rs_temperature: float = 1.0
    rs_max_new: int = 0
    rs_threshold: float = 1.0
    rs_max_keep: int = 1
    rs_chunk: int = 32

    def __post_init__(self):
        if self.smoke:
            self.epochs = 1
            self.max_items = self.max_items or 8
            self.batch_turns = min(self.batch_turns, 2)
            self.max_steps_per_epoch = self.max_steps_per_epoch or 2
            self.holdout_frac = 0.25
            self.rs_group = min(self.rs_group, 2)
            self.rs_max_new = self.rs_max_new or 64


class BCTrainer:

    def __init__(self, cfg: BCConfig, *, flex=None, task=None, carrier=None):
        self.cfg = cfg
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        self.rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        assert cfg.bc_mode in ("gold", "reject"), \
            f"--bc_mode gold|reject, got {cfg.bc_mode!r}"

        if task is None:
            from kvskill.rl.tasks import get_task
            assert cfg.bench in BENCHES, \
                f"bc_single covers the single-turn cells {BENCHES}, got {cfg.bench!r}"
            task = get_task(cfg.bench)
        self.task = task
        self.mm = bool(getattr(task, "is_multimodal", False))
        if self.mm and cfg.max_prompt_tokens == BCConfig.max_prompt_tokens:
            cfg.max_prompt_tokens = MAX_PROMPT_TOKENS.get(cfg.bench,
                                                          cfg.max_prompt_tokens)
            print(f"[bc] {cfg.bench}: max_prompt_tokens -> "
                  f"{cfg.max_prompt_tokens} (once images are expanded the prompt can reach 16k)", flush=True)
        if flex is None:
            from kvskill.dims import FlexAuto
            flex = FlexAuto(cfg.model_name, multimodal=self.mm)
        self.flex = flex
        self.tokenizer = flex.tokenizer
        self._mm_cache: dict = {}

        from kvskill.chat import is_harmony, stop_token_ids
        self.eos_ids = stop_token_ids(
            self.tokenizer, getattr(self.flex.model, "generation_config", None))
        self.pad_id = self.tokenizer.pad_token_id or next(iter(self.eos_ids))
        self.harmony = is_harmony(self.tokenizer)
        assert not (self.harmony and cfg.bc_mode == "gold"), (
            "the harmony (gpt-oss) response face carries channel markers, so the gold "
            "target cannot simply be <answer>...</answer>; for this cell use "
            "--bc_mode reject (sampled responses naturally carry the face)")
        eid = self.tokenizer.eos_token_id
        self.eos_id = int(eid) if eid is not None else min(self.eos_ids)
        assert self.eos_id in self.eos_ids, (self.eos_id, self.eos_ids)

        self.carrier = carrier if carrier is not None else build_carrier(
            cfg, self.flex, self.out)
        if self.mm:
            from kvskill.ablation.mm_bridge import MMCarrier
            self.carrier = MMCarrier(
                self.flex, self.carrier,
                chunk=cfg.mm_rollout_chunk or cfg.rs_group)
        n = self.carrier.num_trainable()
        print(f"[bc] carrier={self.carrier.name} bench={cfg.bench} "
              f"model={cfg.model_name} mode={cfg.bc_mode} "
              f"trainable={n:,} ({n/1e6:.3f}M)", flush=True)

        self.max_target = cfg.max_target_tokens or BC_MAX_TARGET.get(cfg.bench, 64)
        self.rs_max_new = cfg.rs_max_new or TRAIN_MAXNEW.get(cfg.bench, 512)
        face = (f"teacher-forced (BC has no sampling temperature) max_target_tokens={self.max_target}"
                if cfg.bc_mode == "gold" else
                f"rejection sampling temperature={cfg.rs_temperature} "
                f"max_new={self.rs_max_new} G={cfg.rs_group} "
                f"threshold={cfg.rs_threshold}")
        print(f"[bc] training face: thinking=OFF prompt_cap={cfg.max_prompt_tokens} | "
              f"{face} | eval face is not touched here, handed off to eval_hf.py", flush=True)

        self.opt = torch.optim.AdamW(self.carrier.param_groups(cfg.lr),
                                     weight_decay=0.0)
        if cfg.grad_checkpoint:
            self.flex.text_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            print("[bc] gradient checkpointing ON (learner forward)", flush=True)
        self._audited = False
        self.log_rows: list[dict] = []


    def _prompt(self, item, enforce_cap=True):
        cap = self.cfg.max_prompt_tokens if enforce_cap else None
        if self.mm:
            from kvskill.ablation.mm_bridge import build_prompt
            return build_prompt(self.flex, self.task, item, max_tokens=cap)
        from kvskill.chat import tokenize_prompt
        return tokenize_prompt(self.tokenizer, self.task.build_messages(item),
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


    def build_pairs(self):
        cfg = self.cfg
        n_items = len(self.task.train_items)
        idxs = list(range(n_items))
        if cfg.max_items:
            idxs = idxs[: cfg.max_items]
        stats = {"n_items": len(idxs), "mode": cfg.bc_mode}
        if cfg.bc_mode == "gold":
            pairs, stats2 = self._gold_pairs(idxs)
        else:
            pairs, stats2 = self._reject_pairs(idxs)
        stats.update(stats2)


        hold_ids: set[int] = set()
        item_ids = sorted({i for i, _ in pairs})
        if cfg.holdout_frac > 0 and len(item_ids) > 1:
            shuffled = list(item_ids)
            random.Random(cfg.seed).shuffle(shuffled)
            k = max(1, int(round(cfg.holdout_frac * len(shuffled))))
            hold_ids = set(shuffled[:k])
        train = [p for p in pairs if p[0] not in hold_ids]
        hold = [p for p in pairs if p[0] in hold_ids]
        stats.update(n_train=len(train), n_holdout=len(hold),
                     holdout_items=sorted(hold_ids), holdout_frac=cfg.holdout_frac)
        tl = sorted(len(t) for _, t in pairs) or [0]
        stats["target_len"] = {"median": tl[len(tl) // 2], "max": tl[-1]}
        return train, hold, stats

    def _gold_pairs(self, idxs):
        cfg = self.cfg
        pairs, bad, truncated = [], [], 0
        for i in idxs:
            item = self.task.train_items[i]
            ids, cut = render_gold_target(self.tokenizer, cfg.bench, item,
                                          eos_id=self.eos_id,
                                          max_target_tokens=self.max_target)
            truncated += int(cut)
            s = score_target(self.task, self.tokenizer, ids, item,
                             harmony=self.harmony)
            if s < cfg.verify_min:
                bad.append((item.get("id"), round(s, 4),
                            gold_target_text(cfg.bench, item)[:80]))
                continue
            pairs.append((i, ids))
        frac = len(bad) / max(1, len(idxs))
        print(f"[bc] gold scoring-convention gate: {len(pairs)}/{len(idxs)} targets judged "
              f">={cfg.verify_min} by {getattr(self.task, 'name', cfg.bench)}'s own metric "
              f"(dropped {len(bad)} = {100*frac:.2f}%; "
              f"body truncated {truncated})", flush=True)
        if bad[:3]:
            print(f"[bc]   dropped examples: {bad[:3]}", flush=True)
        assert frac <= cfg.verify_max_drop, (
            f"gold rendering is not self-consistent with the scoring convention: "
            f"{100*frac:.2f}% of targets fail {cfg.bench}'s verifier "
            f"(limit {100*cfg.verify_max_drop:.2f}%) -- "
            f"fix the rendering first, do not run with this")
        return pairs, {"verify_dropped": len(bad), "verify_drop_frac": frac,
                       "truncated": truncated,
                       "verify_min": cfg.verify_min}

    def _reject_pairs(self, idxs):
        cfg = self.cfg
        G = cfg.rs_group
        pairs, kept_items, n_sampled, n_ok = [], 0, 0, 0
        chunk = max(1, cfg.rs_chunk)
        for lo in range(0, len(idxs), max(1, chunk // max(1, G))):
            batch = idxs[lo: lo + max(1, chunk // max(1, G))]
            rows, keep_i = [], []
            for i in batch:
                try:
                    p = self._train_prompt(i)
                except Exception as e:
                    print(f"[bc][reject] skip item {i}: {e}", flush=True)
                    continue
                rows.extend([p] * G)
                keep_i.append(i)
            if not rows:
                continue
            resp = self.carrier.generate(rows, eos_ids=self.eos_ids,
                                         pad_id=self.pad_id,
                                         max_new_tokens=self.rs_max_new,
                                         temperature=cfg.rs_temperature,
                                         chunk=chunk)
            n_sampled += len(resp)
            for j, i in enumerate(keep_i):
                item = self.task.train_items[i]
                cands = []
                for r in resp[j * G:(j + 1) * G]:
                    if not r:
                        continue
                    s = score_target(self.task, self.tokenizer, r, item,
                                     harmony=self.harmony)
                    if s >= cfg.rs_threshold:
                        cands.append((len(r), list(r) + [self.eos_id]))
                cands.sort(key=lambda t: t[0])
                n_ok += len(cands)
                if cands:
                    kept_items += 1
                for _, ids in cands[: max(1, cfg.rs_max_keep)]:
                    pairs.append((i, ids))
            print(f"[bc][reject] {min(lo + len(batch), len(idxs))}/{len(idxs)} items, "
                  f"{len(pairs)} targets so far", flush=True)
        print(f"[bc] rejection sampling: {kept_items}/{len(idxs)} items got at least one correct response; "
              f"{n_ok}/{n_sampled} samples passed the threshold => {len(pairs)} targets", flush=True)
        assert pairs, ("rejection sampling left no targets at all -- threshold too high or max_new too small")
        return pairs, {"rs_group": G, "rs_sampled": n_sampled, "rs_passed": n_ok,
                       "rs_items_with_target": kept_items,
                       "rs_threshold": cfg.rs_threshold,
                       "rs_max_new": self.rs_max_new,
                       "rs_temperature": cfg.rs_temperature}


    def _materialize(self, batch):
        prompts, resps, dropped = [], [], []
        for i, t in batch:
            try:
                prompts.append(self._train_prompt(i))
                resps.append(list(t))
            except Exception as e:
                dropped.append((i, str(e)))
        return prompts, resps, dropped

    def batch_nll(self, batch, *, grad: bool):
        prompts, resps, dropped = self._materialize(batch)
        if not prompts:
            return None, 0, dropped
        lp = self.carrier.logprobs(prompts, resps, self.pad_id, grad=grad,
                                   grad_checkpoint=self.cfg.grad_checkpoint)
        return -lp.sum(), int(lp.numel()), dropped

    @torch.no_grad()
    def evaluate_ce(self, pairs) -> float:
        tot, n = 0.0, 0
        m = max(1, self.cfg.micro_seqs)
        for i in range(0, len(pairs), m):
            nll, k, _ = self.batch_nll(pairs[i:i + m], grad=False)
            if nll is None:
                continue
            tot += float(nll)
            n += k
        return tot / max(1, n)


    def run(self):
        cfg = self.cfg
        t_all = time.time()
        train_pairs, hold_pairs, stats = self.build_pairs()
        assert train_pairs, "no trainable samples"
        print(f"[bc] pairs: train={len(train_pairs)} holdout={len(hold_pairs)} "
              f"target_len med={stats['target_len']['median']} "
              f"max={stats['target_len']['max']}", flush=True)

        ce0 = None
        if hold_pairs:
            ce0 = self.evaluate_ce(hold_pairs)
            print(f"[bc] theta^0 holdout CE = {ce0:.4f} ({len(hold_pairs)} pairs; "
                  f"carrier is at its starting point => on KV-Skill at V=0 this is exactly the bare base model's CE)",
                  flush=True)

        rng = random.Random(cfg.seed + 1)
        n_b = (len(train_pairs) + cfg.batch_turns - 1) // cfg.batch_turns
        if cfg.max_steps_per_epoch:
            n_b = min(n_b, cfg.max_steps_per_epoch)
        ce_tr_ep, ce_ho_ep = [], []
        for epoch in range(1, cfg.epochs + 1):
            order = list(range(len(train_pairs)))
            rng.shuffle(order)
            ep_nll, ep_tok, gmax_ep, t0 = 0.0, 0, 0.0, time.time()
            n_dropped = 0
            for bi in range(n_b):
                ids = order[bi * cfg.batch_turns:(bi + 1) * cfg.batch_turns]
                batch = [train_pairs[i] for i in ids]
                if not batch:
                    continue
                self.opt.zero_grad(set_to_none=True)
                n_tok = max(1, sum(len(t) for _, t in batch))
                m = max(1, cfg.micro_seqs)
                for mi in range(0, len(batch), m):
                    nll, k, dropped = self.batch_nll(batch[mi:mi + m], grad=True)
                    n_dropped += len(dropped)
                    if nll is None:
                        continue
                    (nll / n_tok).backward()
                    ep_nll += float(nll.detach())
                    ep_tok += k
                    if not self._audited:
                        self._audited = True
                        own = {id(p) for p in self.carrier.trainable()}
                        n_base = sum(1 for p in self.flex.model.parameters()
                                     if p.grad is not None and id(p) not in own)
                        print(f"[bc] gradient audit: base_params_with_grad={n_base} "
                              f"(must be 0)", flush=True)
                        assert n_base == 0, \
                            f"gradient leaked into {n_base} base parameters -- base must stay frozen throughout"
                gmax = self.carrier.clip_grads_(cfg.row_clip)
                gmax_ep = max(gmax_ep, gmax)
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                if cfg.log_every and (bi + 1) % cfg.log_every == 0:
                    row = {"epoch": epoch, "batch": bi + 1, "n_batches": n_b,
                           "ce_running": round(ep_nll / max(1, ep_tok), 4),
                           "grad_max": round(gmax, 4),
                           "tok_per_s": round(ep_tok / max(1e-9, time.time() - t0), 1)}
                    row.update({k_: v for k_, v in self.carrier.stats().items()
                                if isinstance(v, (int, float))})
                    self.log_rows.append(row)
                    print(f"[bc][ep {epoch} {bi+1}/{n_b}] " + " ".join(
                        f"{k_}={v_}" for k_, v_ in row.items()
                        if k_ not in ("epoch", "batch", "n_batches")), flush=True)
            ce_tr = ep_nll / max(1, ep_tok)
            ce_tr_ep.append(ce_tr)
            ce_ho = self.evaluate_ce(hold_pairs) if hold_pairs else None
            ce_ho_ep.append(ce_ho)
            row = {"epoch": epoch, "ce_train": round(ce_tr, 4),
                   "ce_holdout": None if ce_ho is None else round(ce_ho, 4),
                   "ce_holdout_theta0": None if ce0 is None else round(ce0, 4),
                   "grad_max_epoch": round(gmax_ep, 4),
                   "dropped_prompts": n_dropped,
                   "t_epoch": round(time.time() - t0, 1)}
            row.update(self.carrier.stats())
            if torch.cuda.is_available():
                row["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                torch.cuda.empty_cache()
            self.log_rows.append(row)
            print("[bc][epoch %d] " % epoch + " ".join(
                f"{k_}={v_}" for k_, v_ in row.items()), flush=True)
            self.save("last", epoch, stats, ce_tr_ep, ce_ho_ep, ce0,
                      t_all=time.time() - t_all)


        ce_tr, ce_ho = ce_tr_ep[-1], ce_ho_ep[-1]
        gate = {"ce_train": ce_tr, "ce_holdout": ce_ho,
                "ce_holdout_theta0": ce0, "passed": True, "warnings": []}
        if ce_ho is not None and ce0 is not None and ce_ho >= ce0:
            w = (f"holdout CE {ce_ho:.4f} did not drop below theta^0's {ce0:.4f} -- BC did not "
                 f"get better on unseen items, so this artifact cannot be said to have learned the skill")
            gate["passed"] = False
            gate["warnings"].append(w)
            print(f"[bc]  {w}", flush=True)
        if ce_ho is not None and (ce_ho - ce_tr > 0.25 or ce_ho > 1.5 * ce_tr):
            w = (f"holdout CE {ce_ho:.4f} >> train CE {ce_tr:.4f} "
                 f"(gap {ce_ho - ce_tr:+.4f}): memorizing training items rather than "
                 f"learning the format/skill -- consider fewer epochs / a smaller lr")
            gate["warnings"].append(w)
            print(f"[bc]  {w}", flush=True)
        if gate["passed"] and not gate["warnings"]:
            print("[bc] disaster gate passed: holdout CE is below theta^0's and on the same order of magnitude as train CE",
                  flush=True)

        self.save("last", cfg.epochs, stats, ce_tr_ep, ce_ho_ep, ce0, gate=gate,
                  t_all=time.time() - t_all)
        with open(self.out / "bc_log.jsonl", "w") as f:
            for row in self.log_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[bc][done] ce_train={ce_tr:.4f} "
              f"ce_holdout={'n/a' if ce_ho is None else f'{ce_ho:.4f}'} "
              f"θ⁰_holdout={'n/a' if ce0 is None else f'{ce0:.4f}'} "
              f"-> {self.out / 'artifact-last'}", flush=True)
        return gate


    def bc_meta(self, stats, ce_tr_ep, ce_ho_ep, ce0, gate, t_all) -> dict:
        cfg = self.cfg
        return {
            "trainer": "kvskill.ablation.bc_single",
            "signal": "behaviour-cloning (token-mean CE on response tokens)",
            "bc_mode": cfg.bc_mode,
            "bench": cfg.bench, "carrier": self.carrier.name,
            "base_model": cfg.model_name,
            "n_trainable": int(self.carrier.num_trainable()),
            "epochs": cfg.epochs, "lr": cfg.lr, "op_gb_lr": cfg.op_gb_lr,
            "batch_turns": cfg.batch_turns, "micro_seqs": cfg.micro_seqs,
            "row_clip": cfg.row_clip, "seed": cfg.seed,
            "grad_checkpoint": bool(cfg.grad_checkpoint),
            "max_prompt_tokens": cfg.max_prompt_tokens,
            "max_target_tokens": self.max_target,
            "start_artifact": cfg.artifact_path,
            "carrier_knobs": {"n_tokens": cfg.n_tokens, "rank": cfg.rank,
                              "plen": cfg.plen, "prefix_init": cfg.prefix_init,
                              "d_s": cfg.d_s, "r": cfg.r},
            "target_recipe": (
                "gold answer rendered as <answer>…</answer> + EOS, byte-aligned "
                "with SoftSkill's build_{searchqa,livemath,docvqa}_target "
                "(third_party/SoftSkill/skillopt/softprefix/data.py); every "
                "rendered target is asserted to score >= verify_min under the "
                "benchmark's OWN metric through the eval decode/cut path"
                if cfg.bc_mode == "gold" else
                "rejection sampling from the SAME frozen base (no external "
                "teacher), filtered by the benchmark's own verifier"),
            "train_face": {"thinking": False, "teacher_forced": cfg.bc_mode == "gold",
                           "sampling_temperature": (None if cfg.bc_mode == "gold"
                                                    else cfg.rs_temperature),
                           "sampling_max_new": (None if cfg.bc_mode == "gold"
                                                else self.rs_max_new)},
            "ce_train_per_epoch": [round(c, 6) for c in ce_tr_ep],
            "ce_holdout_per_epoch": [None if c is None else round(c, 6)
                                     for c in ce_ho_ep],
            "ce_holdout_theta0": None if ce0 is None else round(ce0, 6),
            "disaster_gate": gate,
            "data_stats": stats,
            "t_total_s": round(t_all, 1),
            "single_run": True,
        }

    def save(self, tag, epoch, stats, ce_tr_ep, ce_ho_ep, ce0, *, gate=None,
             t_all=0.0):
        path = self.out / f"artifact-{tag}"
        self.carrier.save(path, step=epoch,
                          extra={"bench": self.cfg.bench,
                                 "ablation_lr": self.cfg.lr,
                                 "ablation_seed": self.cfg.seed})

        stamp_meta(path, stage="ablation-bc",
                   bc=self.bc_meta(stats, ce_tr_ep, ce_ho_ep, ce0,
                                   gate or {"passed": None}, t_all))


def stamp_meta(path, **updates) -> dict:
    p = Path(path) / "meta.json"
    meta = json.loads(p.read_text())
    meta.update(updates)
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Single-turn BC (behaviour cloning) trainer -- the training-signal axis of the ablation table")
    for f in BCConfig.__dataclass_fields__.values():
        if f.type in (bool, "bool"):
            ap.add_argument(f"--{f.name}", action="store_true")
        else:
            ap.add_argument(f"--{f.name}", type=type(f.default),
                            default=f.default)
    a = ap.parse_args(argv)
    cfg = BCConfig(**vars(a))
    assert cfg.out_dir, "--out_dir required"
    BCTrainer(cfg).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
