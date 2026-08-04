"""Stage-2: trains the interface to use a loaded KV-skill on a real task (SearchQA / GPQA), via SFT."""

from __future__ import annotations

import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvskill_registration.config import Config
from kvskill_registration.data import load_skills
from kvskill_registration.derive import derive_skill, injection_layers
from kvskill_registration.injector import ExternalSkillInjector
from kvskill_registration.interface import ModelInterface
from kvskill_registration.skill import KVSkill
from kvskill_registration.tasks import DATASET_LOADERS, gold_target_text
from kvskill_registration.scorers import searchqa_metrics, mcq_is_correct, extract_answer, has_answer_tag

_DTYPE = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _text_cfg(model):
    return model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config


def _to_ids(x, device):
    ids = x if isinstance(x, torch.Tensor) else (x.input_ids if hasattr(x, "input_ids") else x["input_ids"])
    return (ids if ids.dim() == 2 else ids.unsqueeze(0)).to(device)


class Stage2Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device(cfg.backbone.device)
        self.rng = random.Random(cfg.train.seed)
        torch.manual_seed(cfg.train.seed)

        self.tok = AutoTokenizer.from_pretrained(cfg.backbone.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.backbone.model_name, dtype=_DTYPE[cfg.backbone.dtype]).to(self.device)
        self.model.eval().requires_grad_(False)

        self.layers = injection_layers(self.model, cfg.skill.depths)
        d_m = _text_cfg(self.model).hidden_size
        self.itf = ModelInterface(d_m, d_m, self.layers,
                                  gate_bias_init=cfg.interface.gate_bias_init,
                                  gain_init=cfg.interface.gain_init).to(self.device)
        self.inj = ExternalSkillInjector(self.model, self.itf, read_fp32=cfg.interface.read_fp32)
        if cfg.interface.init_ckpt:
            self.itf.load_state_dict(torch.load(cfg.interface.init_ckpt, map_location="cpu"))
            print(f"warm-start: CONTINUING interface from {cfg.interface.init_ckpt} (not a fresh restart)")

        t = cfg.task
        self.skill_text = open(t.skill_md).read()
        print(f"deriving primary '{t.name}' skill from {t.skill_md} "
              f"(cap {t.max_skill_tokens} slots) ...")
        self.skill = self._derive(self.skill_text, t.max_skill_tokens)

        dtexts = load_skills(t.distractor_path, 0)
        self.rng.shuffle(dtexts)
        self.distractors = [self._derive(x, t.max_skill_tokens) for x in dtexts[: t.n_distractors]]
        self.eval_distractors = [self._derive(x, t.max_skill_tokens)
                                 for x in dtexts[t.n_distractors: t.n_distractors + t.n_eval_distractors]]

        loader = DATASET_LOADERS[t.name]
        self.train_tasks = loader(t.data_dir, "train", max_context_chars=t.max_context_chars) \
            if t.name == "searchqa" else loader(t.data_dir, "train")
        val_split = "val" if t.name == "searchqa" else "test"
        try:
            self.val_tasks = loader(t.data_dir, val_split, max_context_chars=t.max_context_chars) \
                if t.name == "searchqa" else loader(t.data_dir, val_split)
        except FileNotFoundError:
            self.val_tasks = loader(t.data_dir, "test")
        print(f"tasks: {len(self.train_tasks)} train, {len(self.val_tasks)} eval "
              f"({len(self.distractors)} distractor skills); interface {self.itf.num_params():,} params")

    def _derive(self, text: str, max_tokens: int) -> KVSkill:
        return derive_skill(self.model, self.tok, text, self.layers, max_tokens).to("cpu", torch.float16)

    def _hard_system(self, task: dict) -> str:
        section = f"## Skill\n{self.skill_text.strip()}\n\n"
        sys = task["system"]
        return sys.replace("## Task Format", section + "## Task Format", 1) \
            if "## Task Format" in sys else section + sys

    def _example(self, task: dict, target: str | None, system: str | None = None):
        sys_content = task["system"] if system is None else system
        msgs = [{"role": "system", "content": sys_content}, {"role": "user", "content": task["prompt"]}]


        p = _to_ids(self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False, return_tensors="pt"), self.device)
        if target is None:
            return None, None, p
        a = _to_ids(self.tok(target, return_tensors="pt", add_special_tokens=False), self.device)
        ids = torch.cat([p, a], dim=1)
        labels = ids.clone()
        labels[:, : p.shape[1]] = -100
        return ids, labels, p


    def _score(self, task: dict, completion: str) -> float:
        if self.cfg.task.name == "searchqa":
            return searchqa_metrics(completion, task["answers"])["f1"]
        return mcq_is_correct(completion, task["choices"], task["correct_label"])

    @torch.no_grad()
    def _answer(self, task: dict, skill: KVSkill | None, hard: bool = False) -> str:

        self.inj.unload() if (skill is None or hard) else self.inj.load(skill)
        _, _, p = self._example(task, None, system=self._hard_system(task) if hard else None)
        max_new = self.cfg.task.eval_hard_max_new_tokens if hard else self.cfg.train.gen_max_new_tokens
        out = self.model.generate(input_ids=p, max_new_tokens=max_new, do_sample=False)
        return self.tok.decode(out[0, p.shape[1]:], skip_special_tokens=True)

    def evaluate(self, step: int) -> float:
        items = self.val_tasks[: self.cfg.task.eval_items]
        use_hard = self.cfg.task.eval_hard_skill
        sc = sw = sn = sh = 0.0
        tc = tw = tn = th = 0.0
        for i, task in enumerate(items):
            wrong = self.eval_distractors[i % len(self.eval_distractors)]
            gc = self._answer(task, self.skill); sc += self._score(task, gc); tc += has_answer_tag(gc)
            gw = self._answer(task, wrong);       sw += self._score(task, gw); tw += has_answer_tag(gw)
            gn = self._answer(task, None);        sn += self._score(task, gn); tn += has_answer_tag(gn)
            if use_hard:
                gh = self._answer(task, None, hard=True); sh += self._score(task, gh); th += has_answer_tag(gh)
        n = len(items)
        c, w, no, h = sc / n, sw / n, sn / n, sh / n
        metric = "F1" if self.cfg.task.name == "searchqa" else "acc"
        line = f"[eval {step}] {metric} correct={c:.4f} heldout-wrong={w:.4f} no-skill={no:.4f}"
        if use_hard:
            line += f" hard-skill={h:.4f}"
        line += f" | identity(c-wrong)={c - w:+.4f} lift(c-none)={c - no:+.4f}"
        if use_hard:
            rec = (c - no) / (h - no) if (h - no) > 1e-6 else float("nan")
            line += f" recovery(M_s vs text)={rec:.2f}"
        print(line + "  <- FUNCTIONAL")
        tags = f"  tag-rate correct={tc / n:.2f} wrong={tw / n:.2f} no-skill={tn / n:.2f}"
        if use_hard:
            tags += f" hard={th / n:.2f}"
        print(tags + "  (format-compliance; low no-skill tag-rate => the ~0 floor is truncation, not inability)")
        return c - w


    def train(self) -> None:
        c = self.cfg.train
        opt = torch.optim.AdamW(self.itf.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        os.makedirs(c.out_dir, exist_ok=True)
        best_path = os.path.join(c.out_dir, "interface_best.pt")
        best, best_step, since = float("-inf"), 0, 0
        self.evaluate(0)
        for step in range(1, c.steps + 1):
            opt.zero_grad()
            rec = con = 0.0
            for _ in range(c.batch_skills):
                task = self.train_tasks[self.rng.randrange(len(self.train_tasks))]
                target = gold_target_text(task, self.cfg.task.name)
                ids, labels, _ = self._example(task, target)


                self.inj.load(self.skill)
                self.inj.mag_terms.clear()
                ce_c = self.model(input_ids=ids, labels=labels).loss
                main = ce_c
                if c.mag_weight > 0 and self.inj.mag_terms:
                    main = main + c.mag_weight * torch.stack(self.inj.mag_terms).mean()
                (main / c.batch_skills).backward()
                ce_c_val = float(ce_c.detach())
                rec += ce_c_val / c.batch_skills
                if c.contrastive_weight > 0:
                    self.inj.load(self.distractors[self.rng.randrange(len(self.distractors))])
                    self.inj.mag_terms.clear()
                    ce_w = self.model(input_ids=ids, labels=labels).loss
                    con_t = torch.relu(c.contrastive_margin - (ce_w - ce_c_val))
                    (c.contrastive_weight * con_t / c.batch_skills).backward()
                    con += float(con_t.detach()) / c.batch_skills
            torch.nn.utils.clip_grad_norm_(self.itf.parameters(), 1.0)
            opt.step()
            if step % c.log_every == 0:
                print(f"[step {step}] answer CE={rec:.3f} contrast={con:.3f}")
            if step % c.eval_every == 0:
                lift = self.evaluate(step)
                if lift > best:
                    best, best_step, since = lift, step, 0
                    torch.save(self.itf.state_dict(), best_path)
                    print(f"  * new best lift {best:+.4f} @ step {step} (saved)")
                else:
                    since += 1
                    print(f"  lift not improved for {since} eval(s); best {best:+.4f} @ {best_step}")
                    if c.patience and since >= c.patience:
                        print(f"early stop (patience={c.patience})")
                        break
        print(f"BEST lift {best:+.4f} @ step {best_step} -> {best_path}")
