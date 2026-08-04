"""Matched-protocol eval over the real-benchmark suite, one shared generation budget."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from kvskill_registration.derive import derive_skill, injection_layers
from kvskill_registration.injector import ExternalSkillInjector
from kvskill_registration.lowrank import MODES as RANK_MODES, SkillSVD
from kvskill_registration.interface import ModelInterface
from kvskill_registration.skill import KVSkill
from kvskill_registration.tasks import DATASET_LOADERS
from kvskill_registration.backbone_utils import (is_gpt_oss, chat_template_kwargs,
                                        skip_special_on_decode, final_channel)
from kvskill_registration.scorers import (searchqa_metrics, mcq_is_correct, has_answer_tag,
                                hardmath_is_correct)

HUB = "Qwen/Qwen3.5-4B"
DEPTHS = [0.25, 0.5, 0.75, 1.0]

ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
TASKS = {
    "searchqa": (f"{ROOT}/KV_skill/data/searchqa_split", f"{ROOT}/SkillOpt/ckpt/searchqa/gpt5.5_skill.md"),
    "livemath": (f"{ROOT}/KV_skill/data/livemathematicianbench_split", f"{ROOT}/SkillOpt/ckpt/livemath/gpt5.5_skill.md"),
    "csqa": (f"{ROOT}/kvskill-registration/data/csqa_split", f"{ROOT}/kvskill-registration/data/skills/csqa_skill.md"),
    "openbookqa": (f"{ROOT}/kvskill-registration/data/openbookqa_split", f"{ROOT}/kvskill-registration/data/skills/openbookqa_skill.md"),
    "arc": (f"{ROOT}/kvskill-registration/data/arc_split", f"{ROOT}/kvskill-registration/data/skills/arc_skill.md"),
    "sciq": (f"{ROOT}/kvskill-registration/data/sciq_split", f"{ROOT}/kvskill-registration/data/skills/sciq_skill.md"),
    "qasc": (f"{ROOT}/kvskill-registration/data/qasc_split", f"{ROOT}/kvskill-registration/data/skills/qasc_skill.md"),
    "boolq": (f"{ROOT}/kvskill-registration/data/boolq_split", f"{ROOT}/kvskill-registration/data/skills/boolq_skill.md"),
    "gpqa": (f"{ROOT}/kvskill-registration/data/gpqa_split", f"{ROOT}/kvskill-registration/data/skills/gpqa_skill.md"),
    "aime": (f"{ROOT}/kvskill-registration/data/aime_split", f"{ROOT}/kvskill-registration/data/skills/aime_skill.md"),
    "jeebench": (f"{ROOT}/kvskill-registration/data/jeebench_split", f"{ROOT}/kvskill-registration/data/skills/jeebench_skill.md"),
    "theoremqa": (f"{ROOT}/kvskill-registration/data/theoremqa_split", f"{ROOT}/kvskill-registration/data/skills/theoremqa_skill.md"),
    "longhealth": (f"{ROOT}/kvskill-registration/data/longhealth_split", f"{ROOT}/kvskill-registration/data/skills/longhealth"),
    "searchqa_their400": (f"{ROOT}/kvskill-registration/data/searchqa_their400_split", f"{ROOT}/SkillOpt/ckpt/searchqa/gpt5.5_skill.md"),
    "hotpotqa": (f"{ROOT}/kvskill-registration/data/hotpotqa_split", f"{ROOT}/kvskill-registration/data/skills/hotpotqa_skill.md"),
    "drop": (f"{ROOT}/kvskill-registration/data/drop_split", f"{ROOT}/kvskill-registration/data/skills/drop_skill.md"),

    "stark_prime": (f"{ROOT}/kvskill-registration/data/stark_prime_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_skill.md"),
    "stark_prime_type": (f"{ROOT}/kvskill-registration/data/stark_prime_type_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_skill.md"),
    "stark_prime_proc": (f"{ROOT}/kvskill-registration/data/stark_prime_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_proc_skill.md"),
    "stark_prime_full": (f"{ROOT}/kvskill-registration/data/stark_prime_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_full_skill.md"),
    "stark_mag_snip": (f"{ROOT}/kvskill-registration/data/stark_mag_snip_split", f"{ROOT}/kvskill-registration/data/skills/stark_mag_snip_skill.md"),
    "stark_prime_snip": (f"{ROOT}/kvskill-registration/data/stark_prime_snip_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_snip_skill.md"),
    "stark_mag_full": (f"{ROOT}/kvskill-registration/data/stark_mag_split", f"{ROOT}/kvskill-registration/data/skills/stark_mag_full_skill.md"),
    "stark_mag": (f"{ROOT}/kvskill-registration/data/stark_mag_split", f"{ROOT}/kvskill-registration/data/skills/stark_mag_skill.md"),
}
WRONG_OVERRIDE = {"stark_prime": "stark_mag", "stark_mag": "stark_prime",
                  "stark_prime_type": "stark_mag",
                  "stark_prime_proc": "stark_prime",
                  "stark_prime_full": "stark_mag_full",
                  "stark_mag_snip": (f"{ROOT}/kvskill-registration/data/stark_mag_snip_split", f"{ROOT}/kvskill-registration/data/skills/stark_mag_snip_skill.md"),
    "stark_prime_snip": (f"{ROOT}/kvskill-registration/data/stark_prime_snip_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_snip_skill.md"),
    "stark_mag_full": "stark_prime_full",
                  "stark_mag_snip": (f"{ROOT}/kvskill-registration/data/stark_mag_snip_split", f"{ROOT}/kvskill-registration/data/skills/stark_mag_snip_skill.md"),
    "stark_prime_snip": "stark_mag_full",
                  "stark_mag_snip": "stark_prime_snip"}
for _b in ["dyck_languages", "word_sorting", "tracking_shuffled_objects_seven_objects",
           "multistep_arithmetic_two", "logical_deduction_seven_objects",
           "temporal_sequences", "geometric_shapes", "salient_translation_error_detection"]:
    TASKS[f"bbh_{_b}"] = (f"{ROOT}/kvskill-registration/data/bbh_{_b}_split",
                          f"{ROOT}/kvskill-registration/data/skills/bbh_{_b}_skill.md")
T3_TASKS = {"searchqa", "searchqa_their400", "livemath", "csqa", "openbookqa", "arc"}
DEFAULT_TASKS = "csqa,openbookqa,arc,sciq,qasc,boolq,gpqa"
BUDGETS = {"gpqa": 4096, "livemath": 6144, "searchqa": 2048,
           "aime": 6144, "jeebench": 6144, "theoremqa": 4096,
           "hotpotqa": 2048, "drop": 2048,
           "stark_prime": 4096, "stark_prime_proc": 4096, "stark_prime_full": 4096,
           "stark_prime_type": 1024,
           "stark_mag": 4096, "stark_mag_full": 4096, "stark_prime_snip": 4096, "stark_mag_snip": 4096}


def _tc(m):
    return m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config


class StopOnAnswerClose(StoppingCriteria):

    def __init__(self, tok, prompt_len, hub=""):
        self.tok, self.prompt_len = tok, prompt_len
        self.gpt_oss = is_gpt_oss(hub)
        self.in_final = not self.gpt_oss

    def __call__(self, input_ids, scores, **kw):
        gen = input_ids[0, self.prompt_len:]
        if not self.in_final:
            if "<|channel|>final" in self.tok.decode(gen[-16:], skip_special_tokens=False):
                self.in_final = True

            elif "</answer>" in self.tok.decode(gen[-16:], skip_special_tokens=False):
                self.in_final = True
        tail = self.tok.decode(gen[-8:], skip_special_tokens=not self.gpt_oss)
        return "</answer>" in tail


def hard_system(task, skill_text):
    sec = f"## Skill\n{skill_text.strip()}\n\n"
    s = task["system"]
    return s.replace("## Task Format", sec + "## Task Format", 1) if "## Task Format" in s else sec + s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default=HUB, help="backbone checkpoint")
    ap.add_argument("--tasks", default=DEFAULT_TASKS)
    ap.add_argument("--n", type=int, default=0, help="0 = full test split; else seeded random sample")
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--force_budget", type=int, default=0,
                    help="override the per-task BUDGETS table for every task, so a collapsed "
                         "condition can't run to the full cap; every point in one figure must "
                         "share it, and the numbers are not comparable across different budgets.")
    ap.add_argument("--slots", type=int, default=512,
                    help="derive-slot cap N for the skill doc; must match what registration used, "
                         "and must be >= the doc length or the skill is silently truncated. 0 = no cap.")
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--t3", default="outputs/registered_benchmarks/interface_registered.pt")
    ap.add_argument("--xl", default="outputs/compact_iface_xl/interface_best.pt")
    ap.add_argument("--compact_dir", default="outputs/compact_real")
    ap.add_argument("--out", default="outputs/matched_eval_all")
    ap.add_argument("--skip_t3", action="store_true")
    ap.add_argument("--t3_all", action="store_true",
                    help="the --t3 adapter has ALL tasks' skills registered (9-skill artifact); enables kv_t3/wrong_t3 on every task")
    ap.add_argument("--use_compact", action="store_true",
                    help="also run the compact lineage (kv_c/wrong_c); off by default")
    ap.add_argument("--conds", default="", help="comma subset of base,text,kv_t3,wrong_t3,null_t3,kv_c,wrong_c "
                                                "(plus any rank-expanded name such as kv_t3_r64); empty = all enabled")

    ap.add_argument("--ranks", default="", help="comma list of operator ranks, e.g. 16,32,64,128,256,512")
    ap.add_argument("--rank_modes", default="trunc",
                    help=f"comma list from {RANK_MODES}; `sham`/`energy` are the controls that "
                         "separate rank from gain, `proj`/`slots` are alternative parameterizations")
    ap.add_argument("--alt_skill", default="",
                    help="comma-separated `label:path` pairs (a bare path is allowed for one doc, "
                         "labelled `alt`). Each document's operator is derived and rank-expanded "
                         "like the task's, giving `alt_<label>_r{r}` conditions: a direction-"
                         "substitution control stronger than wrong_t3, since the doc need not be "
                         "a skill for this benchmark at all.")
    ap.add_argument("--rank_wrong", action="store_true",
                    help="also rank-truncate the wrong-skill control at matched r (note its N may "
                         "be smaller than the correct skill's, so r_eff can differ -- recorded per cond)")
    args = ap.parse_args()
    ranks = [int(r) for r in args.ranks.split(",") if r.strip()]
    rank_modes = [m.strip() for m in args.rank_modes.split(",") if m.strip()]
    for m in rank_modes:
        if m not in RANK_MODES:
            sys.exit(f"--rank_modes: unknown mode {m!r}; expected from {RANK_MODES}")
    names = [t.strip() for t in args.tasks.split(",") if t.strip()]
    only_conds = {c.strip() for c in args.conds.split(",") if c.strip()}

    tok = AutoTokenizer.from_pretrained(args.hub)
    from kvskill_registration.backbone_utils import load_backbone
    model = load_backbone(args.hub)
    layers = injection_layers(model, DEPTHS)
    d_m = _tc(model).hidden_size

    norm_params = {nm: p for nm, p in model.named_parameters() if "norm" in nm.lower()}
    norms_pristine = {nm: p.detach().clone().cpu() for nm, p in norm_params.items()}

    def set_norms(norms):
        for nm, t in norms.items():
            if nm in norm_params:
                norm_params[nm].data.copy_(t.to("cuda", norm_params[nm].dtype))

    inj_t3 = itf_t3 = None
    norms_t3 = norms_pristine
    if not args.skip_t3 and os.path.exists(args.t3):
        ck = torch.load(args.t3, map_location="cpu")
        sd = ck["itf"] if "itf" in ck else ck
        itf_t3 = ModelInterface(d_m, d_m, layers, gate_bias_init=-2.0, gain_init=0.0).to("cuda")
        itf_t3.load_state_dict(sd)
        itf_t3.eval().requires_grad_(False)
        inj_t3 = ExternalSkillInjector(model, itf_t3, read_fp32=True)
        if isinstance(ck, dict) and ck.get("norms"):
            norms_t3 = {nm: t.clone() for nm, t in ck["norms"].items()}
        print(f"T3 adapter loaded ({args.t3}); norms {'from ckpt' if norms_t3 is not norms_pristine else 'pristine'}")

    inj_xl = None
    norms_xl = norms_pristine
    d_s = 256
    if args.use_compact:
        ckx = torch.load(args.xl, map_location="cpu")
        d_s, r = ckx.get("d_s", 256), ckx.get("r", 32)
        itf_xl = ModelInterface(d_m, d_s, layers, gate_bias_init=-2.0, gain_init=0.0).to("cuda")
        itf_xl.load_state_dict(ckx["itf"])
        itf_xl.eval().requires_grad_(False)
        inj_xl = ExternalSkillInjector(model, itf_xl, read_fp32=True)
        norms_xl = {nm: t.clone() for nm, t in ckx["norms"].items()} if ckx.get("norms") else norms_pristine
        print(f"XL compact interface loaded (d_s={d_s}, r={r})")

    def compact_skill(name):
        p = f"{args.compact_dir}/{name}.kv.pt"
        if not os.path.exists(p):
            return None
        w = torch.load(p, map_location="cuda")
        return KVSkill(K={li: w["K"].float() for li in layers}, V={li: w["V"].float() for li in layers},
                       d_s=d_s, text=name, model_name=HUB)

    def ids_for(task, system=None):
        msgs = [{"role": "system", "content": system or task["system"]},
                {"role": "user", "content": task["prompt"]}]
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_tensors="pt", **chat_template_kwargs(args.hub))
        p = x if isinstance(x, torch.Tensor) else x["input_ids"]
        return (p if p.dim() == 2 else p.unsqueeze(0)).to("cuda")

    @torch.no_grad()
    def gen(task, budget, inj=None, skill=None, hard_text=None, norms=None):
        set_norms(norms if norms is not None else norms_pristine)
        if inj is not None:
            inj.skill = skill
        p = ids_for(task, system=hard_system(task, hard_text) if hard_text else None)
        if inj is not None:
            inj.mag_terms.clear()
        stop = StoppingCriteriaList([StopOnAnswerClose(tok, p.shape[1], args.hub)])
        out = model.generate(input_ids=p, max_new_tokens=budget, do_sample=False, stopping_criteria=stop)

        mag = None
        if inj is not None:
            if inj.mag_terms:
                mag = float(torch.stack(inj.mag_terms).mean())
            inj.mag_terms.clear()
            inj.skill = None
        raw = tok.decode(out[0, p.shape[1]:], skip_special_tokens=skip_special_on_decode(args.hub))
        return final_channel(raw, args.hub), out.shape[1] - p.shape[1], p.shape[1], mag

    def score(name, task, out):
        if name in ("searchqa", "searchqa_their400", "hotpotqa", "drop"):
            return searchqa_metrics(out, task["answers"])["f1"]
        if name in ("aime", "jeebench", "theoremqa") or name.startswith("bbh_"):
            return hardmath_is_correct(out, task["answers"])
        return float(mcq_is_correct(out, task["choices"], task["correct_label"]))

    os.makedirs(args.out, exist_ok=True)
    order = list(TASKS)
    for name in names:
        ddir, skill_md = TASKS[name]
        budget = args.force_budget or BUDGETS.get(name, args.budget)
        kw = {"max_context_chars": 6000} if name in ("searchqa", "searchqa_their400", "hotpotqa", "drop") else {}
        tasks = DATASET_LOADERS[name](ddir, "test", **kw)
        if args.n and args.n < len(tasks):
            tasks = random.Random(args.sample_seed).sample(tasks, args.n)
        n = len(tasks)
        text = open(skill_md).read()
        metric = "F1" if name == "searchqa" else "acc"


        import os as _os
        _i = order.index(name)
        wrong_name = WRONG_OVERRIDE.get(name)
        if wrong_name is not None and not _os.path.isfile(TASKS[wrong_name][1]):
            sys.exit(f"{name}: WRONG_OVERRIDE target {wrong_name} has no skill file "
                     f"({TASKS[wrong_name][1]}) -- build it before running this task")
        for _k in range(1, len(order)):
            if wrong_name is not None:
                break
            cand = order[(_i + _k) % len(order)]
            if _os.path.isfile(TASKS[cand][1]) and TASKS[cand][1] != skill_md:
                wrong_name = cand
                break
        if wrong_name is None:
            sys.exit(f"{name}: no wrong-skill candidate with a distinct skill doc")
        t3_ok = inj_t3 is not None and (args.t3_all or name in T3_TASKS)
        M_t3 = M_w3 = None
        if t3_ok:
            set_norms(norms_pristine)
            M_t3 = derive_skill(model, tok, text, layers, args.slots).to("cuda", torch.float32)

            if not only_conds or any(c.startswith("wrong_t3") for c in only_conds):
                wtext = open(TASKS[wrong_name][1]).read()
                M_w3 = derive_skill(model, tok, wtext, layers, args.slots).to("cuda", torch.float32)
        M_c = compact_skill(name) if args.use_compact else None
        M_w = compact_skill(wrong_name) if args.use_compact else None

        conds = {"base": {}, "text": {"hard_text": text}}
        if M_t3 is not None:
            conds["kv_t3"] = {"inj": inj_t3, "skill": M_t3, "norms": norms_t3}
        if M_w3 is not None:
            conds["wrong_t3"] = {"inj": inj_t3, "skill": M_w3, "norms": norms_t3}

        if inj_t3 is not None and t3_ok:
            conds["null_t3"] = {"inj": inj_t3, "skill": None, "norms": norms_t3}
        if M_c is not None:
            conds["kv_c"] = {"inj": inj_xl, "skill": M_c, "norms": norms_xl}
        if M_w is not None:
            conds["wrong_c"] = {"inj": inj_xl, "skill": M_w, "norms": norms_xl}


        rank_meta = {}
        if ranks and M_t3 is not None:
            assert not inj_t3.read_softmax, "rank ablation assumes the linear read (read_softmax=False)"
            assert inj_t3.calib is None, "per-skill calibration must be off for the rank ablation"
            assert float(inj_t3.gain_scale) == 1.0, "gain_scale must be 1.0 for the rank ablation"
            svd_t3 = SkillSVD(M_t3)
            svd_w3 = SkillSVD(M_w3) if (args.rank_wrong and M_w3 is not None) else None
            svd_alts = {}
            for spec in [x for x in args.alt_skill.split(",") if x.strip()]:
                lbl, _, pth = spec.partition(":") if ":" in spec else ("alt", "", spec)
                set_norms(norms_pristine)
                _alt = derive_skill(model, tok, open(pth).read(), layers,
                                    args.slots).to("cuda", torch.float32)
                svd_alts[lbl] = SkillSVD(_alt)
                print(f"  alt doc [{lbl}] {pth}: N={svd_alts[lbl].N}", flush=True)
            print(f"  rank ablation: N_correct={svd_t3.N}"
                  + (f" N_wrong={svd_w3.N}" if svd_w3 else "")
                  + f" modes={rank_modes} ranks={ranks}", flush=True)
            for mode in rank_modes:
                for r in ranks:
                    sfx = f"r{r}" if mode == "trunc" else f"{mode}{r}"
                    t = svd_t3.truncate(r, mode)
                    conds[f"kv_t3_{sfx}"] = {"inj": inj_t3, "skill": t.to("cuda", torch.float32),
                                             "norms": norms_t3}
                    rank_meta[f"kv_t3_{sfx}"] = t.meta
                    for lbl, sv in svd_alts.items():
                        al = sv.truncate(r, mode)
                        nm = f"alt_{lbl}_{sfx}" if lbl != "alt" else f"alt_{sfx}"
                        conds[nm] = {"inj": inj_t3, "skill": al.to("cuda", torch.float32),
                                     "norms": norms_t3}
                        rank_meta[nm] = al.meta
                    if svd_w3 is not None:

                        w = svd_w3.truncate(r, mode)
                        conds[f"wrong_t3_{sfx}"] = {"inj": inj_t3, "skill": w.to("cuda", torch.float32),
                                                    "norms": norms_t3}
                        rank_meta[f"wrong_t3_{sfx}"] = w.meta
        if only_conds:
            unknown = only_conds - set(conds)
            if unknown:
                print(f"  WARNING: --conds names not available for {name}: {sorted(unknown)}", flush=True)
            conds = {c: k for c, k in conds.items() if c in only_conds}

        summary_path = f"{args.out}/{name}_n{n}_b{budget}.json"
        if os.path.exists(summary_path):
            try:
                _prev = json.load(open(summary_path)).get("summary", {}).get("scores", {})
            except Exception:
                _prev = {}
            if _prev:
                print(f"SKIP {name}: summary exists ({summary_path})", flush=True)
                continue
            print(f"RERUN {name}: existing summary has no scores ({summary_path})", flush=True)
            os.remove(summary_path)
            _ck = f"{args.out}/{name}_b{budget}.ckpt.jsonl"
            for _f in (_ck, _ck + ".meta.json"):
                if os.path.exists(_f):
                    os.remove(_f)

        ckpt_path = f"{args.out}/{name}_b{budget}.ckpt.jsonl"
        meta_path = f"{ckpt_path}.meta.json"
        meta_now = {"n": n, "sample_seed": args.sample_seed, "conds": sorted(conds),
                    "ranks": sorted(ranks), "rank_modes": sorted(rank_modes), "slots": args.slots}
        rows = []
        if os.path.exists(ckpt_path):
            with open(ckpt_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            rows = rows[:n]
            if os.path.exists(meta_path):
                meta_old = json.load(open(meta_path))
                if (meta_old.get("n"), meta_old.get("sample_seed")) != (n, args.sample_seed):
                    print(f"  ckpt SAMPLE mismatch (ckpt n={meta_old.get('n')} "
                          f"seed={meta_old.get('sample_seed')} vs run n={n} seed={args.sample_seed}); "
                          f"restarting task to avoid mis-aligned resume", flush=True)
                    rows = []
                    os.remove(ckpt_path)
            elif rows:
                print(f"  WARNING: {ckpt_path} predates sample-identity tracking; assuming it was "
                      f"written with n={n} sample_seed={args.sample_seed}. If it was not, delete it.",
                      flush=True)
            if rows and set(rows[0].keys()) - {"id"} != set(conds):
                print(f"  ckpt conds mismatch ({sorted(set(rows[0]) - {'id'})} vs {sorted(conds)}); restarting task", flush=True)
                rows = []
                os.remove(ckpt_path)
        json.dump(meta_now, open(meta_path, "w"))

        print(f"\nMATCHED EVAL | task={name} n={n} budget={budget} conds={list(conds)} "
              f"(wrong={wrong_name}) resume@{len(rows)}", flush=True)
        tot = {c: 0.0 for c in conds}
        tag = {c: 0 for c in conds}
        trunc = {c: 0 for c in conds}
        toks = {c: 0 for c in conds}

        ptoks = {c: 0 for c in conds}
        ptok_n = {c: 0 for c in conds}
        mags = {c: 0.0 for c in conds}
        mag_n = {c: 0 for c in conds}

        def absorb(rec, c):
            tot[c] += rec["score"]
            tag[c] += has_answer_tag(rec["gen"])
            toks[c] += rec["ntok"]
            if rec["ntok"] >= budget and not has_answer_tag(rec["gen"]):
                trunc[c] += 1
            if rec.get("ptok") is not None:
                ptoks[c] += rec["ptok"]
                ptok_n[c] += 1
            if rec.get("mag") is not None:
                mags[c] += rec["mag"]
                mag_n[c] += 1

        for r in rows:
            for c in conds:
                absorb(r[c], c)
        t0 = time.time()
        done0 = len(rows)
        ck = open(ckpt_path, "a")
        for i in range(done0, n):
            task = tasks[i]
            outs = {}
            for c, kwc in conds.items():
                g, ntok, ptok, mag = gen(task, budget, **kwc)
                rec = {"gen": g, "score": score(name, task, g), "ntok": ntok, "ptok": ptok}
                if mag is not None:
                    rec["mag"] = mag
                outs[c] = rec
                absorb(rec, c)
            rows.append({"id": task.get("id"), **outs})
            ck.write(json.dumps(rows[-1]) + "\n")
            ck.flush()
            if (i + 1) % 25 == 0 or i + 1 == n:
                line = " ".join(f"{c}={tot[c]/(i+1):.3f}" for c in conds)
                rate = (time.time() - t0) / max(i + 1 - done0, 1)
                print(f"  [{i+1}/{n}] {metric} {line} | {rate:.1f}s/item", flush=True)
        ck.close()

        summary = {"task": name, "n": n, "budget": budget, "metric": metric,
                   "sample_seed": args.sample_seed, "wrong_skill": wrong_name, "slots": args.slots,
                   "scores": {c: tot[c] / n for c in conds},
                   "tag_rate": {c: tag[c] / n for c in conds},
                   "trunc_rate": {c: trunc[c] / n for c in conds},
                   "mean_gen_tokens": {c: toks[c] / n for c in conds},
                   "mean_prompt_tokens": {c: ptoks[c] / ptok_n[c] for c in conds if ptok_n[c]},
                   "mean_rel_delta": {c: mags[c] / mag_n[c] for c in conds if mag_n[c]}}
        if rank_meta:
            summary["rank_meta"] = {c: m for c, m in rank_meta.items() if c in conds}
        with open(summary_path, "w") as f:
            json.dump({"summary": summary, "items": rows}, f, indent=1)
        print(f"==== MATCHED RESULT ({name}, {metric}, n={n}, budget={budget}) ====")
        for c in conds:
            print(f"  {c:8s} {tot[c]/n:.4f}  tag-rate {tag[c]/n:.2f}  trunc {trunc[c]/n:.2f}  "
                  f"mean-toks {toks[c]/n:.0f}")
        del M_t3, M_w3, M_c, M_w
        torch.cuda.empty_cache()

    set_norms(norms_pristine)
    print("\nSUITE DONE")


if __name__ == "__main__":
    main()
