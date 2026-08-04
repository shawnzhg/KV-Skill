"""Registers benchmark skills onto the universal adapter, then evaluates them."""
import argparse, json, re, sys
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvskill_registration.derive import derive_skill, injection_layers
from kvskill_registration.injector import ExternalSkillInjector
from kvskill_registration.interface import ModelInterface
from kvskill_registration.skill import KVSkill
from kvskill_registration.backbone_utils import (chat_template_kwargs,
                                        skip_special_on_decode, final_channel)
from kvskill_registration.tasks import DATASET_LOADERS, gold_target_text
from kvskill_registration.scorers import searchqa_metrics, mcq_is_correct

HUB = "Qwen/Qwen3.5-4B"
DEPTHS = [0.25, 0.5, 0.75, 1.0]

ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
TASKS = [
    ("searchqa", f"{ROOT}/KV_skill/data/searchqa_split", f"{ROOT}/SkillOpt/ckpt/searchqa/gpt5.5_skill.md", "train", "test"),
    ("livemath", f"{ROOT}/KV_skill/data/livemathematicianbench_split", f"{ROOT}/SkillOpt/ckpt/livemath/gpt5.5_skill.md", "train", "test"),
    ("csqa", f"{ROOT}/kvskill-registration/data/csqa_split", f"{ROOT}/kvskill-registration/data/skills/csqa_skill.md", "train", "test"),
    ("openbookqa", f"{ROOT}/kvskill-registration/data/openbookqa_split", f"{ROOT}/kvskill-registration/data/skills/openbookqa_skill.md", "train", "test"),
    ("arc", f"{ROOT}/kvskill-registration/data/arc_split", f"{ROOT}/kvskill-registration/data/skills/arc_skill.md", "train", "test"),
    ("sciq", f"{ROOT}/kvskill-registration/data/sciq_split", f"{ROOT}/kvskill-registration/data/skills/sciq_skill.md", "train", "test"),
    ("qasc", f"{ROOT}/kvskill-registration/data/qasc_split", f"{ROOT}/kvskill-registration/data/skills/qasc_skill.md", "train", "test"),
    ("boolq", f"{ROOT}/kvskill-registration/data/boolq_split", f"{ROOT}/kvskill-registration/data/skills/boolq_skill.md", "train", "test"),
    ("gpqa", f"{ROOT}/kvskill-registration/data/gpqa_split", f"{ROOT}/kvskill-registration/data/skills/gpqa_skill.md", "train", "test"),
    ("aime", f"{ROOT}/kvskill-registration/data/aime_split", f"{ROOT}/kvskill-registration/data/skills/aime_skill.md", "train", "test"),
    ("jeebench", f"{ROOT}/kvskill-registration/data/jeebench_split", f"{ROOT}/kvskill-registration/data/skills/jeebench_skill.md", "train", "test"),
    ("theoremqa", f"{ROOT}/kvskill-registration/data/theoremqa_split", f"{ROOT}/kvskill-registration/data/skills/theoremqa_skill.md", "train", "test"),
    ("hotpotqa", f"{ROOT}/kvskill-registration/data/hotpotqa_split", f"{ROOT}/kvskill-registration/data/skills/hotpotqa_skill.md", "train", "test"),
    ("drop", f"{ROOT}/kvskill-registration/data/drop_split", f"{ROOT}/kvskill-registration/data/skills/drop_skill.md", "train", "test"),

    ("stark_prime", f"{ROOT}/kvskill-registration/data/stark_prime_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_skill.md", "train", "test"),
    ("stark_prime_type", f"{ROOT}/kvskill-registration/data/stark_prime_type_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_skill.md", "train", "test"),
    ("stark_prime_proc", f"{ROOT}/kvskill-registration/data/stark_prime_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_proc_skill.md", "train", "test"),
    ("stark_prime_full", f"{ROOT}/kvskill-registration/data/stark_prime_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_full_skill.md", "train", "test"),
    ("stark_mag_snip", f"{ROOT}/kvskill-registration/data/stark_mag_snip_split", f"{ROOT}/kvskill-registration/data/skills/stark_mag_snip_skill.md", "train", "test"),
    ("stark_prime_snip", f"{ROOT}/kvskill-registration/data/stark_prime_snip_split", f"{ROOT}/kvskill-registration/data/skills/stark_prime_snip_skill.md", "train", "test"),
    ("stark_mag_full", f"{ROOT}/kvskill-registration/data/stark_mag_split", f"{ROOT}/kvskill-registration/data/skills/stark_mag_full_skill.md", "train", "test"),
    ("stark_mag", f"{ROOT}/kvskill-registration/data/stark_mag_split", f"{ROOT}/kvskill-registration/data/skills/stark_mag_skill.md", "train", "test"),
]
SYNSYS = ("You have a text-transformation skill loaded. Apply it to the input. "
          "Output only the transformed result inside <answer>...</answer> tags.")


def _tc(m): return m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config
def _ids(tok, x):
    r = x if isinstance(x, torch.Tensor) else x["input_ids"]; return (r if r.dim() == 2 else r.unsqueeze(0)).to("cuda")


def hard_system(task, skill_text):
    sec = f"## Skill\n{skill_text.strip()}\n\n"
    s = task["system"]
    return s.replace("## Task Format", sec + "## Task Format", 1) if "## Task Format" in s else sec + s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default=HUB, help="backbone checkpoint, e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--ckpt", default="outputs/uni_diverse_full/interface_best.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--norm_lr", type=float, default=5e-5)
    ap.add_argument("--replay", type=int, default=2,
                    help="extra backward passes per optimizer step, ON TOP OF the current-task pass "
                         "(it ADDS compute, it does not replace it): --replay 2 does 3 fwd/bwd per "
                         "step vs --replay 0's 1, at the same 300 optimizer steps.")
    ap.add_argument("--replay_source", default="mixed", choices=["mixed", "self"],
                    help="where the extra passes come from. 'mixed' (default) = previously-"
                         "registered benchmarks half the time, else the synthetic registry. "
                         "'self' = draw them from the current task instead: the compute-matched "
                         "control for the replay ablation, since it performs exactly as many "
                         "forward/backward passes as 'mixed' but the extra batches never carry "
                         "other skills. Comparing against --replay 0 alone confounds replay "
                         "content with more training; this flag separates them.")
    ap.add_argument("--snapshot_each", type=int, default=0,
                    help="save interface_after_k<N>_<name>.pt after every skill, not just the "
                         "rolling checkpoint. Needed for the sequential multi-skill retention "
                         "matrix: evaluating snapshot k against skills 1..k measures forgetting.")
    ap.add_argument("--skill_rank", type=int, default=0,
                    help="register against the rank-r truncation of M_s (0 = full operator). The "
                         "skill stays FROZEN -- this changes which frozen operator is registered, "
                         "not whether it trains. Requires a distinct --out per rank: registration "
                         "resumes from {out}/interface_registered.pt and would otherwise continue a "
                         "different rank's adapter.")
    ap.add_argument("--rank_mode", default="trunc",
                    help="truncation mode from kvskill_registration.lowrank (trunc/sham/energy/proj/slots)")
    ap.add_argument("--order", default="",
                    help="explicit comma-separated registration ORDER. Without this, bundles follow "
                         "TASKS order regardless of --only, so the sequence is incidental rather than "
                         "reported. Sequential experiments should pin it.")
    ap.add_argument("--mag_weight", type=float, default=0.3)
    ap.add_argument("--test_items", type=int, default=150)
    ap.add_argument("--max_prompt", type=int, default=2200,
                    help="skip teacher prompts longer than this (grad memory). Variants that put "
                         "candidate descriptions in the prompt exceed 2200 and would have their "
                         "training steps SILENTLY SKIPPED -- raise it for those.")
    ap.add_argument("--slots", type=int, default=512,
                    help="derive-slot cap N for the skill doc; docs longer than N are TRUNCATED "
                         "(long_mode='truncate'). 0 = no cap. Raise it for long skills (STaRK schema).")
    ap.add_argument("--out", default="outputs/registered_benchmarks")
    ap.add_argument("--seed", type=int, default=0, help="registration data-order seed (for multi-seed ±sd)")
    ap.add_argument("--random_skill", type=int, default=0,
                    help="capacity-matched control: replace every task's derived M_s with one "
                         "shared random operator of identical shape and scale (unit-norm rows, "
                         "as derive.py). Registration objective/steps/replay are unchanged, so "
                         "this isolates read capacity from content: kv_t3 - random bounds the "
                         "content contribution.")
    ap.add_argument("--only", default="", help="comma subset of task names; empty = all TASKS")
    ap.add_argument("--no_eval", action="store_true", help="skip the built-in 64-tok final eval (matched eval runs separately)")
    args = ap.parse_args()
    import os, random
    rng = random.Random(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.hub)
    from kvskill_registration.backbone_utils import load_backbone
    model = load_backbone(args.hub)
    layers = injection_layers(model, DEPTHS); d_m = _tc(model).hidden_size
    ck = torch.load(args.ckpt, map_location="cpu")
    sd = ck["itf"] if isinstance(ck, dict) and "itf" in ck else ck
    rank = sd["A.0.weight"].shape[0] if any(k.startswith("A.0.") for k in sd) else 0
    itf = ModelInterface(d_m, d_m, layers, gate_bias_init=-2.0, gain_init=0.0, rank=rank).to("cuda")
    itf.load_state_dict(sd)
    inj = ExternalSkillInjector(model, itf, read_fp32=True)
    norm_params = []
    if isinstance(ck, dict) and "norms" in ck:
        np_ = dict(model.named_parameters())
        for nm, t in ck["norms"].items():
            np_[nm].data = t.to("cuda").float()
        for nm, p in model.named_parameters():
            if "norm" in nm.lower():
                p.requires_grad_(True); norm_params.append(p)
    print(f"base adapter {args.ckpt} (rank={'full' if rank == 0 else rank})")


    def maybe_trunc(M, tag):
        if not args.skill_rank:
            return M
        from kvskill_registration.lowrank import truncate_skill
        t = truncate_skill(M, args.skill_rank, args.rank_mode)
        if tag:
            print(f"    {tag}: rank {M.rank} -> {t.rank} ({args.rank_mode}, c={t.meta['scale_c']:.4f}, "
                  f"energy_M={t.meta['energy_M']:.4f})", flush=True)
        return t

    synth = json.load(open("data/synth_skills.json"))["train"][:40]
    replay_syn = [{"desc": s["desc"], "items": s["items"]["train"],
                   "M": maybe_trunc(derive_skill(model, tok, s["desc"], layers, 128),
                                    f"replay[{i}]" if i == 0 else "").to("cpu", torch.float16)}
                  for i, s in enumerate(synth)]

    only = {t.strip() for t in args.only.split(",") if t.strip()}
    bundles = []
    for name, ddir, smd, tr, ev in TASKS:
        if only and name not in only:
            continue
        text = open(smd).read()
        kw = {"max_context_chars": 3000} if name in ("searchqa", "hotpotqa", "drop") else {}
        bundles.append({
            "name": name, "text": text,
            "M": maybe_trunc(derive_skill(model, tok, text, layers, args.slots),
                             name).to("cpu", torch.float16),
            "train": DATASET_LOADERS[name](ddir, tr, **kw),
            "test": DATASET_LOADERS[name](ddir, ev, **kw)[: args.test_items]})
        print(f"  [{name}] skill {len(text)} chars, {len(bundles[-1]['train'])} train / {len(bundles[-1]['test'])} test")

    if args.order:
        want = [t.strip() for t in args.order.split(",") if t.strip()]
        by = {b["name"]: b for b in bundles}
        missing = [w for w in want if w not in by]
        assert not missing, f"--order names not in bundles: {missing}"
        bundles = [by[w] for w in want] + [b for b in bundles if b["name"] not in want]
        print(f"REGISTRATION ORDER (pinned): {[b['name'] for b in bundles]}")

    if args.random_skill:
        import copy
        g = torch.Generator(device="cpu").manual_seed(1234 + args.seed)
        proto = bundles[0]["M"]
        randK = {}
        for li in proto.layers:
            shp = proto.K[li].shape
            r = torch.randn(shp, generator=g, dtype=torch.float32)
            r = r / (r.norm(dim=-1, keepdim=True) + 1e-6)
            randK[li] = r.to(torch.float16)
        shared = KVSkill(K=randK, V={li: t.clone() for li, t in randK.items()},
                         d_s=proto.d_s, text="<random-shared-control>", model_name=proto.model_name,
                         meta={"num_tokens": next(iter(randK.values())).shape[0], "random": True})
        for b in bundles:
            b["M"] = shared
        print(f"RANDOM-SKILL CONTROL: one shared operator, layers={proto.layers}, "
              f"N_s={next(iter(randK.values())).shape[0]}, d_s={proto.d_s}, K=V tied, unit-norm rows")

    def task_ids(task, target, system=None):
        msgs = [{"role": "system", "content": system or task["system"]}, {"role": "user", "content": task["prompt"]}]
        p = _ids(tok, tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                 return_tensors="pt", **chat_template_kwargs(args.hub)))
        if target is None:
            return p, None, 0
        a = _ids(tok, tok(target, return_tensors="pt", add_special_tokens=False))
        ids = torch.cat([p, a], 1); lab = ids.clone(); lab[:, :p.shape[1]] = -100
        return ids, lab, a.shape[1]

    @torch.no_grad()
    def gen(task, skill, hard_text=None, mx=64):
        inj.skill = skill.to("cuda", torch.float32) if skill is not None else None
        p, _, _ = task_ids(task, None, system=hard_system(task, hard_text) if hard_text else None)
        o = tok.decode(model.generate(input_ids=p, max_new_tokens=mx, do_sample=False)[0, p.shape[1]:], skip_special_tokens=skip_special_on_decode(args.hub))
        inj.skill = None
        return o

    def score(name, task, out):
        return searchqa_metrics(out, task["answers"])["f1"] if name in ("searchqa", "hotpotqa", "drop") \
            else float(mcq_is_correct(out, task["choices"], task["correct_label"]))

    def register(b, registered_prev):
        params = list(itf.parameters())
        groups = [{"params": params, "lr": args.lr}]
        if norm_params:
            groups.append({"params": norm_params, "lr": args.norm_lr})
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        M = b["M"].to("cuda", torch.float32)
        skipped = 0
        for step in range(1, args.steps + 1):
            opt.zero_grad()
            if step % 50 == 0:
                torch.cuda.empty_cache()
            t = b["train"][rng.randrange(len(b["train"]))]
            gold = gold_target_text(t, b["name"])
            tids, _, m = task_ids(t, gold, system=hard_system(t, b["text"]))
            if tids.shape[1] > args.max_prompt:
                skipped += 1
                continue
            with torch.no_grad():
                inj.skill = None
                t_log = model(input_ids=tids).logits[0, -(m + 1):-1].detach()
            pt = F.softmax(t_log.float(), -1)
            sids, slab, _ = task_ids(t, gold)
            inj.skill = M; inj.mag_terms.clear()
            out = model(input_ids=sids, labels=slab)
            ls = F.log_softmax(out.logits[0, -(m + 1):-1].float(), -1)
            kl = (pt * (pt.clamp_min(1e-9).log() - ls)).sum(-1).mean()
            loss = kl + 0.5 * out.loss
            if args.mag_weight and inj.mag_terms:
                loss = loss + args.mag_weight * torch.stack(inj.mag_terms).mean()
            loss.backward()
            for _ in range(args.replay):
                if args.replay_source == "self":
                    st_ = b["train"][rng.randrange(len(b["train"]))]
                    rids, rlab, _ = task_ids(st_, gold_target_text(st_, b["name"]))
                    inj.skill = M
                elif registered_prev and rng.random() < 0.5:
                    r = registered_prev[rng.randrange(len(registered_prev))]
                    rt = r["train"][rng.randrange(len(r["train"]))]
                    rids, rlab, _ = task_ids(rt, gold_target_text(rt, r["name"]))
                    inj.skill = r["M"].to("cuda", torch.float32)
                else:
                    r = replay_syn[rng.randrange(len(replay_syn))]
                    rit = r["items"][rng.randrange(len(r["items"]))]
                    msgs = [{"role": "system", "content": SYNSYS}, {"role": "user", "content": f"Input: {rit['input']}"}]
                    p = _ids(tok, tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                             return_tensors="pt", **chat_template_kwargs(args.hub)))
                    a = _ids(tok, tok(f"<answer>{rit['target']}</answer>", return_tensors="pt", add_special_tokens=False))
                    rids = torch.cat([p, a], 1); rlab = rids.clone(); rlab[:, :p.shape[1]] = -100
                    inj.skill = r["M"].to("cuda", torch.float32)
                inj.mag_terms.clear()
                (model(input_ids=rids, labels=rlab).loss / args.replay).backward()
            inj.skill = None
            torch.nn.utils.clip_grad_norm_(params + norm_params, 1.0); opt.step()


        if skipped:
            print(f"  skipped {skipped}/{args.steps} steps: teacher prompt > --max_prompt "
                  f"{args.max_prompt}" + ("  *** REGISTRATION WAS A NO-OP ***"
                                          if skipped == args.steps else ""), flush=True)
        b["M"] = b["M"]


    ck_path = f"{args.out}/interface_registered.pt"
    already = []
    if os.path.exists(ck_path):
        prev = torch.load(ck_path, map_location="cpu")
        if isinstance(prev, dict) and prev.get("registered"):
            itf.load_state_dict(prev["itf"])
            if norm_params and prev.get("norms"):
                np_ = dict(model.named_parameters())
                for nm, t in prev["norms"].items():
                    np_[nm].data = t.to("cuda").float()
            already = list(prev["registered"])
            print(f"RESUME: {len(already)} skills already registered ({already})", flush=True)

    def save_rolling(names):
        cko = {"itf": itf.state_dict(), "registered": names}
        if norm_params:
            cko["norms"] = {nm: p.detach().cpu() for nm, p in model.named_parameters() if "norm" in nm.lower()}
        torch.save(cko, ck_path)

    done = [b for b in bundles if b["name"] in already]
    for b in bundles:
        if b["name"] in already:
            continue
        print(f"\n=== REGISTERING {b['name']} ({args.steps} steps) ===", flush=True)
        register(b, done)
        done.append(b)
        save_rolling([d["name"] for d in done])
        if args.snapshot_each:
            snap = f"{args.out}/interface_after_k{len(done)}_{b['name']}.pt"
            cko = {"itf": itf.state_dict(), "registered": [d["name"] for d in done]}
            if norm_params:
                cko["norms"] = {nm: p.detach().cpu()
                                for nm, p in model.named_parameters() if "norm" in nm.lower()}
            torch.save(cko, snap)
            print(f"  snapshot -> {snap} ({len(done)} skills: {[d['name'] for d in done]})", flush=True)
        torch.cuda.empty_cache()

    save_rolling([d["name"] for d in done])
    if args.no_eval:
        print(f"REGISTRATION DONE ({len(done)} skills) -> {ck_path}  (built-in eval skipped)", flush=True)
        return

    for b in bundles:
        if b["name"] == "searchqa":
            b["test"] = DATASET_LOADERS["searchqa"](TASKS[0][1], "test", max_context_chars=6000)[: args.test_items]

    print(f"\n==== FINAL TEST-SET EVAL (one adapter, all skills registered) ====")
    print(f"{'task':12s} {'base':>7s} {'text':>7s} {'KV-registered':>14s}")
    for b in bundles:
        sb = st = sk = 0.0
        for t in b["test"]:
            sb += score(b["name"], t, gen(t, None))
            st += score(b["name"], t, gen(t, None, hard_text=b["text"]))
            sk += score(b["name"], t, gen(t, b["M"]))
        n = len(b["test"])
        print(f"{b['name']:12s} {sb/n:7.3f} {st/n:7.3f} {sk/n:14.3f}", flush=True)


if __name__ == "__main__":
    main()
