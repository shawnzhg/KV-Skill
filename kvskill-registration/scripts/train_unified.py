"""Unified stage-1(read)+stage-2(apply) training, in two phases with rehearsal."""
import argparse, json, re, sys
from pathlib import Path
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvskill_registration.derive import derive_skill, injection_layers
from kvskill_registration.injector import ExternalSkillInjector
from kvskill_registration.interface import ModelInterface
from kvskill_registration.backbone_utils import (chat_template_kwargs, is_gpt_oss,
                                        skip_special_on_decode, final_channel)

HUB = "Qwen/Qwen3.5-4B"
DEPTHS = [0.25, 0.5, 0.75, 1.0]
SYS = ("You have a text-transformation skill loaded. Apply it to the input. "
       "Output only the transformed result inside <answer>...</answer> tags.")
SYS_TEXT = ("Apply the following text-transformation rule to the input.\n{rule}\n\n"
            "Output only the transformed result inside <answer>...</answer> tags.")
RECITE = "Recite the skill you have loaded, verbatim. Output only the skill text."
SYS_CHAIN = ("You have a text-transformation skill loaded. FIRST state the skill's rule, THEN apply it "
             "to the input. Put the final transformed result inside <answer>...</answer> tags.")


def _tc(m): return m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config
def _ids(tok, x):
    r = x if isinstance(x, torch.Tensor) else x["input_ids"]; return (r if r.dim() == 2 else r.unsqueeze(0)).to("cuda")
def _ans(s):
    m = re.search(r"<answer>(.*?)</answer>", s, re.S); return " ".join((m.group(1) if m else s).split()).strip()
def _f1(pred, gold):
    a, b = pred.lower().split(), gold.lower().split()
    if not a or not b: return 0.0
    from collections import Counter
    ov = sum((Counter(a) & Counter(b)).values())
    return 0.0 if ov == 0 else 2*(ov/len(a))*(ov/len(b))/((ov/len(a))+(ov/len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default=HUB, help="backbone checkpoint, e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--phase1", type=int, default=600, help="read-only steps before apply phase")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--mag_weight", type=float, default=0.3)
    ap.add_argument("--kl_weight", type=float, default=1.0)
    ap.add_argument("--rehearse_weight", type=float, default=1.0, help="read rehearsal weight in phase 2")
    ap.add_argument("--chain", type=int, default=0, help="1 => apply target = recite rule THEN answer (explicit read->apply chain)")
    ap.add_argument("--distill", type=int, default=0, help="1 => TEXT-TEACHER EQUIVALENCE distillation: KL(p(y|x,rule-as-text) || p(y|x,M_s)) on answer tokens — directly optimizes 'loading == text in context'")
    ap.add_argument("--distill_weight", type=float, default=1.0)
    ap.add_argument("--softmax_read", type=int, default=0, help="1 => sharp softmax retrieval over skill slots (fixes blurry linear read that loses discriminative tokens)")
    ap.add_argument("--read_temp", type=float, default=12.0)
    ap.add_argument("--depths", type=str, default="", help="comma floats: derivation+injection depths (default 0.25,0.5,0.75,1.0). Early depths (e.g. 0.05,0.15,0.25,0.35) keep token identity in M_s slots")
    ap.add_argument("--unfreeze_norms", type=int, default=0, help="1 => also train the backbone RMSNorm scales, per-model and skill-agnostic (part of I_m registration); helps the backbone consume novel injected reads")
    ap.add_argument("--norm_lr", type=float, default=1e-4)
    ap.add_argument("--gain_lr", type=float, default=0.0,
                    help="if >0, put log_gain/gate_b in their OWN optimizer group at this lr with "
                         "weight_decay=0. They are a couple of scalars per depth otherwise sharing a "
                         "group with ~30M weights under weight_decay=1e-4, which decays log_gain "
                         "toward 0 i.e. the injection gain toward exp(0)=1.0. 0 = original behaviour.")
    ap.add_argument("--read_corpus", type=str, default="", help="path to diverse_skills.json — DIVERSE multi-style READ pool (content x format diversity) for phase-1 + rehearsal; fixes the distribution-bound reader")
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--eval_inst", type=int, default=8)
    ap.add_argument("--out", default="outputs/unified")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0,
                    help="if >0, STOP when this many consecutive evals fail to improve the selection "
                         "metric (held-out apply in phase 2). Convergence-based stopping: different "
                         "backbones converge on different schedules, so --steps becomes an upper "
                         "BOUND rather than the stopping rule.")
    ap.add_argument("--init_ckpt", type=str, default="",
                    help="warm-start: load interface (+norms if present) from a prior run's "
                         "interface_best.pt and CONTINUE training. Depth count must match.")
    args = ap.parse_args()
    import os, random
    rng = random.Random(args.seed); torch.manual_seed(args.seed); os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.hub)
    from kvskill_registration.backbone_utils import load_backbone
    model = load_backbone(args.hub)
    depths = [float(x) for x in args.depths.split(",")] if args.depths else DEPTHS
    print(f"depths: {depths}")
    layers = injection_layers(model, depths); d_m = _tc(model).hidden_size
    itf = ModelInterface(d_m, d_m, layers, gate_bias_init=-2.0, gain_init=0.0, rank=args.rank).to("cuda")
    inj = ExternalSkillInjector(model, itf, read_fp32=True,
                                read_softmax=bool(args.softmax_read), read_temp=args.read_temp)
    if args.softmax_read:
        print(f"SHARP softmax read ON (temp={args.read_temp})")
    norm_params = []
    if args.unfreeze_norms:
        for nm, p in model.named_parameters():
            if "norm" in nm.lower():
                p.data = p.data.float(); p.requires_grad_(True); norm_params.append(p)
        print(f"unfroze {len(norm_params)} RMSNorm tensors = {sum(p.numel() for p in norm_params):,} params")
    print(f"LOW-RANK adapter rank={args.rank}: {itf.num_params():,} params (vs ~13.1M full-rank)")
    if args.init_ckpt:
        _ck = torch.load(args.init_ckpt, map_location="cpu")
        _sd = _ck["itf"] if isinstance(_ck, dict) and "itf" in _ck else _ck
        itf.load_state_dict(_sd)
        if isinstance(_ck, dict) and _ck.get("norms") and norm_params:
            _np = dict(model.named_parameters())
            for _nm, _t in _ck["norms"].items():
                _np[_nm].data = _t.to("cuda").float()
        print(f"WARM-START from {args.init_ckpt} (itf{' + norms' if isinstance(_ck, dict) and _ck.get('norms') else ''})")

    data = json.load(open("data/synth_skills.json"))
    dv = lambda desc: derive_skill(model, tok, desc, layers, 128).to("cuda", torch.float32)
    train_sk = [{**s, "M": dv(s["desc"])} for s in data["train"]]
    held_sk = [{**s, "M": dv(s["desc"])} for s in data["heldout"]]
    print(f"{len(train_sk)} train / {len(held_sk)} held-out apply skills")
    read_train, read_held = train_sk, held_sk
    if args.read_corpus:
        rc_data = json.load(open(args.read_corpus))
        dvc = lambda t: derive_skill(model, tok, t, layers, 128).to("cpu", torch.float16)
        read_train = [{"desc": x["text"], "style": x["style"], "M": dvc(x["text"])} for x in rc_data["read_train"]]
        read_held = [{"desc": x["text"], "style": x["style"], "M": dvc(x["text"])} for x in rc_data["read_heldout"]]
        print(f"DIVERSE read corpus: {len(read_train)} train / {len(read_held)} held-out "
              f"({len(set(x['style'] for x in read_train))} styles + held-out style)", flush=True)

    def ex_apply(inp, target, desc=None):
        sys_c = SYS_CHAIN if args.chain else SYS
        p = _ids(tok, tok.apply_chat_template([{"role": "system", "content": sys_c},
                 {"role": "user", "content": f"Input: {inp}"}], tokenize=True, add_generation_prompt=True,
                 return_tensors="pt", **chat_template_kwargs(args.hub)))
        tgt = f"Rule: {desc}\n<answer>{target}</answer>" if (args.chain and desc) else f"<answer>{target}</answer>"
        a = _ids(tok, tok(tgt, return_tensors="pt", add_special_tokens=False))
        ids = torch.cat([p, a], 1); lab = ids.clone(); lab[:, :p.shape[1]] = -100; return ids, lab

    def ex_apply_teacher(inp, target, desc):
        p = _ids(tok, tok.apply_chat_template([{"role": "system", "content": SYS_TEXT.format(rule=desc)},
                 {"role": "user", "content": f"Input: {inp}"}], tokenize=True, add_generation_prompt=True,
                 return_tensors="pt", **chat_template_kwargs(args.hub)))
        a = _ids(tok, tok(f"<answer>{target}</answer>", return_tensors="pt", add_special_tokens=False))
        return torch.cat([p, a], 1), a.shape[1]
    def ex_recite(desc):
        p = _ids(tok, tok.apply_chat_template([{"role": "user", "content": RECITE}], tokenize=True,
                 add_generation_prompt=True, return_tensors="pt", **chat_template_kwargs(args.hub)))
        a = _ids(tok, tok(desc, return_tensors="pt", add_special_tokens=False))
        ids = torch.cat([p, a], 1); lab = ids.clone(); lab[:, :p.shape[1]] = -100; return ids, lab

    @torch.no_grad()
    def gen_apply(inp, skill, rule=None):
        inj.load(skill) if skill is not None else inj.unload()
        sys_c = SYS_TEXT.format(rule=rule) if rule is not None else (SYS_CHAIN if args.chain else SYS)
        mx = 160 if (args.chain and rule is None) else 48

        if is_gpt_oss(args.hub):
            mx *= 6
        p = _ids(tok, tok.apply_chat_template([{"role": "system", "content": sys_c},
                 {"role": "user", "content": f"Input: {inp}"}], tokenize=True, add_generation_prompt=True,
                 return_tensors="pt", **chat_template_kwargs(args.hub)))
        raw = tok.decode(model.generate(input_ids=p, max_new_tokens=mx, do_sample=False)[0, p.shape[1]:],
                         skip_special_tokens=skip_special_on_decode(args.hub))

        return _ans(final_channel(raw, args.hub))
    @torch.no_grad()
    def recite(M):
        inj.load(M)
        p = _ids(tok, tok.apply_chat_template([{"role": "user", "content": RECITE}], tokenize=True,
                 add_generation_prompt=True, return_tensors="pt", **chat_template_kwargs(args.hub)))
        rmx = 480 if is_gpt_oss(args.hub) else 80
        raw = tok.decode(model.generate(input_ids=p, max_new_tokens=rmx, do_sample=False)[0, p.shape[1]:],
                         skip_special_tokens=skip_special_on_decode(args.hub))
        return final_channel(raw, args.hub)

    @torch.no_grad()
    def evaluate(step, pool, tag, do_apply, apply_pool=None):
        rc = rw = 0.0; by = {}
        for i, s in enumerate(pool):
            c = _f1(recite(s["M"]), s["desc"]); w = _f1(recite(pool[(i+1) % len(pool)]["M"]), s["desc"])
            rc += c; rw += w
            if s.get("style"):
                by.setdefault(s["style"], []).append(c)
        n = len(pool); msg = f"[eval {step}] {tag}: recite-id={(rc-rw)/n:+.3f} (c{rc/n:.2f}/w{rw/n:.2f})"
        if by:
            msg += " | " + " ".join(f"{k}={sum(v)/len(v):.2f}" for k, v in sorted(by.items()))
        akv = -1.0
        ap_pool = apply_pool if apply_pool is not None else pool
        if do_apply:
            kv = txt = no = 0.0; m = 0
            for s in ap_pool:
                for it in s["items"]["val"][: args.eval_inst]:
                    g = it["target"]; kv += gen_apply(it["input"], s["M"]) == g
                    txt += gen_apply(it["input"], None, rule=s["desc"]) == g; no += gen_apply(it["input"], None) == g; m += 1
            akv = kv/m; msg += f" | APPLY KV={kv/m:.3f} text={txt/m:.3f} base={no/m:.3f}"
        print(msg, flush=True); return (rc-rw)/n, akv


    if args.gain_lr > 0:
        gain_names = {"log_gain", "gate_b"}
        gain_p = [p for n, p in itf.named_parameters() if n in gain_names]
        rest_p = [p for n, p in itf.named_parameters() if n not in gain_names]
        assert gain_p, "no log_gain/gate_b found — check ModelInterface parameter names"
        groups = [{"params": rest_p, "lr": args.lr},
                  {"params": gain_p, "lr": args.gain_lr, "weight_decay": 0.0}]
        print(f"gain group: {len(gain_p)} tensors at lr={args.gain_lr} (weight_decay=0)")
    else:
        groups = [{"params": itf.parameters(), "lr": args.lr}]
    if norm_params:
        groups.append({"params": norm_params, "lr": args.norm_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    best = -1.0
    stale = 0
    print("=== PHASE 1: READ-only (build a general reader) ===")
    evaluate(0, read_held, "HELD-OUT", do_apply=True, apply_pool=held_sk)
    for step in range(1, args.steps + 1):
        phase2 = step > args.phase1
        opt.zero_grad()
        for _ in range(args.batch):
            sr = read_train[rng.randrange(len(read_train))]
            rids, rlab = ex_recite(sr["desc"]); inj.load(sr["M"]); inj.mag_terms.clear()
            rce = model(input_ids=rids, labels=rlab).loss
            w = args.rehearse_weight if phase2 else 1.0
            (w * rce / args.batch).backward()
            if phase2:
                sa = train_sk[rng.randrange(len(train_sk))]
                it = sa["items"]["train"][rng.randrange(len(sa["items"]["train"]))]
                aids, alab = ex_apply(it["input"], it["target"], sa["desc"]); inj.load(sa["M"]); inj.mag_terms.clear()
                ace = model(input_ids=aids, labels=alab).loss
                loss = ace + (args.mag_weight * torch.stack(inj.mag_terms).mean() if args.mag_weight and inj.mag_terms else 0)
                (loss / args.batch).backward()
                if args.distill:
                    tids, m = ex_apply_teacher(it["input"], it["target"], sa["desc"])
                    with torch.no_grad():
                        inj.unload()
                        t_log = model(input_ids=tids).logits[0, -(m + 1):-1].detach()
                    pt = F.softmax(t_log.float(), -1)
                    inj.load(sa["M"]); inj.mag_terms.clear()
                    s_log = model(input_ids=aids).logits[0, -(m + 1):-1]
                    ls = F.log_softmax(s_log.float(), -1)
                    dkl = (pt * (pt.clamp_min(1e-9).log() - ls)).sum(-1).mean()
                    (args.distill_weight * dkl / args.batch).backward()
                if args.kl_weight > 0:
                    wk = train_sk[rng.randrange(len(train_sk))]["M"]; am = alab[0] != -100
                    with torch.no_grad():
                        inj.unload(); base = model(input_ids=aids).logits[0][am].detach()
                    pb = F.softmax(base.float(), -1); inj.load(wk); inj.mag_terms.clear()
                    lw = F.log_softmax(model(input_ids=aids).logits[0][am].float(), -1)
                    (args.kl_weight * (pb*(pb.clamp_min(1e-9).log()-lw)).sum(-1).mean() / args.batch).backward()
        torch.nn.utils.clip_grad_norm_(list(itf.parameters()) + norm_params, 1.0); opt.step()
        if step == args.phase1 + 1:
            print("=== PHASE 2: APPLY + READ rehearsal ===")


            import shutil, os as _os
            _bp = _os.path.join(args.out, "interface_best.pt")
            if _os.path.exists(_bp):
                shutil.copyfile(_bp, _os.path.join(args.out, "interface_read_best.pt"))
            best = -1.0
            stale = 0
        if step % args.eval_every == 0:
            if phase2:
                evaluate(step, train_sk[:12], "TRAIN-SUB", do_apply=True)
            rid, akv = evaluate(step, read_held, "HELD-OUT", do_apply=phase2, apply_pool=held_sk)
            sel = (akv if phase2 and akv >= 0 else rid)
            if sel > best:
                best = sel
                stale = 0
                ck = {"itf": itf.state_dict()}
                if norm_params:
                    ck["norms"] = {nm: p.detach().cpu() for nm, p in model.named_parameters() if "norm" in nm.lower()}
                torch.save(ck if norm_params else itf.state_dict(), os.path.join(args.out, "interface_best.pt"))
                print(f"  * best {'apply' if phase2 else 'read'} {best:.3f} @ {step} (saved)", flush=True)
            else:
                stale += 1
                if args.patience and stale >= args.patience:
                    print(f"EARLY STOP @ step {step}: {stale} consecutive evals without improving "
                          f"{'apply' if phase2 else 'read'} (best {best:.3f})", flush=True)
                    break
    ck = {"itf": itf.state_dict()}
    if norm_params:
        ck["norms"] = {nm: p.detach().cpu() for nm, p in model.named_parameters() if "norm" in nm.lower()}
    torch.save(ck if norm_params else itf.state_dict(), os.path.join(args.out, "interface_last.pt"))
    print(f"BEST held-out {best:.3f} (final state also saved to interface_last.pt)")


if __name__ == "__main__":
    main()
