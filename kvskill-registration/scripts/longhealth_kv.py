"""Large-doc kv_t3 eval: 20 LongHealth patient records as 20 fixed derived skills on one adapter."""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria,
                          StoppingCriteriaList)

from kvskill_registration.derive import derive_skill, injection_layers
from kvskill_registration.injector import ExternalSkillInjector
from kvskill_registration.interface import ModelInterface
from kvskill_registration.scorers import mcq_is_correct, has_answer_tag

HUB = "Qwen/Qwen3.5-4B"
DEPTHS = [0.25, 0.5, 0.75, 1.0]
DATA = Path("data/longhealth_split")
DOCS = Path("data/skills/longhealth")
def _sys_for(ds):
    what = {"longhealth": ("clinical", "a patient's clinical record"),
            "quality": ("reading-comprehension", "a document")}.get(ds, ("document", "a document"))
    return (f"You are a {what[0]} question answering assistant.\n\n"
            f"## Task Format\nYou will receive a multiple-choice question about {what[1]}."
            "\n\n## Answer Format\nProvide your final answer inside <answer>...</answer> tags. "
            "Inside the tags output only the single choice label, such as A or C.\n\n"
            "Example:\n<answer>B</answer>")


SYS = _sys_for("longhealth")


def _tc(m):
    return m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config


class StopOnAnswerClose(StoppingCriteria):
    def __init__(self, tok, plen):
        self.tok, self.plen = tok, plen

    def __call__(self, input_ids, scores, **kw):
        return "</answer>" in self.tok.decode(input_ids[0, self.plen:][-8:], skip_special_tokens=True)


def user_msg(item, record=None):
    ch = "\n".join(f"{c['label']}. {c['text']}" for c in item["choices"])
    head = f"## Document\n{record}\n\n" if record else ""
    return f"{head}## Question\n{item['question']}\n\n## Choices\n{ch}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/uni_diverse_full/interface_best.pt")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--slots", type=int, default=1024, help="derive cap N (record is ~11.8k tokens)")
    ap.add_argument("--read_softmax", action="store_true",
                    help="SHARP retrieval: softmax over the N skill slots instead of the linear mix "
                         "a=K^T q/sqrt(N). With 1024+ pooled slots the linear read averages the whole "
                         "document into a blur; document QA needs to SELECT the relevant window.")
    ap.add_argument("--read_temp", type=float, default=12.0)
    ap.add_argument("--long_mode", default="pool", choices=["pool", "stride", "truncate"],
                    help="how a document longer than --slots becomes N slots. 'truncate' (legacy) "
                         "keeps only the FIRST N tokens and discards the rest — wrong for long "
                         "documents. 'pool' mean-pools the whole doc into N windows (default).")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--norm_lr", type=float, default=5e-5)
    ap.add_argument("--mag_weight", type=float, default=0.3)
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--max_teacher_tokens", type=int, default=14000)
    ap.add_argument("--n_test", type=int, default=0, help="0 = full test split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/longhealth_kv")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--dataset", default="longhealth",
                    help="doc-grounded set: data/<ds>_split + data/skills/<ds>/*.md (longhealth|quality)")
    ap.add_argument("--doc_key", default="", help="item field naming its document (default: auto)")
    ap.add_argument("--conds", default="base,text,kv_t3,wrong_t3",
                    help="subset to evaluate. base/text are SEED-INDEPENDENT (pristine norms, no "
                         "adapter, greedy) so extra seeds only need kv_t3,wrong_t3 — ~12x cheaper.")
    args = ap.parse_args()
    global DATA, DOCS, SYS
    DATA = Path(f"data/{args.dataset}_split")
    DOCS = Path(f"data/skills/{args.dataset}")
    global SYS
    SYS = _sys_for(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(HUB)
    model = AutoModelForCausalLM.from_pretrained(HUB, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    layers = injection_layers(model, DEPTHS)
    d_m = _tc(model).hidden_size

    ck = torch.load(args.ckpt, map_location="cpu")
    sd = ck["itf"] if isinstance(ck, dict) and "itf" in ck else ck
    itf = ModelInterface(d_m, d_m, layers, gate_bias_init=-2.0, gain_init=0.0).to("cuda")
    itf.load_state_dict(sd)
    inj = ExternalSkillInjector(model, itf, read_fp32=True,
                                read_softmax=args.read_softmax, read_temp=args.read_temp)
    norm_params = [p for nm, p in model.named_parameters() if "norm" in nm.lower()]
    pristine = {nm: p.detach().clone() for nm, p in model.named_parameters() if "norm" in nm.lower()}
    if isinstance(ck, dict) and ck.get("norms"):
        np_ = dict(model.named_parameters())
        for nm, t in ck["norms"].items():
            np_[nm].data = t.to("cuda").float()

    records = {p.stem: p.read_text() for p in sorted(DOCS.glob("*.md"))}
    train = json.load(open(DATA / "train" / "items.json"))
    test = json.load(open(DATA / "test" / "items.json"))
    if args.n_test:
        test = test[: args.n_test]
    pids = sorted(records)
    print(f"{args.dataset} kv_t3 | {len(pids)} documents ({args.slots} slots each) | "
          f"train {len(train)} / test {len(test)} questions", flush=True)

    skills = {}
    for pid in pids:
        skills[pid] = derive_skill(model, tok, records[pid], layers, args.slots,
                                   long_mode=args.long_mode).to("cpu", torch.float16)
    _n = next(iter(skills.values())).rank
    print(f"derived {len(skills)} frozen skills | {_n} slots each | long_mode={args.long_mode}", flush=True)

    def ids_for(item, record=None, target=None):
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": user_msg(item, record)}]
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    enable_thinking=False, return_tensors="pt")
        p = (x if isinstance(x, torch.Tensor) else x["input_ids"])
        p = (p if p.dim() == 2 else p.unsqueeze(0)).to("cuda")
        if target is None:
            return p, None, 0
        a = tok(target, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        ids = torch.cat([p, a], 1)
        lab = ids.clone()
        lab[:, : p.shape[1]] = -100
        return ids, lab, a.shape[1]

    reg_path = f"{args.out}/interface_registered.pt"
    if args.eval_only or os.path.exists(reg_path):
        if os.path.exists(reg_path):
            c = torch.load(reg_path, map_location="cpu")
            itf.load_state_dict(c["itf"])
            np_ = dict(model.named_parameters())
            for nm, t in c.get("norms", {}).items():
                np_[nm].data = t.to("cuda").float()
            print(f"loaded registered adapter {reg_path}", flush=True)
    else:
        start_step = 0
        part = f"{args.out}/interface_partial.pt"
        if os.path.exists(part):
            c = torch.load(part, map_location="cpu")
            itf.load_state_dict(c["itf"])
            np_ = dict(model.named_parameters())
            for nm, t in c.get("norms", {}).items():
                np_[nm].data = t.to("cuda").float()
            start_step = int(c.get("steps_done", 0))
            print(f"RESUME registration @ step {start_step}", flush=True)
        for p in norm_params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW([{"params": list(itf.parameters()), "lr": args.lr},
                                 {"params": norm_params, "lr": args.norm_lr}], weight_decay=1e-4)
        t0 = time.time()
        for step in range(start_step + 1, args.steps + 1):
            it = train[rng.randrange(len(train))]
            pid = it.get("patient") or it.get("doc")
            gold = f"<answer>{it['correct_label']}</answer>"
            tids, _, m = ids_for(it, record=records[pid], target=gold)
            if tids.shape[1] > args.max_teacher_tokens:
                continue
            opt.zero_grad()
            with torch.no_grad():
                inj.skill = None

                t_log = model(input_ids=tids, logits_to_keep=m + 1,
                              use_cache=False).logits[0, -(m + 1):-1].detach()
            pt = F.softmax(t_log.float(), -1)
            sids, slab, _ = ids_for(it, record=None, target=gold)
            inj.skill = skills[pid].to("cuda", torch.float32)
            inj.mag_terms.clear()
            out = model(input_ids=sids, labels=slab)
            ls = F.log_softmax(out.logits[0, -(m + 1):-1].float(), -1)
            loss = (pt * (pt.clamp_min(1e-9).log() - ls)).sum(-1).mean() + 0.5 * out.loss
            if args.mag_weight and inj.mag_terms:
                loss = loss + args.mag_weight * torch.stack(inj.mag_terms).mean()
            loss.backward()
            inj.skill = None
            torch.nn.utils.clip_grad_norm_(list(itf.parameters()) + norm_params, 1.0)
            opt.step()
            if step % 100 == 0:
                print(f"  [step {step}/{args.steps}] loss {float(loss):.3f} "
                      f"({(time.time()-t0)/step:.1f}s/step)", flush=True)
            if step % 50 == 0:
                torch.cuda.empty_cache()
            if step % 200 == 0:
                torch.save({"itf": itf.state_dict(),
                            "norms": {nm: q.detach().cpu() for nm, q in model.named_parameters()
                                      if "norm" in nm.lower()},
                            "slots": args.slots, "steps_done": step},
                           f"{args.out}/interface_partial.pt")
        for p in norm_params:
            p.requires_grad_(False)
        torch.save({"itf": itf.state_dict(),
                    "norms": {nm: p.detach().cpu() for nm, p in model.named_parameters() if "norm" in nm.lower()},
                    "slots": args.slots, "steps": args.steps}, reg_path)
        print(f"registration done -> {reg_path}", flush=True)

    reg_norms = {nm: p.detach().clone() for nm, p in model.named_parameters() if "norm" in nm.lower()}

    def set_norms(src):
        np_ = dict(model.named_parameters())
        for nm, t in src.items():
            np_[nm].data.copy_(t.to("cuda", np_[nm].dtype))

    @torch.no_grad()
    def gen(item, record=None, skill=None, norms=None):
        set_norms(norms if norms is not None else pristine)
        inj.skill = skill
        p, _, _ = ids_for(item, record=record)
        out = model.generate(input_ids=p, max_new_tokens=args.budget, do_sample=False,
                             stopping_criteria=StoppingCriteriaList([StopOnAnswerClose(tok, p.shape[1])]))
        inj.skill = None
        return tok.decode(out[0, p.shape[1]:], skip_special_tokens=True), p.shape[1]

    conds = [c.strip() for c in args.conds.split(",") if c.strip()]
    tot = {c: 0.0 for c in conds}
    ptoks = {c: 0 for c in conds}
    ckpt_path = f"{args.out}/eval.ckpt.jsonl"
    rows = []
    if os.path.exists(ckpt_path):
        rows = [json.loads(l) for l in open(ckpt_path) if l.strip()][: len(test)]
        for r in rows:
            for c in conds:
                tot[c] += r[c]["score"]
                ptoks[c] += r[c]["ptok"]
        print(f"resume eval @ {len(rows)}", flush=True)
    ck = open(ckpt_path, "a")
    t0 = time.time()
    for i in range(len(rows), len(test)):
        it = test[i]
        pid = it.get("patient") or it.get("doc")
        wrong_pid = pids[(pids.index(pid) + 7) % len(pids)]
        outs = {}
        for c in conds:
            kw = {"base": {}, "text": {"record": records[pid]},
                  "kv_t3": {"skill": skills[pid].to("cuda", torch.float32), "norms": reg_norms},
                  "wrong_t3": {"skill": skills[wrong_pid].to("cuda", torch.float32), "norms": reg_norms}}[c]
            g, pt_ = gen(it, **kw)
            s = float(mcq_is_correct(g, it["choices"], it["correct_label"]))
            outs[c] = {"gen": g, "score": s, "ptok": pt_, "tag": bool(has_answer_tag(g))}
            tot[c] += s
            ptoks[c] += pt_
        rows.append({"key": it["key"], "patient": pid, **outs})
        ck.write(json.dumps(rows[-1]) + "\n")
        ck.flush()
        if (i + 1) % 20 == 0 or i + 1 == len(test):
            line = " ".join(f"{c}={tot[c]/(i+1):.3f}" for c in conds)
            print(f"  [{i+1}/{len(test)}] {line} | {(time.time()-t0)/max(i+1-len(rows)+1,1):.1f}s/item", flush=True)
    ck.close()

    n = len(test)
    summary = {"n": n, "slots": args.slots, "steps": args.steps, "budget": args.budget,
               "scores": {c: tot[c] / n for c in conds},
               "mean_prompt_tokens": {c: ptoks[c] / n for c in conds}}
    json.dump({"summary": summary, "items": rows}, open(f"{args.out}/result.json", "w"), indent=1)
    print(f"\n==== DOCQA RESULT [{args.dataset}] (n={n}, slots={args.slots}) ====")
    for c in conds:
        print(f"  {c:9s} {tot[c]/n:.4f}   mean prompt tokens {ptoks[c]/n:8.0f}")
    print(f"  KV - text = {tot['kv_t3']/n - tot['text']/n:+.4f} | "
          f"identity = {tot['kv_t3']/n - tot['wrong_t3']/n:+.4f}")


if __name__ == "__main__":
    main()
