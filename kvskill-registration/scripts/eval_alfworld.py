"""AlfWorld agentic eval: success rate under base / skill-as-text / registered KV-skill."""
import argparse, os, re, sys
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvskill_registration.derive import injection_layers
from kvskill_registration.injector import ExternalSkillInjector
from kvskill_registration.interface import ModelInterface
from kvskill_registration.skill import KVSkill
from kvskill_registration.agentic_rollout import run_rollout
from kvskill_registration.alfworld_env import AlfWorldEnv, resolve_alfworld_env, list_games, ALFWORLD_SYSTEM

HUB = "Qwen/Qwen3.5-4B"; DEPTHS = [0.25, 0.5, 0.75, 1.0]

ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
SKILL_MD = f"{ROOT}/SkillOpt/ckpt/alfworld/gpt5.5_skill.md"
SPLIT_DIR = f"{ROOT}/SoftSkill/data/alfworld_path_split"


def _tc(m): return m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config
def _ids(tok, x):
    r = x if isinstance(x, torch.Tensor) else x["input_ids"]; return (r if r.dim() == 2 else r.unsqueeze(0)).to("cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="outputs/compact_iface_xl/interface_best.pt")
    ap.add_argument("--n_games", type=int, default=40)
    ap.add_argument("--reg_games", type=int, default=20)
    ap.add_argument("--reg_steps", type=int, default=200)
    ap.add_argument("--max_turns", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--out", default="outputs/alfworld_skill")
    ap.add_argument("--mode", default="compact", choices=["compact", "derived"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    adata = resolve_alfworld_env()

    tok = AutoTokenizer.from_pretrained(HUB)
    model = AutoModelForCausalLM.from_pretrained(HUB, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    layers = injection_layers(model, DEPTHS); d_m = _tc(model).hidden_size
    ck = torch.load(args.iface, map_location="cpu")
    sd = ck["itf"] if isinstance(ck, dict) and "itf" in ck else ck

    rank = sd["A.0.weight"].shape[0] if any(k.startswith("A.0.") for k in sd) else 0
    d_s = sd["A.weight"].shape[0] if "A.weight" in sd else sd["A.2.weight" if "A.2.weight" in sd else "A.1.weight"].shape[0]
    r = ck.get("r", 32)
    itf = ModelInterface(d_m, d_s, layers, gate_bias_init=-2.0, gain_init=0.0, rank=rank).to("cuda")
    itf.load_state_dict(sd); itf.requires_grad_(False)
    inj = ExternalSkillInjector(model, itf, read_fp32=True)
    np_ = dict(model.named_parameters())
    for nm, t in ck["norms"].items():
        np_[nm].data = t.to("cuda").float()
    skill_text = open(SKILL_MD).read()
    print(f"AlfWorld agentic eval | frozen compact interface (d_s={d_s}, r={r}) | ALFWORLD_DATA={adata}")

    train_games = list_games(SPLIT_DIR, "train", adata, limit=args.reg_games)
    test_games = list_games(SPLIT_DIR, "test", adata, limit=args.n_games)
    print(f"games: {len(train_games)} for registration / {len(test_games)} for eval")

    if args.mode == "compact":
        K = torch.randn(r, d_s, device="cuda"); K = (K / K.norm(dim=-1, keepdim=True)).requires_grad_(True)
        V = torch.zeros(r, d_s, device="cuda", requires_grad=True)
        M = KVSkill(K={li: K for li in layers}, V={li: V for li in layers}, d_s=d_s, text=skill_text, model_name=HUB)
        opt = torch.optim.Adam([K, V], lr=args.lr)
        trainables = [K, V]
    else:
        from kvskill_registration.derive import derive_skill
        M = derive_skill(model, tok, skill_text, layers, 512).to("cuda", torch.float32)
        itf.requires_grad_(True)
        norm_params = [p for nm, p in model.named_parameters() if "norm" in nm.lower()]
        for p in norm_params:
            p.data = p.data.float(); p.requires_grad_(True)
        opt = torch.optim.AdamW([{"params": itf.parameters(), "lr": 2e-4},
                                 {"params": norm_params, "lr": 5e-5}], weight_decay=1e-4)
        trainables = list(itf.parameters()) + norm_params

    def build_turn_ids(sys_p, task, obs_text, adm, target=None, history=None):
        adm_str = "\nAvailable actions:\n" + "\n".join(f"- {a}" for a in (adm or []))
        user = (f"Your task: {task}\n\nObservation:\n{obs_text}{adm_str}\n\n"
                f"Respond with a single line: Action: <your action>")
        msgs = [{"role": "system", "content": sys_p}]
        for role, content in (history or [])[-6:]:
            msgs.append({"role": role, "content": content[:3000]})
        msgs.append({"role": "user", "content": user[:6000]})
        p = _ids(tok, tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                 enable_thinking=False, return_tensors="pt"))
        if target is None:
            return p, None, 0
        a = _ids(tok, tok(f"Action: {target}", return_tensors="pt", add_special_tokens=False))
        ids = torch.cat([p, a], 1); lab = ids.clone(); lab[:, :p.shape[1]] = -100
        return ids, lab, a.shape[1]

    print("registering AlfWorld skill (text-teacher imitation over registration games)...", flush=True)
    step = 0
    for g in train_games:
        if step >= args.reg_steps:
            break
        try:
            env = AlfWorldEnv(g["gamefile"], max_steps=args.max_turns)
            obs = env.reset()
        except Exception as e:
            print(f"  skip {g['id']}: {e}"); continue
        history = []
        for _ in range(min(12, args.max_turns)):
            adm = obs["admissible"]
            if not adm:
                break
            inj.skill = None
            tp, _, _ = build_turn_ids(f"{ALFWORLD_SYSTEM}\n\n## Loaded Skill\n{skill_text}", env._task, obs["observation"], adm, history=history)
            with torch.no_grad():
                tgen = tok.decode(model.generate(input_ids=tp, max_new_tokens=32, do_sample=False)[0, tp.shape[1]:], skip_special_tokens=True)
            m = re.search(r"[Aa]ction:\s*(.+)", tgen)
            tgt = (m.group(1).strip() if m else adm[0]).strip().strip('"').rstrip(".")
            best = next((a for a in adm if a.lower() == tgt.lower()), None) or next((a for a in adm if a.lower() in tgt.lower() or tgt.lower() in a.lower()), adm[0])
            sids, slab, mlen = build_turn_ids(ALFWORLD_SYSTEM, env._task, obs["observation"], adm, target=best, history=history)
            inj.skill = M; inj.mag_terms.clear()
            out = model(input_ids=sids, labels=slab)
            loss = out.loss + (0.1 * torch.stack(inj.mag_terms).mean() if inj.mag_terms else 0)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainables, 1.0); opt.step()
            inj.skill = None
            step += 1
            history.append(("user", f"Observation:\n{obs['observation'][:600]}"))
            history.append(("assistant", f"Action: {best}"))
            stepres = env.step(best)
            if stepres["done"]:
                break
            obs = {"observation": stepres["observation"], "admissible": stepres["admissible"]}
        if step % 20 == 0:
            print(f"  reg step {step}/{args.reg_steps}", flush=True)
    if args.mode == "compact":
        torch.save({"K": K.detach().cpu(), "V": V.detach().cpu()}, f"{args.out}/alfworld.kv.pt")
    else:
        torch.save({"itf": itf.state_dict(),
                    "norms": {nm: p.detach().cpu() for nm, p in model.named_parameters() if "norm" in nm.lower()}},
                   f"{args.out}/alfworld_iface.pt")

    def run_condition(skill, text):
        wins = turns = 0
        for g in test_games:
            try:
                env = AlfWorldEnv(g["gamefile"], max_steps=args.max_turns)
            except Exception:
                continue
            res = run_rollout(model, tok, inj, skill, env, skill_text=text, max_turns=args.max_turns)
            wins += res.success; turns += res.turns
        n = len(test_games)
        return wins / n, turns / n

    print("\n==== ALFWORLD SUCCESS RATE (agentic, multi-turn) ====", flush=True)
    b_acc, b_t = run_condition(None, None); print(f"  base           : {b_acc:.3f}  (avg {b_t:.1f} turns)", flush=True)
    t_acc, t_t = run_condition(None, skill_text); print(f"  skill-as-text  : {t_acc:.3f}  (avg {t_t:.1f} turns)", flush=True)
    k_acc, k_t = run_condition(M, None); print(f"  KV-64KB skill  : {k_acc:.3f}  (avg {k_t:.1f} turns)", flush=True)
    print(f"\nSUMMARY  base {b_acc:.3f} | text {t_acc:.3f} | KV {k_acc:.3f}  (n={len(test_games)} games)")


if __name__ == "__main__":
    main()
