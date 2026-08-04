"""Tier-0 smoke test for the external-branch KV-skill."""

import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvskill_registration import ModelInterface, ExternalSkillInjector, derive_skill, injection_layers


HUB = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
SNAP = os.path.join(HUB, "models--Qwen--Qwen3.5-4B", "snapshots")
MODEL = os.path.join(SNAP, os.listdir(SNAP)[0])


def main():
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev)
    model.eval().requires_grad_(False)

    d_m = model.config.get_text_config().hidden_size
    layers = injection_layers(model, [0.25, 0.5, 0.75, 1.0])
    print(f"d_m={d_m}  inject layers={layers}")

    skill = derive_skill(model, tok, "The secret code word is BANANA-47.", layers)
    print(f"derived skill: r={skill.rank}, d_s={skill.d_s}, layers={skill.layers}")

    itf = ModelInterface(d_m, skill.d_s, layers).to(dev)
    print(f"interface trainable params: {itf.num_params():,}")
    inj = ExternalSkillInjector(model, itf)

    ids = tok("Question: what is the secret code word? Answer:", return_tensors="pt")["input_ids"].to(dev)

    inj.unload()
    with torch.no_grad():
        base = model(input_ids=ids).logits[0, -1].float()
    inj.load(skill)
    with torch.no_grad():
        noop = model(input_ids=ids).logits[0, -1].float()
    d_noop = (noop - base).abs().max().item()
    print(f"B=0 no-op check: max logit delta = {d_noop:.2e} (expect ~0)")

    torch.nn.init.normal_(itf.B.weight, std=0.02)
    itf.gate_b.data.fill_(4.0)
    with torch.no_grad():
        opened = model(input_ids=ids).logits[0, -1].float()
    d_open = (opened - base).abs().max().item()
    print(f"opened-branch check: max logit delta = {d_open:.3f} (expect > 0)")

    itf.zero_grad()
    inj.load(skill)
    loss = model(input_ids=ids).logits[0, -1].float().log_softmax(-1).mean()
    loss.backward()
    g_itf = sum(p.grad.abs().sum().item() for p in itf.parameters() if p.grad is not None)
    g_bb = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    print(f"grad into interface: {g_itf:.3e} (>0)   grad into backbone: {g_bb:.3e} (0)")
    ok = d_noop < 1e-3 and d_open > 1e-3 and g_itf > 0 and g_bb == 0
    print("SMOKE PASS" if ok else "SMOKE FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
