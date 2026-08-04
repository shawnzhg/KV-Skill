"""CPU tests for the ablation carriers and one GRPO step."""

from __future__ import annotations

import json
import os
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace


_DEFAULT_KVSKILL_ROOT = str(Path(__file__).resolve().parent.parent.parent)
os.environ.setdefault(
    "HF_HOME",
    os.path.join(os.environ.get("KVSKILL_ROOT", _DEFAULT_KVSKILL_ROOT), "hf_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

import kvskill


class _Enc(dict):

    def __init__(self, ids, return_tensors=None):
        v = torch.tensor([list(ids)])
        super().__init__(input_ids=v)
        self.input_ids = v


def tiny_flex(seed: int = 0):
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    from kvskill.dims import SkillDims

    cfg = AutoConfig.from_pretrained("Qwen/Qwen3.5-4B").get_text_config()
    cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size = 64, 8, 128
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 4, 2, 16
    cfg.layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 2
    cfg.linear_key_head_dim = cfg.linear_value_head_dim = 8
    cfg.linear_num_key_heads, cfg.linear_num_value_heads = 2, 4
    cfg.linear_conv_kernel_dim = 4
    cfg.vocab_size, cfg.eos_token_id, cfg.pad_token_id = 512, 1, 0
    torch.manual_seed(seed)
    model = Qwen3_5ForCausalLM(cfg).eval().requires_grad_(False)
    dims = SkillDims.from_config(cfg)
    assert dims.full_attn_layers == [3, 7], dims.full_attn_layers

    class StubTok:
        chat_template = ""
        pad_token_id, eos_token_id = 0, 1

        def apply_chat_template(self, messages, **kw):
            text = " ".join(m["content"] for m in messages)
            return [2 + (sum(map(ord, w)) % 500) for w in text.split()][:24]

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids)

        def __call__(self, text, return_tensors=None, **kw):
            ids = [2 + (sum(map(ord, w)) % 500) for w in text.split()] or [2]
            return _Enc(ids, return_tensors)

    return SimpleNamespace(model=model, text_model=model.model,
                           lm_head=model.lm_head, tokenizer=StubTok(),
                           device="cpu", dtype=torch.float32, dims=dims,
                           model_name="")


def stub_task(n_train=8, n_val=2):
    class T:
        name = "stub"
        train_items = [{"id": i, "q": f"question number {i} about thing {i%3}"}
                       for i in range(n_train)]
        val_items = [{"id": 100 + i, "q": f"val question {i}"}
                     for i in range(n_val)]

        def build_messages(self, it):
            return [{"role": "user", "content": it["q"]}]

        def reward(self, text, it):
            return 0.0

        def metric(self, text, it):
            return 0.0

    return T()


def naive_response_logprobs(model, full_embeds, prompt_len_with_prefix, resp):
    with torch.no_grad():
        logits = model(inputs_embeds=full_embeds.unsqueeze(0)).logits[0].float()
    lp = torch.log_softmax(logits, dim=-1)
    out = [lp[prompt_len_with_prefix + t - 1, tok] for t, tok in enumerate(resp)]
    return torch.stack(out)


def theta0_artifact(flex, path, *, d_s: int = 16, r: int = 4) -> str:
    from kvskill.artifact import KVSkillArtifact

    d = flex.dims
    depths = d.depths()
    g = torch.Generator().manual_seed(0)
    KVSkillArtifact(
        keys=[torch.zeros(d.n_kv, 0, d.head_dim) for _ in d.full_attn_layers],
        values=[torch.zeros(d.n_kv, 0, d.head_dim) for _ in d.full_attn_layers],
        cn_a=torch.randn(d_s, d.d_m, generator=g) / d.d_m ** 0.5,
        cn_b=torch.randn(d.d_m, d_s, generator=g) / d_s ** 0.5,
        cn_k=torch.randn(d_s, r, generator=g), cn_v=torch.zeros(d_s, r),
        cn_w=torch.zeros(d.d_m), cn_bl=torch.zeros(len(depths)),
        meta=dict(arch=d.model_type, base_model=getattr(flex, "model_name", ""),
                  position_mode="contiguous", logical_len=0,
                  stage="kvskill-init", is_kvskill=True,
                  full_attn_layers=list(d.full_attn_layers),
                  linear_layers=list(d.linear_layers), cn_depths=depths,
                  cn_rhos=[0.25, 0.5, 0.75, 1.0], cn_ds=d_s, cn_r=r,
                  cn_dm=d.d_m, cn_nlayers=d.n_layers, cn_seed=0,
                  cn_bl_init=0.0, cn_s0_shape=list(d.s0_shape),
                  cn_conv0_shape=list(d.conv0_shape), cn_v_init="zero",
                  cn_v_fro=0.0)).save(path)
    return path


def test_lora_identity_and_fidelity():
    from kvskill.ablation.carriers import LoRACarrier
    from kvskill.runtime import generate_batch

    flex = tiny_flex()
    ids = torch.randint(2, 512, (2, 12))
    with torch.no_grad():
        ref_logits = flex.model(input_ids=ids).logits
    ref_gen = generate_batch(flex, prompt_rows=[r.tolist() for r in ids],
                             eos_ids={1}, pad_id=0, max_new_tokens=6,
                             temperature=0.0)
    car = LoRACarrier(flex, rank=4, seed=0)
    assert len(car.mods) == 8, len(car.mods)
    assert car.num_trainable() == sum(
        4 * (m.base.in_features + m.base.out_features)
        for m in car.mods.values())
    with torch.no_grad():
        new_logits = flex.model(input_ids=ids).logits
    assert torch.equal(ref_logits, new_logits), \
        "LoRA B=0 must be bitwise identity on logits"
    new_gen = car.generate([r.tolist() for r in ids], eos_ids={1}, pad_id=0,
                           max_new_tokens=6, temperature=0.0)
    assert new_gen == ref_gen, "LoRA B=0 must not change greedy generation"

    lp = car.logprobs([ids[0].tolist()], [[5, 6, 7]], 0, grad=False)
    lp_ref = car.logprobs([ids[0].tolist()], [[5, 6, 7]], 0, grad=False,
                          ref=True)
    assert torch.equal(lp, lp_ref)
    car.remove()
    with torch.no_grad():
        assert torch.equal(flex.model(input_ids=ids).logits, ref_logits), \
            "remove() must restore the bare base"


def test_softprefix_logprobs_and_generate():
    from kvskill.ablation.carriers import SoftPrefixCarrier
    from kvskill.runtime import generate_batch

    flex = tiny_flex()
    n = 5
    car = SoftPrefixCarrier(flex, n_tokens=n, init="random", init_std=0.5,
                            seed=1)
    assert car.num_trainable() == n * 64
    embed = flex.text_model.embed_tokens

    prompts = [[7, 8, 9, 10, 11, 12], [13, 14, 15]]
    resps = [[20, 21, 22, 23], [30, 31]]
    lp = car.logprobs(prompts, resps, 0, grad=False)
    off = 0
    for p, r in zip(prompts, resps):
        with torch.no_grad():
            full = torch.cat([car.P.detach(),
                              embed(torch.tensor(p + r))], dim=0)
        want = naive_response_logprobs(flex.model, full, n + len(p), r)
        got = lp[off:off + len(r)]
        assert torch.allclose(got, want, atol=1e-5), \
            (got - want).abs().max().item()
        off += len(r)
    assert off == lp.numel()


    lp_single = car.logprobs(prompts[:1], resps[:1], 0, grad=False)
    assert torch.allclose(lp[: len(resps[0])], lp_single, atol=1e-5)


    tstar = [40, 41, 42, 43, 44]
    with torch.no_grad():
        car.P.copy_(embed(torch.tensor(tstar)).float())
    got = car.generate([prompts[0]], eos_ids={1}, pad_id=0, max_new_tokens=6,
                       temperature=0.0)
    want = generate_batch(flex, prompt_rows=[tstar + prompts[0]], eos_ids={1},
                          pad_id=0, max_new_tokens=6, temperature=0.0)
    assert got == want, (got, want)


    with tempfile.TemporaryDirectory() as td:
        seedf = os.path.join(td, "initial.md")
        open(seedf, "w").write("alpha beta gamma")
        c2 = SoftPrefixCarrier(flex, n_tokens=8, init="seed",
                               seed_text_path=seedf)
        ids = flex.tokenizer("alpha beta gamma").input_ids[0]
        with torch.no_grad():
            emb = embed(ids).float()
        reps = -(-8 // emb.shape[0])
        assert torch.equal(c2.P.detach(), emb.repeat(reps, 1)[:8])


def _prefixkv_ref_logprobs(flex, car, prompt, resp):
    from transformers import DynamicCache

    ids = torch.tensor([list(prompt) + list(resp)])
    n, T = car.plen, ids.shape[1]
    cache = DynamicCache(config=flex.model.config)
    for li, m in car.mods.items():
        k, v = m._prefix(1, flex.dtype)
        cache.update(k, v, li)
    with torch.no_grad():
        logits = flex.model(input_ids=ids,
                            attention_mask=torch.ones(1, n + T,
                                                      dtype=torch.long),
                            past_key_values=cache,
                            use_cache=True).logits[0].float()
    lp = torch.log_softmax(logits, dim=-1)
    return torch.stack([lp[len(prompt) + t - 1, tok]
                        for t, tok in enumerate(resp)])


def test_prefixkv_logprobs_and_generate():
    from kvskill.ablation.carriers import PrefixKVCarrier

    flex = tiny_flex()
    car = PrefixKVCarrier(flex, plen=6, init="random", init_std=0.5, seed=2)
    assert len(car.mods) == 2, car.mods
    assert car.num_trainable() == 2 * 2 * 6 * car.kv_dim

    prompts = [[7, 8, 9, 10, 11, 12], [13, 14, 15]]
    resps = [[20, 21, 22, 23], [30, 31]]
    lp = car.logprobs(prompts, resps, 0, grad=False)
    off = 0
    for p, r in zip(prompts, resps):
        want = _prefixkv_ref_logprobs(flex, car, p, r)
        got = lp[off:off + len(r)]
        assert torch.allclose(got, want, atol=1e-5), \
            (got - want).abs().max().item()
        off += len(r)
    assert off == lp.numel()


    lp_single = car.logprobs(prompts[:1], resps[:1], 0, grad=False)
    assert torch.allclose(lp[: len(resps[0])], lp_single, atol=1e-5)


    lp_ref = car.logprobs(prompts[:1], resps[:1], 0, grad=False, ref=True)
    assert torch.equal(lp_single, lp_ref)


    got_gen = car.generate([prompts[0]], eos_ids={1}, pad_id=0,
                           max_new_tokens=5, temperature=0.0)[0]
    ids = list(prompts[0])
    for _ in range(5):
        pos = (torch.arange(len(ids)) + car.plen).unsqueeze(0)
        with torch.no_grad():
            h = flex.text_model(input_ids=torch.tensor([ids]),
                                position_ids=pos,
                                use_cache=False).last_hidden_state
            nxt = int(flex.lm_head(h[0, -1]).argmax())
        if nxt == 1:
            break
        ids.append(nxt)
    assert got_gen == ids[len(prompts[0]):], (got_gen, ids[len(prompts[0]):])


    flex.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    lp_ck = car.logprobs(prompts, resps, 0, grad=True, grad_checkpoint=True)
    assert torch.allclose(lp_ck.detach(), lp, atol=1e-5)
    lp_ck.sum().backward()
    for m in car.mods.values():
        assert m.k_p.grad is not None and float(m.k_p.grad.norm()) > 0
        assert m.v_p.grad is not None and float(m.v_p.grad.norm()) > 0
        m.k_p.grad = m.v_p.grad = None
    car.remove()


    from transformers import DynamicCache
    with tempfile.TemporaryDirectory() as td:
        seedf = os.path.join(td, "initial.md")
        open(seedf, "w").write("alpha beta gamma delta")
        c2 = PrefixKVCarrier(flex, plen=3, init="text", seed_text_path=seedf)
        ids2 = flex.tokenizer("alpha beta gamma delta").input_ids[0]
        cache = DynamicCache(config=flex.model.config)
        with torch.no_grad():
            flex.model(input_ids=ids2.unsqueeze(0), past_key_values=cache,
                       use_cache=True)
        assert c2.n_seed_tokens == int(ids2.numel())
        for li, m in c2.mods.items():
            k = cache.layers[li].keys[0].transpose(0, 1).reshape(
                int(ids2.numel()), -1)
            v = cache.layers[li].values[0].transpose(0, 1).reshape(
                int(ids2.numel()), -1)
            assert torch.equal(m.k_p.detach(), k[:3].float())
            assert torch.equal(m.v_p.detach(), v[:3].float())
        c2.remove()


def test_prefixkv_len0_identity():
    from kvskill.ablation.carriers import (PrefixKVCarrier, plain_logprobs)
    from kvskill.runtime import generate_batch

    flex = tiny_flex()
    ids = torch.randint(2, 512, (2, 10))
    with torch.no_grad():
        ref_logits = flex.model(input_ids=ids).logits
    ref_gen = generate_batch(flex, prompt_rows=[r.tolist() for r in ids],
                             eos_ids={1}, pad_id=0, max_new_tokens=5,
                             temperature=0.0)
    car = PrefixKVCarrier(flex, plen=0, init="random")
    assert car.num_trainable() == 0 and not car.mods
    with torch.no_grad():
        assert torch.equal(flex.model(input_ids=ids).logits, ref_logits), \
            "plen=0 must leave the base bitwise untouched"
    got = car.generate([r.tolist() for r in ids], eos_ids={1}, pad_id=0,
                       max_new_tokens=5, temperature=0.0)
    assert got == ref_gen
    lp = car.logprobs([ids[0].tolist()], [[5, 6, 7]], 0, grad=False)
    want = plain_logprobs(flex, [ids[0].tolist()], [[5, 6, 7]], 0, grad=False)
    assert torch.equal(lp, want)


def _one_unskipped_step(tr, max_tries=6):
    for step in range(1, max_tries + 1):
        stats = tr.train_step(step)
        if not stats.get("skipped"):
            return stats
    raise AssertionError(f"no un-skipped step in {max_tries} tries "
                         f"(synthetic-reward groups all degenerate?)")


def _trainer(flex, carrier, tmp, **kw):
    from kvskill.ablation.grpo_hf import AblationConfig, AblationTrainer
    cfg = AblationConfig(bench="stub", out_dir=tmp, steps=1, pps=2,
                         group_size=4, max_new=8, max_prompt_tokens=64,
                         lr=1e-2, beta_kl=0.01, beta_ent=0.05,
                         synthetic_reward=True, seed=7, **kw)
    return AblationTrainer(cfg, flex=flex, task=stub_task(), carrier=carrier)


def test_grpo_step_softprefix():
    from kvskill.ablation.carriers import SoftPrefixCarrier

    flex = tiny_flex()
    car = SoftPrefixCarrier(flex, n_tokens=4, init="random", seed=3)
    with tempfile.TemporaryDirectory() as td:
        tr = _trainer(flex, car, td)
        stats = _one_unskipped_step(tr)
        assert stats.get("base_params_with_grad") == 0, stats
        assert stats["dP_norm"] > 0, "P did not move after opt.step"
        assert "ratio_mean" in stats and abs(stats["ratio_mean"] - 1.0) < 1e-5, \
            "on-policy contract: ratio must be exactly 1"
        assert "kl_ref" in stats and "grad_max" in stats


def test_grpo_step_lora():
    from kvskill.ablation.carriers import LoRACarrier

    flex = tiny_flex()
    w_before = flex.text_model.layers[3].self_attn.q_proj.weight.detach().clone()
    car = LoRACarrier(flex, rank=2, seed=3)
    with tempfile.TemporaryDirectory() as td:
        tr = _trainer(flex, car, td)
        stats = _one_unskipped_step(tr)
        assert stats.get("base_params_with_grad") == 0, stats
        assert stats["dB_norm"] > 0, "lora_B did not escape zero"
        w_after = car.mods["L3.q_proj"].base.weight.detach()
        assert torch.equal(w_before, w_after), "base weights must stay frozen"


def test_grpo_step_prefixkv():
    from kvskill.ablation.carriers import PrefixKVCarrier

    flex = tiny_flex()
    w_before = flex.text_model.layers[3].self_attn.q_proj.weight.detach().clone()
    car = PrefixKVCarrier(flex, plen=4, init="random", init_std=0.3, seed=3)
    with tempfile.TemporaryDirectory() as td:
        tr = _trainer(flex, car, td)
        stats = _one_unskipped_step(tr)
        assert stats.get("base_params_with_grad") == 0, stats
        assert stats["dK_norm"] > 0 or stats["dV_norm"] > 0, \
            "prefix KV did not move after opt.step"
        w_after = car.mods[3].base.q_proj.weight.detach()
        assert torch.equal(w_before, w_after), "base weights must stay frozen"
        car.remove()


def test_grpo_step_kvskill():
    from kvskill.ablation.carriers import SkillCarrier

    flex = tiny_flex()
    with tempfile.TemporaryDirectory() as td:
        base = theta0_artifact(flex, os.path.join(td, "theta0"))
        car = SkillCarrier(flex, base, seed=3)
        assert float(car.theta.V.detach().norm()) == 0.0
        tr = _trainer(flex, car, os.path.join(td, "out"))
        stats = _one_unskipped_step(tr)
        assert stats.get("base_params_with_grad") == 0, stats
        assert stats["Vnorm"] > 0, "V did not escape zero (dL/dV path dead?)"
        car.branch.remove()


def test_save_load_roundtrip():
    from kvskill.ablation.carriers import (LoRACarrier, PrefixKVCarrier,
                                           SoftPrefixCarrier, load_carrier)

    flex = tiny_flex()
    with tempfile.TemporaryDirectory() as td:
        sp = SoftPrefixCarrier(flex, n_tokens=6, init="random", seed=5)
        with torch.no_grad():
            sp.P.add_(torch.randn_like(sp.P))
        p1 = os.path.join(td, "sp")
        sp.save(p1, step=17, extra={"bench": "stub"})
        sp2 = load_carrier(p1, flex)
        assert sp2.name == "softprefix"
        assert torch.equal(sp2.P.detach().cpu(), sp.P.detach().cpu())

        lc = LoRACarrier(flex, rank=3, seed=5)
        with torch.no_grad():
            for m in lc.mods.values():
                m.lora_B.add_(torch.randn_like(m.lora_B) * 0.1)
        want = {k: (m.lora_A.detach().clone(), m.lora_B.detach().clone())
                for k, m in lc.mods.items()}
        p2 = os.path.join(td, "lora")
        lc.save(p2, step=17)
        lc.remove()
        lc2 = load_carrier(p2, flex)
        assert lc2.name == "lora" and lc2.rank == 3
        for k, m in lc2.mods.items():
            assert torch.equal(m.lora_A.detach(), want[k][0])
            assert torch.equal(m.lora_B.detach(), want[k][1])
        lc2.remove()

        pk = PrefixKVCarrier(flex, plen=5, init="random", seed=6)
        with torch.no_grad():
            for m in pk.mods.values():
                m.k_p.add_(torch.randn_like(m.k_p) * 0.1)
                m.v_p.add_(torch.randn_like(m.v_p) * 0.1)
        want_kv = {li: (m.k_p.detach().clone(), m.v_p.detach().clone())
                   for li, m in pk.mods.items()}
        p3 = os.path.join(td, "pk")
        pk.save(p3, step=17, extra={"bench": "stub"})
        pk.remove()
        pk2 = load_carrier(p3, flex)
        assert pk2.name == "prefixkv" and pk2.plen == 5
        for li, m in pk2.mods.items():
            assert torch.equal(m.k_p.detach(), want_kv[li][0])
            assert torch.equal(m.v_p.detach(), want_kv[li][1])

            assert torch.equal(m.ref_k, want_kv[li][0])
        pk2.remove()


class Skip(Exception):
    pass


_MM_TEXT = dict(hidden_size=64, num_hidden_layers=8, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, intermediate_size=128,
                linear_num_value_heads=2, linear_num_key_heads=1,
                linear_key_head_dim=16, linear_value_head_dim=16,
                linear_conv_kernel_dim=4, full_attention_interval=4)
_MM_VISION = dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2,
                  out_hidden_size=64)
_MM_CACHE: dict = {}


def tiny_mm_flex():
    if "flex" in _MM_CACHE:
        return _MM_CACHE["flex"]
    try:
        import PIL
    except ImportError as e:
        raise Skip(f"needs Pillow — put $R/envs/site-docvqa on PYTHONPATH ({e})")
    import json
    import shutil

    import transformers
    from huggingface_hub import snapshot_download

    from kvskill.dims import FlexAuto

    real = "Qwen/Qwen3.5-4B"
    try:
        src = snapshot_download(real, allow_patterns=["*.json", "*.jinja", "*.txt"])
    except Exception as e:
        raise Skip(f"no local {real} config/processor: {e}")
    cfg = transformers.AutoConfig.from_pretrained(real)
    for k, v in _MM_TEXT.items():
        setattr(cfg.text_config, k, v)
    for k, v in _MM_VISION.items():
        setattr(cfg.vision_config, k, v)
    cfg.text_config.layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 2
    cfg.tie_word_embeddings = True
    out = tempfile.mkdtemp(prefix="abl-tinyvl-")
    torch.manual_seed(0)
    transformers.AutoModelForImageTextToText.from_config(cfg).save_pretrained(out)
    for name in os.listdir(src):
        if name == "config.json" or name.endswith(".safetensors"):
            continue
        if name.endswith((".json", ".jinja", ".txt")):
            shutil.copy(os.path.join(src, name), os.path.join(out, name))

    with open(os.path.join(out, "generation_config.json"), "w") as f:
        json.dump({"eos_token_id": [cfg.text_config.eos_token_id]}, f)
    flex = FlexAuto(out, device="cpu", dtype=torch.float32, multimodal=True)
    assert flex.dims.full_attn_layers == [3, 7], flex.dims.full_attn_layers
    _MM_CACHE["flex"] = flex
    return flex


def _tiny_page():
    if "img" in _MM_CACHE:
        return _MM_CACHE["img"]
    import random

    from PIL import Image
    random.seed(0)
    img = Image.new("RGB", (96, 96))
    img.putdata([(random.randrange(256), random.randrange(256),
                  random.randrange(256)) for _ in range(96 * 96)])
    path = os.path.join(tempfile.mkdtemp(prefix="abl-page-"), "page.png")
    img.save(path)
    _MM_CACHE["img"] = path
    return path


def stub_mm_task(n_train=4, n_val=2):
    img = _tiny_page()

    class T:
        name = "stubmm"
        is_multimodal = True
        cut_first_answer = False
        train_items = [{"id": i, "q": f"what is at spot {i}?", "image_path": img}
                       for i in range(n_train)]
        val_items = [{"id": 100 + i, "q": f"val spot {i}", "image_path": img}
                     for i in range(n_val)]

        def build_messages(self, it):
            return [{"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": [
                        {"type": "text", "text": it["q"]},
                        {"type": "image", "image": it["image_path"]}]}]

        def reward(self, text, it):
            return 0.0

        def metric(self, text, it):
            return 0.0

        def hard_metric(self, text, it):
            return 0.0

    return T()


class _PlainShell:
    name = "lora"

    def _set_ref(self, flag):
        pass


def _mm_prompts(flex, task, n=2):
    from kvskill.ablation.mm_bridge import build_prompt
    return [build_prompt(flex, task, it) for it in task.train_items[:n]]


def _naive_mm_logprobs(flex, prompt, resp):
    from kvskill.mm import mm_forward, stack_mm
    ids = torch.tensor([list(prompt.ids) + list(resp)])
    mm = stack_mm([prompt], ids.shape[1], "cpu", torch.float32)
    with torch.no_grad():
        logits = flex.lm_head(mm_forward(flex, ids, mm))[0].float()
    lp = torch.log_softmax(logits, dim=-1)
    return torch.stack([lp[len(prompt) + t - 1, tok]
                        for t, tok in enumerate(resp)])


def test_mm_capture_is_bitwise_production_forward():
    from kvskill.ablation.mm_bridge import merged_stream
    from kvskill.hf.batching import _pad_batch
    from kvskill.mm import mm_forward, stack_mm

    flex = tiny_mm_flex()
    ps = _mm_prompts(flex, stub_mm_task())
    img_id = flex.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert sum(1 for t in ps[0].ids if t == img_id) > 4, \
        "the processor did not expand the image placeholder"
    ids, _, _, _ = _pad_batch(ps, [[20, 21, 22], [30, 31]],
                              flex.tokenizer.pad_token_id, "cpu")
    mm = stack_mm(ps, ids.shape[1], "cpu", torch.float32)
    kw = merged_stream(flex, ids, mm)
    assert kw["inputs_embeds"].shape[:2] == ids.shape
    assert kw["position_ids"] is not None and kw["position_ids"].shape[-1] == ids.shape[1]
    with torch.no_grad():
        assert torch.equal(mm_forward(flex, ids, mm),
                           flex.text_model(**kw).last_hidden_state), \
            "capture+replay diverged from mm_forward"


def test_mm_logprobs_batch():
    from kvskill.ablation import mm_bridge

    flex = tiny_mm_flex()
    ps = _mm_prompts(flex, stub_mm_task())
    resps = [[20, 21, 22], [30, 31]]
    pid = flex.tokenizer.pad_token_id
    lp = mm_bridge.logprobs(flex, _PlainShell(), ps, resps, pid, grad=False)
    off = 0
    for p, r in zip(ps, resps):
        want = _naive_mm_logprobs(flex, p, r)
        got = lp[off:off + len(r)]
        assert torch.allclose(got, want, atol=1e-4), \
            (got - want).abs().max().item()
        off += len(r)
    assert off == lp.numel()
    lp1 = mm_bridge.logprobs(flex, _PlainShell(), ps[:1], resps[:1], pid,
                             grad=False)
    assert torch.allclose(lp[: len(resps[0])], lp1, atol=1e-5)


def test_mm_softprefix_position_semantics():
    from kvskill.ablation import mm_bridge
    from kvskill.ablation.carriers import SoftPrefixCarrier
    from kvskill.mm import MMPrompt

    flex = tiny_mm_flex()
    ps = _mm_prompts(flex, stub_mm_task())
    resps = [[20, 21, 22], [30, 31]]
    pid = flex.tokenizer.pad_token_id
    n = 4
    car = SoftPrefixCarrier(flex, n_tokens=n, init="random", init_std=0.3, seed=1)
    assert car.num_trainable() == n * 64
    tstar = [77, 88, 99, 111]
    with torch.no_grad():
        car.P.copy_(flex.text_model.embed_tokens(torch.tensor(tstar)).float())
    got = mm_bridge.logprobs(flex, car, ps, resps, pid, grad=False)

    explicit = []
    for p in ps:
        extra = {}
        for k, v in p.extra.items():
            if k.endswith("token_type_ids"):
                extra[k] = torch.cat(
                    [torch.zeros(1, n, *v.shape[2:], dtype=v.dtype), v], dim=1)
            else:
                extra[k] = v
        explicit.append(MMPrompt(ids=tstar + list(p.ids), text=p.text,
                                 images=p.images, extra=extra))
    want = mm_bridge.logprobs(flex, _PlainShell(), explicit, resps, pid,
                              grad=False)
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max().item()


    lp = mm_bridge.logprobs(flex, car, ps[:1], resps[:1], pid, grad=True)
    lp.sum().backward()
    assert car.P.grad is not None and float(car.P.grad.norm()) > 0
    own = {id(t) for t in car.trainable()}
    assert sum(1 for q in flex.model.parameters()
               if q.grad is not None and id(q) not in own) == 0
    car.P.grad = None


def test_mm_generate_matches_production():
    from kvskill.ablation import mm_bridge
    from kvskill.mm import generate_mm
    from kvskill.chat import stop_token_ids

    flex = tiny_mm_flex()
    ps = _mm_prompts(flex, stub_mm_task())
    eos = stop_token_ids(flex.tokenizer,
                         getattr(flex.model, "generation_config", None))
    pid = flex.tokenizer.pad_token_id
    want = generate_mm(flex, ps, eos_ids=eos, pad_id=pid, max_new_tokens=6,
                       temperature=0.0, chunk=1)
    got = mm_bridge.generate(flex, _PlainShell(), ps, eos_ids=eos, pad_id=pid,
                             max_new_tokens=6, temperature=0.0, chunk=1)
    assert got == want, (got, want)
    got2 = mm_bridge.generate(flex, _PlainShell(), ps, eos_ids=eos, pad_id=pid,
                              max_new_tokens=6, temperature=0.0, chunk=2)
    assert got2 == got, (got2, got)

    lazy = mm_bridge.generate(flex, _PlainShell(), [(lambda p=p: p) for p in ps],
                              eos_ids=eos, pad_id=pid, max_new_tokens=6,
                              temperature=0.0, chunk=1)
    assert lazy == want


def _cache_route_logprobs(flex, carrier, p, resp):
    from transformers import DynamicCache

    from kvskill.ablation.mm_bridge import merged_stream
    from kvskill.mm import stack_mm

    n_pre = carrier.n_tokens if carrier.name == "softprefix" else 0
    plen = carrier.plen if carrier.name == "prefixkv" else 0
    ids = torch.tensor([list(p.ids)])
    mask = torch.ones(1, ids.shape[1], dtype=torch.long)
    kw = merged_stream(flex, ids, stack_mm([p], ids.shape[1], "cpu",
                                           torch.float32), attention_mask=mask)
    emb, pos = kw["inputs_embeds"], kw["position_ids"]
    if n_pre:
        emb = torch.cat([carrier.P.detach().unsqueeze(0), emb], dim=1)
        head = torch.arange(n_pre).expand(pos.shape[0], 1, n_pre)
        pos = torch.cat([head, pos + n_pre], dim=-1)
    if plen:
        pos = pos + plen
    cache = DynamicCache(config=flex.text_model.config)
    for li, mod in (carrier.mods.items() if plen else ()):
        cache.update(*mod._prefix(1, torch.float32), li)
    am = torch.ones(1, n_pre + plen + ids.shape[1], dtype=torch.long)
    out = []
    with torch.no_grad():
        h = flex.text_model(inputs_embeds=emb, position_ids=pos,
                            attention_mask=am, past_key_values=cache,
                            use_cache=True).last_hidden_state[:, -1]
        nxt = int(pos[..., -1].max()) + 1
        for t, tok in enumerate(resp):
            out.append(torch.log_softmax(flex.lm_head(h).float(), -1)[0, tok])
            if t == len(resp) - 1:
                break
            e = flex.text_model.embed_tokens(torch.tensor([tok])).unsqueeze(1)
            am = torch.cat([am, torch.ones(1, 1, dtype=torch.long)], dim=1)
            h = flex.text_model(
                inputs_embeds=e,
                position_ids=torch.full((pos.shape[0], 1, 1), nxt + t,
                                        dtype=torch.long),
                attention_mask=am, past_key_values=cache,
                use_cache=True).last_hidden_state[:, -1]
    return torch.stack(out)


def test_mm_rollout_learner_cross_route():
    from kvskill.ablation import mm_bridge
    from kvskill.ablation.carriers import PrefixKVCarrier, SoftPrefixCarrier

    flex = tiny_mm_flex()
    ps = _mm_prompts(flex, stub_mm_task(), n=1)
    resp = [[20, 21, 22, 23]]
    pid = flex.tokenizer.pad_token_id

    for car, tag in ((_PlainShell(), "plain"),
                     (SoftPrefixCarrier(flex, n_tokens=4, init="random",
                                        init_std=0.3, seed=1), "softprefix")):
        want = _cache_route_logprobs(flex, car, ps[0], resp[0])
        got = mm_bridge.logprobs(flex, car, ps, resp, pid, grad=False)
        assert torch.allclose(got, want, atol=1e-4), \
            (tag, (got - want).abs().max().item())

    pk = PrefixKVCarrier(flex, plen=5, init="random", init_std=0.3, seed=2)
    assert len(pk.mods) == 2 and pk.num_trainable() == 2 * 2 * 5 * pk.kv_dim
    try:
        want = _cache_route_logprobs(flex, pk, ps[0], resp[0])
        got = mm_bridge.logprobs(flex, pk, ps, resp, pid, grad=False)
        assert torch.allclose(got, want, atol=1e-4), \
            (got - want).abs().max().item()

        ref = mm_bridge.logprobs(flex, pk, ps, resp, pid, grad=False, ref=True)
        assert torch.equal(got, ref)

        from kvskill.chat import stop_token_ids
        eos = stop_token_ids(flex.tokenizer,
                             getattr(flex.model, "generation_config", None))
        gen = mm_bridge.generate(flex, pk, ps, eos_ids=eos, pad_id=pid,
                                 max_new_tokens=4, temperature=0.0, chunk=1)[0]
        step = []
        for _ in range(4):
            from kvskill.ablation.mm_bridge import merged_stream
            from kvskill.mm import stack_mm
            ids = torch.tensor([list(ps[0].ids) + step])
            kw = merged_stream(flex, ids, stack_mm([ps[0]], ids.shape[1], "cpu",
                                                   torch.float32))
            kw["position_ids"] = kw["position_ids"] + pk.plen
            with torch.no_grad():
                h = flex.text_model(**kw).last_hidden_state
                nxt = int(flex.lm_head(h[0, -1]).argmax())
            if nxt in eos:
                break
            step.append(nxt)
        assert gen == step, (gen, step)
    finally:
        pk.remove()


def _mm_trainer(flex, carrier, tmp, **kw):
    from kvskill.ablation.grpo_hf import AblationConfig, AblationTrainer
    cfg = AblationConfig(bench="stubmm", out_dir=tmp, steps=1, pps=2,
                         group_size=4, max_new=6, max_prompt_tokens=4096,
                         lr=1e-2, beta_kl=0.01, beta_ent=0.05,
                         synthetic_reward=True, seed=7, mm_rollout_chunk=4, **kw)
    return AblationTrainer(cfg, flex=flex, task=stub_mm_task(),
                           carrier=carrier)


def test_mm_grpo_step_all_carriers():
    from kvskill.ablation.carriers import (SkillCarrier, LoRACarrier,
                                           PrefixKVCarrier, SoftPrefixCarrier)

    flex = tiny_mm_flex()

    def kvskill_artifact(td):
        return theta0_artifact(flex, os.path.join(td, "theta0"))

    with tempfile.TemporaryDirectory() as td:
        cases = [
            ("softprefix", lambda: SoftPrefixCarrier(flex, n_tokens=4,
                                                     init="random", seed=3),
             lambda s: s["dP_norm"] > 0),
            ("lora", lambda: LoRACarrier(flex, rank=2, seed=3),
             lambda s: s["dB_norm"] > 0),
            ("prefixkv", lambda: PrefixKVCarrier(flex, plen=4, init="random",
                                                 init_std=0.3, seed=3),
             lambda s: s["dK_norm"] > 0 or s["dV_norm"] > 0),
            ("KV-Skill", lambda: SkillCarrier(flex, kvskill_artifact(td),
                                                   seed=3),
             lambda s: s["Vnorm"] > 0),
        ]
        w0 = flex.text_model.layers[3].self_attn.q_proj
        w0 = getattr(w0, "weight", None)
        w0 = w0.detach().clone() if w0 is not None else None
        for name, build, moved in cases:
            car = build()
            try:
                tr = _mm_trainer(flex, car, os.path.join(td, f"out-{name}"))
                assert tr.mm and tr.carrier.name == name
                stats = _one_unskipped_step(tr)
                assert stats.get("base_params_with_grad") == 0, (name, stats)
                assert moved(stats), (name, stats)
                assert abs(stats.get("ratio_mean", 9) - 1.0) < 1e-5, (name, stats)
            finally:
                for m in ("remove",):
                    if hasattr(car, m):
                        getattr(car, m)()
                if name == "KV-Skill":
                    car.branch.remove()
        if w0 is not None:
            assert torch.equal(
                flex.text_model.layers[3].self_attn.q_proj.weight.detach(), w0), \
                "base weights must stay frozen through every multimodal arm"


def _tiny_real_flex(model_name: str, over: dict, *, layer_types=None,
                    seed: int = 0):
    from transformers import AutoConfig, AutoModelForCausalLM

    from kvskill.dims import SkillDims

    try:
        cfg = AutoConfig.from_pretrained(model_name).get_text_config()
    except Exception as e:
        raise Skip(f"no local config for {model_name}: {e}")
    for k, v in over.items():
        setattr(cfg, k, v)
    if layer_types is not None:
        cfg.layer_types = layer_types
    cfg.vocab_size, cfg.eos_token_id, cfg.pad_token_id = 512, 1, 0
    cfg.quantization_config = None
    torch.manual_seed(seed)


    model = AutoModelForCausalLM.from_config(cfg).float()
    model = model.eval().requires_grad_(False)
    dims = SkillDims.from_config(cfg)

    class StubTok:
        chat_template = ""
        pad_token_id, eos_token_id, bos_token_id = 0, 1, 2

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids)

        def __call__(self, text, return_tensors=None, **kw):
            ids = [2 + (sum(map(ord, w)) % 500) for w in text.split()] or [2]
            return _Enc(ids, return_tensors)

    return SimpleNamespace(model=model, text_model=model.model,
                           lm_head=model.lm_head, tokenizer=StubTok(),
                           device="cpu", dtype=torch.float32, dims=dims,
                           text_cfg=cfg, model_name="")


def _assert_cross_route_greedy(flex, car, prompt, n_new=5):
    got = car.generate([prompt], eos_ids={1}, pad_id=0, max_new_tokens=n_new,
                       temperature=0.0)[0]
    ids = list(prompt)
    for _ in range(n_new):
        pos = (torch.arange(len(ids)) + car.plen).unsqueeze(0)
        with torch.no_grad():
            h = flex.text_model(input_ids=torch.tensor([ids]), position_ids=pos,
                                use_cache=False).last_hidden_state
            nxt = int(flex.lm_head(h[0, -1]).argmax())
        if nxt == 1:
            break
        ids.append(nxt)
    assert got == ids[len(prompt):], (got, ids[len(prompt):])


def test_mla_carriers_glm():
    from kvskill.ablation.carriers import (
        LoRACarrier,
        PrefixKVCarrier,
        probe_kv_geometry,
    )


    flex = _tiny_real_flex("zai-org/GLM-4.7-Flash", dict(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=2, intermediate_size=128, moe_intermediate_size=32,
        n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
        first_k_dense_replace=1, num_nextn_predict_layers=0,
        q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8,
        qk_rope_head_dim=4, qk_head_dim=12,
        v_head_dim=12))
    assert flex.dims.full_attn_layers == [0, 1, 2, 3], flex.dims.full_attn_layers

    n_kv, hd_k, hd_v = probe_kv_geometry(flex, 0)
    assert (n_kv, hd_k, hd_v) == (2, 12, 12), (n_kv, hd_k, hd_v)

    assert int(flex.dims.head_dim) != hd_k, flex.dims.head_dim

    attn0 = flex.text_model.layers[0].self_attn
    assert LoRACarrier._targets_for(attn0) == ("q_b_proj", "kv_b_proj", "o_proj")
    lora = LoRACarrier(flex, rank=2, seed=1)
    per_r = sum(getattr(flex.text_model.layers[li].self_attn, t).base.in_features
                + getattr(flex.text_model.layers[li].self_attn, t).base.out_features
                for li in flex.dims.full_attn_layers
                for t in ("q_b_proj", "kv_b_proj", "o_proj"))
    assert lora.num_trainable() == 2 * per_r, (lora.num_trainable(), per_r)
    ids = torch.tensor([[7, 8, 9, 10]])
    with torch.no_grad():
        got = flex.model(input_ids=ids).logits
    lora.remove()
    with torch.no_grad():
        want = flex.model(input_ids=ids).logits
    assert torch.equal(got, want)

    car = PrefixKVCarrier(flex, plen=3, init="random", init_std=0.3, seed=2)
    assert car.kv_dim == 2 * 12 and not car.sliding_layers
    assert car.num_trainable() == 2 * 4 * 3 * car.kv_dim
    _assert_cross_route_greedy(flex, car, [7, 8, 9, 10, 11, 12])
    car.remove()


def test_sliding_attention_carriers_gptoss():
    from kvskill.ablation.carriers import (
        LoRACarrier,
        PrefixKVCarrier,
        probe_kv_geometry,
    )

    flex = _tiny_real_flex("openai/gpt-oss-20b", dict(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, intermediate_size=64,
        num_local_experts=4, num_experts_per_tok=2, experts_per_token=2,
        sliding_window=8),
        layer_types=["sliding_attention", "full_attention"] * 2)
    assert flex.dims.full_attn_layers == [0, 1, 2, 3], flex.dims.full_attn_layers
    assert probe_kv_geometry(flex, 0) == (2, 16, 16)

    attn0 = flex.text_model.layers[0].self_attn
    assert LoRACarrier._targets_for(attn0) == ("q_proj", "k_proj", "v_proj",
                                               "o_proj")

    car = PrefixKVCarrier(flex, plen=3, init="random", init_std=0.3, seed=3)
    assert car.sliding_layers == [0, 2], car.sliding_layers
    assert car.kv_dim == 32 and car.num_trainable() == 2 * 4 * 3 * 32


    _assert_cross_route_greedy(flex, car, [7, 8, 9, 10, 11, 12, 13, 14])
    car.remove()


def stub_bc_task(n_train=8, *, metric_value=0.0):
    class T:
        name = "stubbc"
        train_items = [{"id": i, "q": f"question number {i} about thing {i%3}",
                        "answers": [f"answer {i}"]} for i in range(n_train)]
        val_items = [{"id": 100 + i, "q": f"val question {i}",
                      "answers": [f"val answer {i}"]} for i in range(2)]

        def build_messages(self, it):
            return [{"role": "user", "content": it["q"]}]

        def reward(self, text, it):
            return metric_value

        def metric(self, text, it):
            return metric_value

    return T()


def _bc_trainer(flex, carrier, tmp, task=None, **kw):
    from kvskill.ablation.bc_single import BCConfig, BCTrainer
    d = dict(out_dir=tmp, bench="searchqa", epochs=1, batch_turns=2, lr=1e-2,
             max_prompt_tokens=64, max_target_tokens=8, verify_min=0.0,
             holdout_frac=0.25, log_every=0, seed=7)
    d.update(kw)
    return BCTrainer(BCConfig(**d), flex=flex, task=task or stub_bc_task(),
                     carrier=carrier)


def test_bc_gold_targets_match_verifier():
    from kvskill.ablation.bc_single import (gold_target_text,
                                            render_gold_target, score_target)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    except Exception as e:
        raise Skip(f"no local Qwen3.5-4B tokenizer: {e}")
    try:
        from kvskill.rl.tasks import DocVQATask, LiveMathTask, SearchQATask

        import skillopt.envs.docvqa.evaluator
        import skillopt.envs.livemathematicianbench.evaluator
        import skillopt.envs.searchqa.evaluator
    except Exception as e:
        raise Skip(f"skillopt evaluators unavailable: {e}")

    class _Shell:
        def __init__(self, cls):
            self.cls = cls
            self.cut_first_answer = getattr(cls, "cut_first_answer", True)
            self.name = cls.name

        def metric(self, text, item):
            return self.cls.metric(self, text, item)

    cases = [
        ("searchqa", SearchQATask,
         [{"answers": ["Abraham Lincoln", "Lincoln"]},
          {"answers": ["12 September 1953"]},
          {"answers": ["the New York Times"]},
          {"answers": ["Kurt Gödel — logician"]}]),
        ("livemath", LiveMathTask,
         [{"correct_choice": {"label": "B", "text": "x^2"},
           "choices": [{"label": "A", "text": "x"}, {"label": "B", "text": "x^2"}]},
          {"correct_choice": {"label": "D", "text": "none"},
           "choices": [{"label": c, "text": c} for c in "ABCD"]}]),
        ("docvqa", DocVQATask,
         [{"answers": ["1,234.56"]}, {"answers": ["Denmark", "denmark"]},
          {"answers": ["05/12/1998"]}]),
    ]
    eos = int(tok.eos_token_id)
    for bench, cls, items in cases:
        shell = _Shell(cls)
        for it in items:
            ids, cut = render_gold_target(tok, bench, it, eos_id=eos,
                                          max_target_tokens=64)
            assert not cut, (bench, it)
            assert ids[-1] == eos, "target must end in EOS (or the policy never stops)"
            s = score_target(shell, tok, ids, it, harmony=False)
            assert s >= 0.999, (bench, it, s, gold_target_text(bench, it))

        bad = dict(items[0])
        if bench == "livemath":
            bad["correct_choice"] = {"label": "A", "text": "x"}
            ids, _ = render_gold_target(tok, bench, bad, eos_id=eos,
                                        max_target_tokens=64)
            bad["correct_choice"] = {"label": "B", "text": "x^2"}
        else:
            bad["answers"] = ["zzz definitely not the gold zzz"]
            ids, _ = render_gold_target(tok, bench, bad, eos_id=eos,
                                        max_target_tokens=64)
            bad["answers"] = items[0]["answers"]
        assert score_target(_Shell(cls), tok, ids, bad, harmony=False) < 0.999, \
            f"{bench}: a wrong answer also scored — the gate would be vacuous"

    ids, cut = render_gold_target(tok, "searchqa",
                                  {"answers": ["a " * 200]}, eos_id=eos,
                                  max_target_tokens=8)
    assert cut and len(ids) == 8 and ids[-1] == eos, (cut, len(ids), ids[-1])


def _naive_ce(flex, prompt, resp):
    ids = torch.tensor([list(prompt) + list(resp)])
    with torch.no_grad():
        logits = flex.model(input_ids=ids).logits[0].float()
    lp = torch.log_softmax(logits, dim=-1)
    return -sum(float(lp[len(prompt) + t - 1, tok]) for t, tok in enumerate(resp))


def test_bc_ce_masks_response_only():
    from kvskill.ablation.carriers import SkillCarrier

    flex = tiny_flex()
    with tempfile.TemporaryDirectory() as td:
        car = SkillCarrier(flex, theta0_artifact(flex, os.path.join(td, "c0")),
                               seed=3)
        try:
            tr = _bc_trainer(flex, car, os.path.join(td, "out"))
            batch = [(0, [11, 12, 13]), (3, [21, 22])]
            nll, n_tok, dropped = tr.batch_nll(batch, grad=False)
            assert not dropped and n_tok == 5, (n_tok, dropped)
            want = sum(_naive_ce(flex, tr._train_prompt(i), t) for i, t in batch)
            assert abs(float(nll) - want) < 1e-3, (float(nll), want)

            _, n2, _ = tr.batch_nll([(5, [11, 12, 13]), (6, [21, 22])], grad=False)
            assert n2 == n_tok
        finally:
            car.branch.remove()


def test_bc_train_kvskill_roundtrip():
    from kvskill.ablation.carriers import SkillCarrier, load_carrier

    flex = tiny_flex()
    w0 = flex.text_model.layers[3].self_attn.q_proj.weight.detach().clone()
    with tempfile.TemporaryDirectory() as td:
        car = SkillCarrier(flex, theta0_artifact(flex, os.path.join(td, "c0")),
                               seed=3)
        out = os.path.join(td, "out")
        try:
            tr = _bc_trainer(flex, car, out, epochs=2)
            gate = tr.run()
            assert float(car.theta.V.detach().norm()) > 0, "V did not leave 0"
            assert torch.equal(flex.text_model.layers[3].self_attn.q_proj.weight
                               .detach(), w0), "base weights must stay frozen throughout"
            assert isinstance(gate, dict) and "ce_train" in gate
            meta = json.loads(open(os.path.join(out, "artifact-last",
                                                "meta.json")).read())
            assert meta["stage"] == "ablation-bc" and meta["is_kvskill"]
            bc = meta["bc"]
            assert bc["bc_mode"] == "gold" and bc["carrier"] == "KV-Skill"
            assert len(bc["ce_train_per_epoch"]) == 2
            assert bc["disaster_gate"]["ce_holdout_theta0"] is not None
            want = {n: t.detach().clone() for n, t in
                    (("A", car.theta.A), ("B", car.theta.B), ("K", car.theta.K),
                     ("V", car.theta.V), ("w", car.theta.wg), ("b", car.theta.bl))}
        finally:
            car.branch.remove()
        car2 = load_carrier(os.path.join(out, "artifact-last"), flex)
        try:
            assert car2.name == "KV-Skill"
            got = {"A": car2.theta.A, "B": car2.theta.B, "K": car2.theta.K,
                   "V": car2.theta.V, "w": car2.theta.wg, "b": car2.theta.bl}
            for n, t in want.items():
                assert torch.equal(got[n].detach().float().cpu(),
                                   t.float().cpu()), n
        finally:
            car2.branch.remove()


def test_bc_train_softprefix_and_reject_mode():
    from kvskill.ablation.carriers import SoftPrefixCarrier, load_carrier

    flex = tiny_flex()
    with tempfile.TemporaryDirectory() as td:
        car = SoftPrefixCarrier(flex, n_tokens=4, init="random", seed=3)
        out = os.path.join(td, "sp")
        tr = _bc_trainer(flex, car, out)
        tr.run()
        assert tr.carrier.stats()["dP_norm"] > 0, "P did not move"
        car2 = load_carrier(os.path.join(out, "artifact-last"), flex)
        assert car2.name == "softprefix"
        assert torch.equal(car2.P.detach().cpu(), car.P.detach().cpu())
        meta = json.loads(open(os.path.join(out, "artifact-last",
                                            "meta.json")).read())
        assert meta["stage"] == "ablation-bc" and meta["carrier"] == "softprefix"


        car3 = SoftPrefixCarrier(flex, n_tokens=4, init="random", seed=4)
        tr3 = _bc_trainer(flex, car3, os.path.join(td, "rej"),
                          task=stub_bc_task(4, metric_value=1.0),
                          bc_mode="reject", rs_group=2, rs_max_new=4,
                          rs_chunk=4, max_items=4)
        pairs, hold, stats = tr3.build_pairs()
        assert stats["mode"] == "reject" and stats["rs_sampled"] == 8
        assert pairs, "reject mode produced no targets at all"
        for _, t in pairs + hold:
            assert t[-1] == tr3.eos_id, "reject targets must also end in EOS"


def test_bc_mm_pairs_and_ce():
    from kvskill.ablation.carriers import SoftPrefixCarrier

    flex = tiny_mm_flex()
    task = stub_mm_task()
    for it in task.train_items:
        it["answers"] = [f"gold {it['id']}"]
    car = SoftPrefixCarrier(flex, n_tokens=3, init="random", seed=3)
    with tempfile.TemporaryDirectory() as td:
        tr = _bc_trainer(flex, car, td, task=task, max_prompt_tokens=4096,
                         batch_turns=2, mm_cache_items=2)
        assert tr.mm and tr.carrier.name == "softprefix"
        pairs, hold, stats = tr.build_pairs()
        assert pairs and stats["verify_dropped"] == 0
        nll, n_tok, dropped = tr.batch_nll(pairs[:2], grad=False)
        assert not dropped and n_tok == sum(len(t) for _, t in pairs[:2])
        assert torch.isfinite(nll) and float(nll) > 0
        assert len(tr._mm_cache) <= 2, "FIFO cache cap failed (images would fill up main memory)"


TESTS = [test_lora_identity_and_fidelity,
         test_softprefix_logprobs_and_generate,
         test_prefixkv_logprobs_and_generate,
         test_prefixkv_len0_identity,
         test_grpo_step_softprefix,
         test_grpo_step_lora,
         test_grpo_step_prefixkv,
         test_grpo_step_kvskill,
         test_save_load_roundtrip,
         test_mm_capture_is_bitwise_production_forward,
         test_mm_logprobs_batch,
         test_mm_softprefix_position_semantics,
         test_mm_generate_matches_production,
         test_mm_rollout_learner_cross_route,
         test_mm_grpo_step_all_carriers,
         test_mla_carriers_glm,
         test_sliding_attention_carriers_gptoss,
         test_bc_gold_targets_match_verifier,
         test_bc_ce_masks_response_only,
         test_bc_train_kvskill_roundtrip,
         test_bc_train_softprefix_and_reject_mode,
         test_bc_mm_pairs_and_ce]

if __name__ == "__main__":
    failed = skipped = 0
    for fn in TESTS:
        try:
            fn()
            print(f"PASS {fn.__name__}", flush=True)
        except Skip as e:
            skipped += 1
            print(f"SKIP {fn.__name__}: {e}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}\n{traceback.format_exc()}", flush=True)
    print(f"{len(TESTS) - failed - skipped}/{len(TESTS)} passed"
          + (f", {skipped} skipped" if skipped else ""))
    raise SystemExit(1 if failed else 0)
