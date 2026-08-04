"""GPU regression tests for batched generation and sequential cache reuse on the flex model."""

import os

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.model]

MODEL = os.environ.get("KVSKILL_TEST_MODEL", "Qwen/Qwen3.5-4B")
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def flex():
    from transformers import AutoTokenizer
    from cartridges.models.qwen.modeling_qwen3 import FlexQwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(MODEL)
    m = FlexQwen3ForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok


def _empty_cache(m):
    from cartridges.cache import AttnConfig, TrainableCache
    return TrainableCache(config=AttnConfig(
        n_layers=m.config.num_hidden_layers, n_heads=m.config.num_key_value_heads,
        head_dim=m.config.head_dim))


@requires_gpu
def test_batched_matches_solo_answer(flex):
    import re

    from kvskill.chat import stop_token_ids
    from kvskill.rl.rollout import sample_packed

    m, tok = flex
    eos = stop_token_ids(tok, getattr(m, "generation_config", None))
    cases = [(2, 3, "5"), (10, 20, "30"), (7, 8, "15")]
    prompts = [tok(f"Compute {a}+{b}. Reply with only the number.",
                   return_tensors="pt").input_ids[0].tolist() for a, b, _ in cases]

    def first_int(ids):
        mm = re.search(r"-?\d+", tok.decode(ids))
        return mm.group() if mm else None

    solo = [sample_packed(m, _empty_cache(m), [p], eos_token_ids=eos,
                          max_new_tokens=16, temperature=0.0).response_ids[0] for p in prompts]
    batched = sample_packed(m, _empty_cache(m), prompts, eos_token_ids=eos,
                            max_new_tokens=16, temperature=0.0).response_ids
    for (a, b_, gold), s, bt in zip(cases, solo, batched):
        assert first_int(s) == first_int(bt) == gold, \
            f"{a}+{b_}: solo={first_int(s)} batched={first_int(bt)} gold={gold}"


@requires_gpu
def test_sequential_cache_sizes_dont_corrupt(flex):
    from cartridges.cache import AttnConfig, TrainableCache
    from kvskill.chat import stop_token_ids
    from kvskill.rl.rollout import sample_packed

    m, tok = flex
    eos = stop_token_ids(tok, getattr(m, "generation_config", None))
    p = tok("Compute 12+30. Answer with the number only.", return_tensors="pt").input_ids[0].tolist()

    def out(cache):
        return sample_packed(m, cache, [p], eos_token_ids=eos, max_new_tokens=16,
                             temperature=0.0).response_ids[0][:4]

    before = out(_empty_cache(m))
    H, d = m.config.num_key_value_heads, m.config.head_dim
    pslot = TrainableCache(
        config=AttnConfig(n_layers=m.config.num_hidden_layers, n_heads=H, head_dim=d),
        init_keys=[torch.randn(1, H, 32, d, device="cuda", dtype=torch.bfloat16) * 0.1
                   for _ in range(m.config.num_hidden_layers)],
        init_values=[torch.randn(1, H, 32, d, device="cuda", dtype=torch.bfloat16) * 0.1
                     for _ in range(m.config.num_hidden_layers)],
        num_frozen_tokens=1,
    ).to("cuda")
    _ = out(pslot)
    after = out(_empty_cache(m))
    assert before == after, f"empty-cache output changed after a p-slot eval: {before} vs {after}"
