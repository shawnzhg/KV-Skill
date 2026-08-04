"""Arch dispatch tests for the Qwen3.5 hybrid family (qwen3_5 dense / qwen3_5_moe)."""

import pytest
import torch

from kvskill.hf.model import hybrid_family, rotary_embedding_and_rope

DENSE = "Qwen/Qwen3.5-4B"
MOE = "Qwen/Qwen3.6-35B-A3B"


def test_family_dispatch_dense():
    mod, prefix = hybrid_family(DENSE)
    assert mod.__name__.endswith("modeling_qwen3_5")
    assert prefix == "Qwen3_5"
    assert hasattr(mod, "Qwen3_5ForConditionalGeneration")


def test_family_dispatch_moe():
    mod, prefix = hybrid_family(MOE)
    assert mod.__name__.endswith("modeling_qwen3_5_moe")
    assert prefix == "Qwen3_5Moe"
    assert hasattr(mod, "Qwen3_5MoeForConditionalGeneration")
    assert hasattr(mod, "is_fast_path_available")


def test_family_rejects_non_hybrid(monkeypatch):
    import transformers

    class _DummyCfg:
        model_type = "qwen3"

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        lambda *a, **k: _DummyCfg())
    with pytest.raises(ValueError, match="qwen3"):
        hybrid_family("dummy/non-hybrid-model")


def test_rotary_dispatch():
    rot_d, rope_d = rotary_embedding_and_rope(DENSE)
    rot_m, rope_m = rotary_embedding_and_rope(MOE)
    assert rot_d.__name__ == "Qwen3_5TextRotaryEmbedding"
    assert rot_m.__name__ == "Qwen3_5MoeTextRotaryEmbedding"
    assert callable(rope_d) and callable(rope_m)


def test_hybrid_dims_moe():
    from transformers import AutoConfig

    from kvskill.hf.cache import HybridDims

    dims = HybridDims.from_config(AutoConfig.from_pretrained(MOE).get_text_config())
    assert dims.full_idx == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    assert len(dims.linear_idx) == 30
    assert (dims.n_kv, dims.n_q, dims.head_dim) == (2, 16, 256)
    assert (dims.conv_dim, dims.conv_kernel) == (8192, 4)
