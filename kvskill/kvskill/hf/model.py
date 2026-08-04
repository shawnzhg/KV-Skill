"""FlexQwen3_5 loader: a frozen stock Qwen3.5-family text model plus injection dims."""

from __future__ import annotations

from functools import lru_cache

import torch

from kvskill.hf.cache import HybridDims

MODEL_ID_DEFAULT = "Qwen/Qwen3.5-4B"


_HYBRID_FAMILIES = {
    "qwen3_5": ("qwen3_5", "Qwen3_5"),
    "qwen3_5_moe": ("qwen3_5_moe", "Qwen3_5Moe"),
}


@lru_cache(maxsize=8)
def hybrid_family(model_name: str):
    import importlib

    from transformers import AutoConfig

    mt = AutoConfig.from_pretrained(model_name).model_type
    if mt not in _HYBRID_FAMILIES:
        raise ValueError(
            f"{model_name}: model_type {mt!r} is not a supported hybrid family "
            f"(expected one of {sorted(_HYBRID_FAMILIES)})")
    sub, prefix = _HYBRID_FAMILIES[mt]
    mod = importlib.import_module(f"transformers.models.{sub}.modeling_{sub}")
    return mod, prefix


def rotary_embedding_and_rope(model_name: str):
    mod, prefix = hybrid_family(model_name)
    return getattr(mod, f"{prefix}TextRotaryEmbedding"), mod.apply_rotary_pos_emb


class FlexQwen3_5:

    def __init__(self, model_name: str = MODEL_ID_DEFAULT, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16):
        from transformers import AutoTokenizer

        mq, prefix = hybrid_family(model_name)
        cls = getattr(mq, f"{prefix}ForConditionalGeneration")

        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = cls.from_pretrained(model_name, dtype=dtype).to(device)
        self.model.eval()
        self.model.requires_grad_(False)

        self.fast_path = bool(mq.is_fast_path_available)
        if self.fast_path:
            import warnings
            warnings.warn(
                f"{mq.__name__} fast path active (fla + causal_conv1d): rollout decode is "
                "fine (no_grad); learner uses the differentiable chunk kernel, but "
                "causal_conv1d_fn gradients are NOT yet validated on this stack — "
                "verify the gradient path before trusting training on this env.",
                stacklevel=2,
            )

        self.text_cfg = self.model.config.get_text_config()
        self.text_model = self.model.model.language_model
        self.lm_head = self.model.lm_head
        self.dims = HybridDims.from_config(self.text_cfg)
