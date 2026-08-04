"""Backbone-agnostic model loading and decoder-layer resolution."""
from __future__ import annotations

import torch


def load_backbone(hub: str, dtype=torch.bfloat16, device: str = "cuda"):
    from transformers import AutoModelForCausalLM
    try:
        m = AutoModelForCausalLM.from_pretrained(hub, dtype=dtype)
    except Exception:
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(hub, dtype=dtype)
    return m.to(device).eval().requires_grad_(False)


def text_config(model):
    c = model.config
    return c.get_text_config() if hasattr(c, "get_text_config") else c


def decoder_layers(model):
    candidates = (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "model.model.layers",
    )
    for path in candidates:
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "__len__") and len(obj) > 0 and hasattr(obj[0], "forward"):
            return obj
    raise AttributeError(
        f"cannot locate decoder layers on {type(model).__name__}; "
        f"add its path to backbone_utils.decoder_layers")


def injection_layer_indices(model, depths):
    L = text_config(model).num_hidden_layers
    return sorted({min(L - 1, int(rho * L)) for rho in depths})


_GPT_OSS_FINAL = "<|channel|>final<|message|>"
_GPT_OSS_ENDS = ("<|return|>", "<|end|>")


def is_gpt_oss(hub: str) -> bool:
    h = (hub or "").lower()
    return "gpt-oss" in h or "gpt_oss" in h


def chat_template_kwargs(hub: str) -> dict:
    if is_gpt_oss(hub):

        return {"reasoning_effort": "low"}
    return {"enable_thinking": False}


def skip_special_on_decode(hub: str) -> bool:
    return not is_gpt_oss(hub)


def final_channel(text: str, hub: str = "") -> str:
    if hub and not is_gpt_oss(hub):
        return text
    if _GPT_OSS_FINAL in text:
        text = text.rsplit(_GPT_OSS_FINAL, 1)[1]
    for end in _GPT_OSS_ENDS:
        if end in text:
            text = text.split(end, 1)[0]
    return text
