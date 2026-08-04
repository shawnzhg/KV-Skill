"""Derives a KV-skill from skill text by prefilling it and harvesting."""

from __future__ import annotations

import torch

from kvskill_registration.skill import KVSkill


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def injection_layers(model, depths: list[float]) -> list[int]:
    L = model.config.get_text_config().num_hidden_layers if hasattr(
        model.config, "get_text_config") else model.config.num_hidden_layers
    idx = sorted({min(L - 1, int(rho * L)) for rho in depths})
    return idx


@torch.no_grad()
def derive_skill(model, tokenizer, text: str, layers: list[int], max_tokens: int = 0,
                 long_mode: str = "truncate") -> KVSkill:
    dev = model.device
    captured: dict[int, torch.Tensor] = {}
    handles = []
    from kvskill_registration.backbone_utils import decoder_layers
    blocks = decoder_layers(model)
    for li in layers:
        layer = blocks[li]

        def hook(mod, args, output, li=li):
            hs = output[0] if isinstance(output, tuple) else output
            captured[li] = hs.detach()[0]

        handles.append(layer.register_forward_hook(hook))

    try:
        enc = tokenizer(text, return_tensors="pt")
        ids = enc["input_ids"].to(dev)
        if max_tokens and ids.shape[1] > max_tokens and long_mode == "truncate":
            ids = ids[:, :max_tokens]
        model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    if max_tokens and long_mode in ("pool", "stride"):
        for li in list(captured):
            h = captured[li]
            T = h.shape[0]
            if T <= max_tokens:
                continue
            if long_mode == "stride":
                idx = torch.linspace(0, T - 1, max_tokens, device=h.device).long()
                captured[li] = h[idx]
            else:
                edges = torch.linspace(0, T, max_tokens + 1, device=h.device).long()
                captured[li] = torch.stack([h[edges[i]:max(edges[i + 1], edges[i] + 1)].mean(0)
                                            for i in range(max_tokens)])

    d_s = model.config.get_text_config().hidden_size if hasattr(
        model.config, "get_text_config") else model.config.hidden_size
    K, V = {}, {}
    for li in layers:
        h = captured[li].float()
        h = h / (h.norm(dim=-1, keepdim=True) + 1e-6)
        K[li] = h.clone()
        V[li] = h.clone()
    return KVSkill(K=K, V=V, d_s=d_s, text=text,
                   model_name=getattr(model.config, "_name_or_path", "model"),
                   meta={"num_tokens": K[layers[0]].shape[0]})
