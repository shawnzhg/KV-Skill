"""Reads a per-architecture dimension table off the model config."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


MODEL_DIMS: dict[str, dict] = {}


@dataclass
class SkillDims:
    d_m: int
    n_layers: int

    full_attn_layers: list[int] = field(default_factory=list)
    linear_layers: list[int] = field(default_factory=list)
    s0_shape: list[int] = field(default_factory=list)
    conv0_shape: list[int] = field(default_factory=list)
    n_kv: int = 1
    head_dim: int = 1
    model_type: str = ""

    @classmethod
    def from_config(cls, cfg) -> "SkillDims":
        text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        L = int(text.num_hidden_layers)

        lt = list(getattr(text, "layer_types", None) or [])
        linear_idx = [i for i, t in enumerate(lt) if t == "linear_attention"]
        s0_shape: list[int] = []
        conv0_shape: list[int] = []
        if linear_idx and hasattr(text, "linear_key_head_dim"):
            conv_dim = (text.linear_key_head_dim * text.linear_num_key_heads * 2
                        + text.linear_value_head_dim * text.linear_num_value_heads)
            s0_shape = [text.linear_num_value_heads, text.linear_key_head_dim,
                        text.linear_value_head_dim]
            conv0_shape = [conv_dim, text.linear_conv_kernel_dim]
        else:
            linear_idx = []
        full_idx = [i for i in range(L) if i not in set(linear_idx)]
        n_q = int(getattr(text, "num_attention_heads", 1))
        d = cls(
            d_m=int(text.hidden_size),
            n_layers=L,
            full_attn_layers=full_idx,
            linear_layers=linear_idx,
            s0_shape=s0_shape,
            conv0_shape=conv0_shape,
            n_kv=int(getattr(text, "num_key_value_heads", n_q)),
            head_dim=int(getattr(text, "head_dim", 0)
                         or (int(text.hidden_size) // max(1, n_q))),
            model_type=str(getattr(text, "model_type", "")),
        )
        for k, v in MODEL_DIMS.get(str(getattr(cfg, "model_type", "")), {}).items():
            setattr(d, k, v)
        return d

    def depths(self, rhos=(0.25, 0.5, 0.75, 1.0)) -> list[int]:
        return sorted({int(rho * self.n_layers) - 1 for rho in rhos})


def _find_layer_stack(model, n_layers: int):
    import torch.nn as nn

    def ok(m):
        st = getattr(m, "layers", None)
        return isinstance(st, nn.ModuleList) and len(st) == n_layers

    inner = getattr(model, "model", None)
    if inner is not None and ok(inner):
        return inner
    for _, m in model.named_modules():
        if ok(m):
            return m
    raise RuntimeError(
        f"{type(model).__name__}: no submodule with a {n_layers}-layer "
        "`.layers` ModuleList — add the path to kvskill.dims")


def _find_mm_wrapper(model, text_model):
    for _, m in model.named_modules():
        if getattr(m, "language_model", None) is text_model:
            return m
    raise RuntimeError(
        f"{type(model).__name__}: no submodule holds the text stack as "
        "`.language_model` — the multimodal forward has nowhere to run the "
        "vision merge (see kvskill.mm.mm_forward)")


class _SoftCappedHead(torch.nn.Module):

    def __init__(self, head: torch.nn.Module, cap: float):
        super().__init__()
        self.head = head
        self.cap = float(cap)

    def forward(self, x):
        return torch.tanh(self.head(x).float() / self.cap) * self.cap


class FlexAuto:

    def __init__(self, model_name: str, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, *, strict: bool = True,
                 multimodal: bool = False):
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        cfg = AutoConfig.from_pretrained(model_name)
        self.dims = SkillDims.from_config(cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.multimodal = bool(multimodal)
        self.processor = None
        self.mm_model = None
        if multimodal:
            from transformers import AutoProcessor

            from kvskill.mm import config_is_multimodal

            if not config_is_multimodal(cfg):
                raise ValueError(
                    f"{model_name}: no vision tower in its config "
                    "(no vision_config / image token) — this backbone cannot "
                    "run an image benchmark")
            self.processor = AutoProcessor.from_pretrained(model_name)
            loader = AutoModelForImageTextToText
        else:
            loader = AutoModelForCausalLM
        model, info = loader.from_pretrained(
            model_name, dtype=dtype, output_loading_info=True)
        missing = [k for k in info["missing_keys"]]
        if strict and missing:
            raise RuntimeError(
                f"{model_name}: {len(missing)} weights were NOT loaded "
                f"(e.g. {missing[:5]}) — refusing to train on a partly random base")
        self.model = model.to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.text_cfg = cfg.get_text_config()
        self.text_model = _find_layer_stack(self.model, self.dims.n_layers)
        self.lm_head = self.model.get_output_embeddings()
        assert self.lm_head is not None, f"{model_name}: no output embedding"

        cap = getattr(self.text_cfg, "final_logit_softcapping", None)
        self.logit_softcap = float(cap) if cap else None
        if self.logit_softcap:
            self.lm_head = _SoftCappedHead(self.lm_head, self.logit_softcap)
            print(f"[FlexAuto] final_logit_softcapping={self.logit_softcap} "
                  f"-> lm_head wrapped (matches ForCausalLM.forward and vLLM)",
                  flush=True)
        if multimodal:
            self.mm_model = _find_mm_wrapper(self.model, self.text_model)

            img = (getattr(cfg, "image_token_id", None)
                   or getattr(cfg, "image_token_index", None))
            assert self.tokenizer.pad_token_id != img, (
                f"{model_name}: pad_token_id == image_token_id ({img}); padding "
                "would forge image placeholders")

    def __repr__(self):
        d = self.dims
        mm = ", multimodal" if self.multimodal else ""
        return (f"FlexAuto({self.model_name}, type={d.model_type}, d_m={d.d_m}, "
                f"L={d.n_layers}, linear_layers={len(d.linear_layers)}{mm})")
