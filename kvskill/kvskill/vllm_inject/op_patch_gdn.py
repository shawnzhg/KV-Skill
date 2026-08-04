
"""Associative-operator branch for the Gated DeltaNet (linear-attention)."""
from __future__ import annotations

import json
import os
import threading

import torch

_LOCK = threading.Lock()
_MODULES: dict[int, object] = {}
_STAGED_PATH: str | None = None
_CUR = None


def _branch(q: torch.Tensor, *, l2norm: bool, heads_last_dim: bool = False):
    mod = _CUR
    if mod is None:
        return None
    w, b, g = mod._kvsg_w, mod._kvsg_b, mod._kvsg_g
    if l2norm:
        qf = q.float()
        q = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6)
    q = (q * mod._kvsg_scale).to(w.dtype)
    hv = w.shape[0]
    if q.shape[-2] != hv:
        q = q.repeat_interleave(hv // q.shape[-2], dim=-2)
    u = torch.einsum("...hd,hde->...he", q, w) + b
    return u * g.to(u.dtype).unsqueeze(-1)


def _stage_into_module(mod, w, b, g_logit) -> None:
    h = mod._kvsg_w.shape[0]
    if w.shape[0] != h:
        tp = getattr(mod, "tp_size", 1)
        rank = w.shape[0] // max(1, tp)
        if rank != h:
            raise RuntimeError(
                f"op_patch_gdn: payload has {w.shape[0]} value heads, buffer has "
                f"{h} (tp_size={tp}) — shard mismatch")
        off = getattr(mod, "tp_rank", 0) * h
        w, b, g_logit = w[off:off + h], b[off:off + h], g_logit[off:off + h]
    mod._kvsg_w.copy_(w.to(device=mod._kvsg_w.device, dtype=mod._kvsg_w.dtype))
    mod._kvsg_b.copy_(b.to(device=mod._kvsg_b.device, dtype=mod._kvsg_b.dtype))
    mod._kvsg_g.copy_(torch.sigmoid(g_logit.float()).to(
        device=mod._kvsg_g.device, dtype=mod._kvsg_g.dtype))


def stage_payload(path: str | None = None, *, force: bool = False) -> int:
    global _STAGED_PATH
    path = path or os.environ.get("KVSKILL_THETA_PATH", "")
    with _LOCK:
        if not path or not _MODULES:
            return 0
        if _STAGED_PATH == path and not force:
            return len(_MODULES)
        from safetensors import safe_open

        n = 0
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("op_gdn") != "1":
                for mod in _MODULES.values():
                    mod._kvsg_w.zero_(); mod._kvsg_b.zero_(); mod._kvsg_g.zero_()
                _STAGED_PATH = path
                return 0
            hook = meta.get("op_gdn_hook", "prenorm")
            if hook != "prenorm":
                raise RuntimeError(
                    f"op_patch_gdn: payload hook {hook!r} is not supported on the "
                    "vLLM path (only 'prenorm'); re-init the artifact with "
                    "--hook prenorm or run the rollout on hf_batch")
            for lid in json.loads(meta["op_gdn_layers"]):
                mod = _MODULES.get(int(lid))
                if mod is None:
                    continue
                _stage_into_module(mod, f.get_tensor(f"op.{lid}.wg"),
                                   f.get_tensor(f"op.{lid}.bg"),
                                   f.get_tensor(f"op.{lid}.gg"))
                n += 1
        _STAGED_PATH = path
        print(f"[op_patch_gdn] staged GDN operators into {n} layers from {path}",
              flush=True)
        return n


def invalidate() -> None:
    global _STAGED_PATH
    with _LOCK:
        _STAGED_PATH = None
    stage_payload()


def apply_patch() -> None:
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as _m
    from vllm.model_executor.models.utils import extract_layer_index

    cls = _m.QwenGatedDeltaNetAttention
    if getattr(cls, "_kvskill_gdn_patched", False):
        return

    _orig_init = cls.__init__

    def _init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        prefix = kwargs.get("prefix", "")
        if not prefix:
            for a in args:
                if isinstance(a, str) and ".layers." in a:
                    prefix = a
                    break
        lid = extract_layer_index(prefix) if prefix else -1
        self._kvskill_layer_idx = lid
        tp = getattr(self, "tp_size", 1)
        hv, k, v = self.num_v_heads // tp, self.head_k_dim, self.head_v_dim
        self._kvsg_scale = float(k) ** -0.5
        self.register_buffer("_kvsg_w", torch.zeros(hv, k, v,
                             dtype=torch.bfloat16), persistent=False)
        self.register_buffer("_kvsg_b", torch.zeros(hv, v,
                             dtype=torch.bfloat16), persistent=False)
        self.register_buffer("_kvsg_g", torch.zeros(hv,
                             dtype=torch.float32), persistent=False)
        if lid >= 0:
            with _LOCK:
                _MODULES[lid] = self


    def _mark(fn):
        def wrapped(self, *a, **kw):
            global _CUR
            prev = _CUR
            _CUR = self
            try:
                return fn(self, *a, **kw)
            finally:
                _CUR = prev
        return wrapped


    def _wrap_chunk(fn):
        def wrapped(self, *a, **kw):
            o, st = fn(self, *a, **kw)
            q = kw.get("q", a[0] if a else None)
            u = _branch(q, l2norm=bool(kw.get("use_qk_l2norm_in_kernel", True)))
            if u is None:
                return o, st
            o = o + u.to(o.dtype)
            core = kw.get("core_attn_out")
            if core is not None:
                flat = o.reshape(-1)
                core.reshape(-1)[: flat.numel()].copy_(flat)
            return o, st
        return wrapped


    _orig_fused = _m.fused_sigmoid_gating_delta_rule_update

    def _fused(*a, **kw):
        o, st = _orig_fused(*a, **kw)
        u = _branch(kw["q"], l2norm=bool(kw.get("use_qk_l2norm_in_kernel", False)))
        return (o if u is None else o + u.to(o.dtype)), st


    _orig_packed = _m.fused_recurrent_gated_delta_rule_packed_decode

    def _packed(*a, **kw):
        r = _orig_packed(*a, **kw)
        mod = _CUR
        if mod is None:
            return r
        mixed_qkv = kw["mixed_qkv"]
        out = kw["out"]
        k_dim = mod.key_dim // getattr(mod, "tp_size", 1)
        q = mixed_qkv[:, :k_dim].view(mixed_qkv.shape[0], -1, mod.head_k_dim)
        u = _branch(q, l2norm=bool(kw.get("use_qk_l2norm_in_kernel", False)))
        out.add_(u.view_as(out).to(out.dtype))
        return r

    cls.__init__ = _init
    cls._forward_core = _mark(cls._forward_core)
    cls._forward_core_decode_non_spec = _mark(cls._forward_core_decode_non_spec)
    for name in ("forward_cuda", "forward_native", "forward_cutedsl"):
        setattr(_m.ChunkGatedDeltaRule, name,
                _wrap_chunk(getattr(_m.ChunkGatedDeltaRule, name)))
    _m.fused_sigmoid_gating_delta_rule_update = _fused
    _m.fused_recurrent_gated_delta_rule_packed_decode = _packed
    cls._kvskill_gdn_patched = True
    print("[op_patch_gdn] patched QwenGatedDeltaNetAttention (static W branch)",
          flush=True)


apply_patch()
