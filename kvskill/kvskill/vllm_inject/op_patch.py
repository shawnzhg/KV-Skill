
"""Associative-operator branch for vLLM's Qwen3Next full-attention layers."""
from __future__ import annotations

import json
import os
import threading

import torch

_LOCK = threading.Lock()
_MODULES: dict[int, object] = {}
_STAGED_PATH: str | None = None


def _fit_w(mod, w, b):
    want = mod._kvs_w.dim()
    if w.dim() == want:
        return w, b
    if w.dim() == 3 and want == 4:
        G = mod._kvs_w.shape[1]
        return (w.unsqueeze(1).expand(w.shape[0], G, *w.shape[1:]).contiguous(),
                b.unsqueeze(1).expand(b.shape[0], G, *b.shape[1:]).contiguous())
    raise RuntimeError(
        f"op_patch: payload op_w is {w.dim()}-D but the server buffers are "
        f"{want}-D — start the server with KVSKILL_OP_PER_QHEAD="
        f"{1 if w.dim() == 4 else 0} (buffer shapes are fixed at build)")


def _stage_into_module(mod, w, b, g_logit, slots=None) -> None:

    w, b = _fit_w(mod, w, b)
    if slots is not None and slots[0].shape[1] != mod._kvs_sk.shape[1]:
        raise RuntimeError(
            f"op_patch: payload slot r={slots[0].shape[1]} != server buffer "
            f"r={mod._kvs_sk.shape[1]} — start the server with "
            f"KVSKILL_SLOT_R={slots[0].shape[1]} (buffer shapes are fixed at build)")
    mod._kvs_w.copy_(w.to(device=mod._kvs_w.device, dtype=mod._kvs_w.dtype))
    mod._kvs_b.copy_(b.to(device=mod._kvs_b.device, dtype=mod._kvs_b.dtype))
    mod._kvs_g.copy_(torch.sigmoid(g_logit.float()).to(
        device=mod._kvs_g.device, dtype=mod._kvs_g.dtype))
    if slots is None:

        mod._kvs_sv.zero_(); mod._kvs_g2.zero_(); mod._kvs_ltau.zero_()
        return
    sk, sv, g2_logit, ltau = slots
    mod._kvs_sk.copy_(sk.to(device=mod._kvs_sk.device, dtype=mod._kvs_sk.dtype))
    mod._kvs_sv.copy_(sv.to(device=mod._kvs_sv.device, dtype=mod._kvs_sv.dtype))
    mod._kvs_g2.copy_(torch.sigmoid(g2_logit.float()).to(
        device=mod._kvs_g2.device, dtype=mod._kvs_g2.dtype))
    mod._kvs_ltau.copy_(ltau.float().to(device=mod._kvs_ltau.device))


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
            if meta.get("op") != "1":

                for mod in _MODULES.values():
                    mod._kvs_w.zero_(); mod._kvs_b.zero_(); mod._kvs_g.zero_()
                    mod._kvs_sv.zero_(); mod._kvs_g2.zero_(); mod._kvs_ltau.zero_()
                _STAGED_PATH = path
                return 0
            slot_r = int(meta.get("op_slot_r", "0") or 0)
            for lid in json.loads(meta["op_layers"]):
                mod = _MODULES.get(int(lid))
                if mod is None:
                    continue
                slots = None
                if slot_r > 0:
                    slots = (f.get_tensor(f"op.{lid}.sk"),
                             f.get_tensor(f"op.{lid}.sv"),
                             f.get_tensor(f"op.{lid}.g2"),
                             f.get_tensor(f"op.{lid}.ltau"))
                _stage_into_module(mod, f.get_tensor(f"op.{lid}.w"),
                                   f.get_tensor(f"op.{lid}.b"),
                                   f.get_tensor(f"op.{lid}.g"), slots)
                n += 1
        _STAGED_PATH = path
        print(f"[op_patch] staged operator tensors into {n} layers from {path}",
              flush=True)
        return n


def invalidate() -> None:
    global _STAGED_PATH
    with _LOCK:
        _STAGED_PATH = None
    stage_payload()


def apply_patch() -> None:
    from vllm.model_executor.models import qwen3_next as _m

    if not getattr(_m.Qwen3NextAttention, "_kvskill_op_patched", False):
        _orig_init = _m.Qwen3NextAttention.__init__

        def _init(self, *args, **kwargs):
            _orig_init(self, *args, **kwargs)
            prefix = kwargs.get("prefix", "")
            if not prefix:
                for a in args:
                    if isinstance(a, str) and ".layers." in a:
                        prefix = a
                        break
            lid = _m.extract_layer_index(prefix) if prefix else -1
            self._kvskill_layer_idx = lid
            h_kv, d = self.num_kv_heads, self.head_dim

            per_qh = bool(int(os.environ.get("KVSKILL_OP_PER_QHEAD", "0") or 0))
            g_per = self.num_heads // h_kv
            w_shape = (h_kv, g_per, d, d) if per_qh else (h_kv, d, d)
            b_shape = (h_kv, g_per, d) if per_qh else (h_kv, d)

            self.register_buffer("_kvs_w", torch.zeros(*w_shape,
                                 dtype=torch.bfloat16), persistent=False)
            self.register_buffer("_kvs_b", torch.zeros(*b_shape,
                                 dtype=torch.bfloat16), persistent=False)
            self.register_buffer("_kvs_g", torch.zeros(self.num_heads,
                                 dtype=torch.float32), persistent=False)

            r_env = max(1, int(os.environ.get("KVSKILL_SLOT_R", "0") or 0))
            self.register_buffer("_kvs_sk", torch.zeros(h_kv, r_env, d,
                                 dtype=torch.bfloat16), persistent=False)
            self.register_buffer("_kvs_sv", torch.zeros(h_kv, r_env, d,
                                 dtype=torch.bfloat16), persistent=False)
            self.register_buffer("_kvs_g2", torch.zeros(self.num_heads,
                                 dtype=torch.float32), persistent=False)
            self.register_buffer("_kvs_ltau", torch.zeros((),
                                 dtype=torch.float32), persistent=False)
            if lid >= 0:
                with _LOCK:
                    _MODULES[lid] = self

        def _forward(self, positions, output, hidden_states):
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            attn_output = self.attn(q, k, v)


            if self.attn_output_gate:
                q_raw = qkv[..., : self.q_size * 2].view(
                    -1, self.num_heads, 2 * self.head_dim)[..., : self.head_dim]
            else:
                q_raw = qkv[..., : self.q_size].reshape(
                    -1, self.num_heads, self.head_dim)
            q_t = self.q_norm(q_raw)
            h_kv = self._kvs_w.shape[0]
            g_per = self.num_heads // h_kv
            qg = q_t.view(-1, h_kv, g_per, self.head_dim).to(self._kvs_w.dtype)
            if self._kvs_w.dim() == 4:
                u = torch.einsum("thgd,hgde->thge", qg, self._kvs_w) \
                    + self._kvs_b.view(1, h_kv, g_per, -1)
            else:
                u = torch.einsum("thgd,hde->thge", qg, self._kvs_w) \
                    + self._kvs_b.view(1, h_kv, 1, -1)
            u = u * self._kvs_g.view(1, h_kv, g_per, 1).to(u.dtype)


            logits2 = torch.einsum("thgd,hrd->thgr", qg, self._kvs_sk).float() \
                * (self.head_dim ** -0.5) / torch.exp(self._kvs_ltau)
            attn2 = torch.softmax(logits2, dim=-1).to(qg.dtype)
            u2 = torch.einsum("thgr,hrd->thgd", attn2, self._kvs_sv)
            u = u + u2 * self._kvs_g2.view(1, h_kv, g_per, 1).to(u.dtype)
            attn_output = attn_output + u.reshape(
                -1, self.num_heads * self.head_dim).to(attn_output.dtype)

            if gate is not None:
                attn_output = attn_output * torch.sigmoid(gate)
            output[:], _ = self.o_proj(attn_output)

        _m.Qwen3NextAttention.__init__ = _init
        _m.Qwen3NextAttention.forward = _forward
        _m.Qwen3NextAttention._kvskill_op_patched = True


    from vllm.v1.attention.backends import gdn_attn as _g

    if not getattr(_g.GDNAttentionMetadataBuilder, "_kvskill_op_patched", False):
        _orig_build = _g.GDNAttentionMetadataBuilder.build

        _hdr_cache: dict[str, bool] = {}

        def _is_op_payload(path: str) -> bool:
            if path not in _hdr_cache:
                try:
                    from safetensors import safe_open
                    with safe_open(path, framework="pt", device="cpu") as f:
                        _hdr_cache[path] = (f.metadata() or {}).get("op") == "1"
                except Exception:
                    _hdr_cache[path] = False
            return _hdr_cache[path]

        def _build(self, *args, **kwargs):
            md = _orig_build(self, *args, **kwargs)
            path = os.environ.get("KVSKILL_THETA_PATH", "")
            if not path or not _is_op_payload(path):


                return md
            phis = getattr(md, "prefill_has_initial_state", None)
            if phis is not None:

                md.prefill_has_initial_state = torch.ones_like(
                    phis, dtype=torch.bool)
            his = getattr(md, "has_initial_state", None)
            if his is not None:

                md.has_initial_state = torch.ones_like(his, dtype=torch.bool)
            return md

        _g.GDNAttentionMetadataBuilder.build = _build
        _g.GDNAttentionMetadataBuilder._kvskill_op_patched = True


apply_patch()
