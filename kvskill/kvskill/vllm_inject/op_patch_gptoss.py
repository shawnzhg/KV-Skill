
"""Associative-operator branch for vLLM's gpt-oss (OAIAttention) layers."""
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
        f"op_patch_gptoss: payload op_w is {w.dim()}-D but server buffers are "
        f"{want}-D — start the server with KVSKILL_OP_PER_QHEAD="
        f"{1 if w.dim() == 4 else 0} (buffer shapes are fixed at build)")


def _stage_into_module(mod, w, b, g_logit) -> None:
    w, b = _fit_w(mod, w, b)
    mod._kvs_w.copy_(w.to(device=mod._kvs_w.device, dtype=mod._kvs_w.dtype))
    mod._kvs_b.copy_(b.to(device=mod._kvs_b.device, dtype=mod._kvs_b.dtype))
    mod._kvs_g.copy_(torch.sigmoid(g_logit.float()).to(
        device=mod._kvs_g.device, dtype=mod._kvs_g.dtype))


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
                _STAGED_PATH = path
                return 0
            if int(meta.get("op_slot_r", "0") or 0) > 0:
                raise RuntimeError(
                    "op_patch_gptoss: operator v2 slot payloads are not "
                    "supported on the gpt-oss patch (llama3_1 backend is v1 "
                    "matrix-form only)")
            for lid in json.loads(meta["op_layers"]):
                mod = _MODULES.get(int(lid))
                if mod is None:
                    continue
                _stage_into_module(mod, f.get_tensor(f"op.{lid}.w"),
                                   f.get_tensor(f"op.{lid}.b"),
                                   f.get_tensor(f"op.{lid}.g"))
                n += 1
        _STAGED_PATH = path
        print(f"[op_patch_gptoss] staged operator tensors into {n} layers "
              f"from {path}", flush=True)
        return n


def invalidate() -> None:
    global _STAGED_PATH
    with _LOCK:
        _STAGED_PATH = None
    stage_payload()


def apply_patch() -> None:
    from vllm.model_executor.models import gpt_oss as _m

    if getattr(_m.OAIAttention, "_kvskill_op_patched", False):
        return
    _orig_init = _m.OAIAttention.__init__

    def _init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)

        h_kv = self.num_local_key_value_heads
        n_q = self.num_local_attention_heads
        d = self.head_dim

        per_qh = bool(int(os.environ.get("KVSKILL_OP_PER_QHEAD", "0") or 0))
        g_per = n_q // h_kv
        w_shape = (h_kv, g_per, d, d) if per_qh else (h_kv, d, d)
        b_shape = (h_kv, g_per, d) if per_qh else (h_kv, d)

        self.register_buffer("_kvs_w", torch.zeros(*w_shape,
                             dtype=torch.bfloat16), persistent=False)
        self.register_buffer("_kvs_b", torch.zeros(*b_shape,
                             dtype=torch.bfloat16), persistent=False)
        self.register_buffer("_kvs_g", torch.zeros(n_q,
                             dtype=torch.float32), persistent=False)
        self._kvskill_layer_idx = int(self.layer_idx)
        with _LOCK:
            _MODULES[int(self.layer_idx)] = self

    def _forward(self, hidden_states: torch.Tensor,
                 positions: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)


        h_kv = self._kvs_w.shape[0]
        g_per = self.num_local_attention_heads // h_kv
        qg = q.view(-1, h_kv, g_per, self.head_dim).to(self._kvs_w.dtype)
        if self._kvs_w.dim() == 4:
            u = torch.einsum("thgd,hgde->thge", qg, self._kvs_w) \
                + self._kvs_b.view(1, h_kv, g_per, -1)
        else:
            u = torch.einsum("thgd,hde->thge", qg, self._kvs_w) \
                + self._kvs_b.view(1, h_kv, 1, -1)
        u = u * self._kvs_g.view(1, h_kv, g_per, 1).to(u.dtype)
        u = u.reshape(-1, self.num_local_attention_heads * self.head_dim)

        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)

        attn_output = attn_output + u.to(attn_output.dtype)
        output, _ = self.o_proj(attn_output)
        return output

    _m.OAIAttention.__init__ = _init
    _m.OAIAttention.forward = _forward
    _m.OAIAttention._kvskill_op_patched = True


apply_patch()
