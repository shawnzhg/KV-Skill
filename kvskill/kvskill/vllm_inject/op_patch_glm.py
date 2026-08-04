
"""Associative-operator branch for vLLM's GLM-4.7-Flash (MLA) layers."""
from __future__ import annotations

import json
import os
import re
import threading

import torch

_LOCK = threading.Lock()
_MODULES: dict[int, object] = {}
_STAGED_PATH: str | None = None

_LAYER_RE = re.compile(r"\.layers\.(\d+)")


def _fit_w(w, b):
    if w.dim() == 3:
        return w, b
    if w.dim() == 4 and w.shape[1] == 1:
        return w[:, 0].contiguous(), b[:, 0].contiguous()
    raise RuntimeError(
        f"op_patch_glm: per-query-head payload with G={w.shape[1]} > 1 is not "
        f"supported on the MLA patch (num_heads == num_kv_heads is assumed)")


def _stage_into_module(mod, w, b, g_logit) -> None:
    w, b = _fit_w(w, b)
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
                    "op_patch_glm: operator v2 slot payloads are not supported "
                    "on the GLM patch (glm47flash backend is v1 matrix-form only)")
            for lid in json.loads(meta["op_layers"]):
                mod = _MODULES.get(int(lid))
                if mod is None:
                    continue
                _stage_into_module(mod, f.get_tensor(f"op.{lid}.w"),
                                   f.get_tensor(f"op.{lid}.b"),
                                   f.get_tensor(f"op.{lid}.g"))
                n += 1
        _STAGED_PATH = path
        print(f"[op_patch_glm] staged operator tensors into {n} layers "
              f"from {path}", flush=True)
        return n


def invalidate() -> None:
    global _STAGED_PATH
    with _LOCK:
        _STAGED_PATH = None
    stage_payload()


def apply_patch() -> None:
    from vllm.model_executor.layers import mla as _mla

    cls = _mla.MultiHeadLatentAttentionWrapper
    if getattr(cls, "_kvskill_op_patched", False):
        return
    _orig_init = cls.__init__

    def _init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)

        m = _LAYER_RE.search(getattr(self, "prefix", "") or "")
        lid = int(m.group(1)) if m else -1
        self._kvskill_layer_idx = lid
        h = self.num_heads
        d_q, d_v = self.qk_head_dim, self.v_head_dim

        self.register_buffer("_kvs_w", torch.zeros(h, d_q, d_v,
                             dtype=torch.bfloat16), persistent=False)
        self.register_buffer("_kvs_b", torch.zeros(h, d_v,
                             dtype=torch.bfloat16), persistent=False)
        self.register_buffer("_kvs_g", torch.zeros(h,
                             dtype=torch.float32), persistent=False)
        if lid >= 0:
            with _LOCK:
                _MODULES[lid] = self

    def _forward(self, positions, hidden_states, llama_4_scaling=None):


        q_c = None
        kv_lora = None

        if self.q_lora_rank is not None:
            assert self.fused_qkv_a_proj is not None
            assert self.q_a_layernorm is not None
            assert self.q_b_proj is not None
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c, kv_lora = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            q_c = self.q_a_layernorm(q_c)
            q = self.q_b_proj(q_c)[0]
        else:
            assert self.kv_a_proj_with_mqa is not None
            assert self.q_proj is not None
            kv_lora = self.kv_a_proj_with_mqa(hidden_states)[0]
            q = self.q_proj(hidden_states)[0]

        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c_normed = self.kv_a_layernorm(kv_c)

        q = q.view(-1, self.num_heads, self.qk_head_dim)


        qt = q.to(self._kvs_w.dtype)
        u = torch.einsum("thd,hde->the", qt, self._kvs_w) \
            + self._kvs_b.view(1, self.num_heads, -1)
        u = u * self._kvs_g.view(1, self.num_heads, 1).to(u.dtype)
        u = u.reshape(-1, self.num_heads * self.v_head_dim)

        k_pe = k_pe.unsqueeze(1)

        if self.rotary_emb is not None:
            q[..., self.qk_nope_head_dim:], k_pe = self.rotary_emb(
                positions, q[..., self.qk_nope_head_dim:], k_pe
            )

        if self.indexer and self.is_sparse and not self.skip_topk:
            self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)

        if llama_4_scaling is not None:
            q *= llama_4_scaling

        attn_out = self.mla_attn(
            q,
            kv_c_normed,
            k_pe,
            output_shape=(hidden_states.shape[0], self.num_heads * self.v_head_dim),
        )


        attn_out = attn_out + u.to(attn_out.dtype)

        return self.o_proj(attn_out)[0]

    cls.__init__ = _init
    cls.forward = _forward
    cls._kvskill_op_patched = True


apply_patch()
