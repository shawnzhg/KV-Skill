"""Two HF `DynamicCache` variants for the hybrid Qwen3.5 model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache, LinearAttentionCacheLayerMixin


@dataclass
class HybridDims:
    layer_types: list[str]
    full_idx: list[int]
    linear_idx: list[int]
    n_kv: int
    n_q: int
    head_dim: int
    n_v_heads: int
    k_head_dim: int
    v_head_dim: int
    conv_dim: int
    conv_kernel: int

    @classmethod
    def from_config(cls, text_cfg) -> "HybridDims":
        lt = list(text_cfg.layer_types)
        conv_dim = (text_cfg.linear_key_head_dim * text_cfg.linear_num_key_heads * 2
                    + text_cfg.linear_value_head_dim * text_cfg.linear_num_value_heads)
        return cls(
            layer_types=lt,
            full_idx=[i for i, t in enumerate(lt) if t == "full_attention"],
            linear_idx=[i for i, t in enumerate(lt) if t == "linear_attention"],
            n_kv=text_cfg.num_key_value_heads,
            n_q=text_cfg.num_attention_heads,
            head_dim=text_cfg.head_dim,
            n_v_heads=text_cfg.linear_num_value_heads,
            k_head_dim=text_cfg.linear_key_head_dim,
            v_head_dim=text_cfg.linear_value_head_dim,
            conv_dim=conv_dim,
            conv_kernel=text_cfg.linear_conv_kernel_dim,
        )


class _LearnerS0Layer(LinearAttentionCacheLayerMixin):

    def __init__(self, s0_param: nn.Parameter, conv0: torch.Tensor, batch: int):
        super().__init__()
        self._s0 = s0_param
        self._conv0 = conv0
        self._batch = batch
        self.has_previous_state = True
        self.is_conv_states_initialized = True
        self.is_recurrent_states_initialized = True

    @property
    def recurrent_states(self):
        return self._s0.unsqueeze(0).expand(self._batch, *self._s0.shape)

    @recurrent_states.setter
    def recurrent_states(self, value):
        pass

    @property
    def conv_states(self):
        return self._conv0.unsqueeze(0).expand(self._batch, *self._conv0.shape)

    @conv_states.setter
    def conv_states(self, value):
        pass

    def lazy_initialization(self, *a, **k):
        return None

    def update_conv_state(self, conv_states, **k):
        return conv_states

    def update_recurrent_state(self, recurrent_states, **k):
        return recurrent_states


class _RolloutS0Layer(LinearAttentionCacheLayerMixin):

    def __init__(self, s0: torch.Tensor, conv0: torch.Tensor, batch: int):
        super().__init__()
        self._state = s0.detach().unsqueeze(0).expand(batch, *s0.shape).clone()
        self._conv = conv0.detach().unsqueeze(0).expand(batch, *conv0.shape).clone()
        self.has_previous_state = True
        self.is_conv_states_initialized = True
        self.is_recurrent_states_initialized = True

    @property
    def recurrent_states(self):
        return self._state

    @recurrent_states.setter
    def recurrent_states(self, value):
        pass

    @property
    def conv_states(self):
        return self._conv

    @conv_states.setter
    def conv_states(self, value):
        pass

    def lazy_initialization(self, *a, **k):
        return None

    def update_conv_state(self, conv_states, **k):
        self._conv = conv_states
        return conv_states

    def update_recurrent_state(self, recurrent_states, **k):
        self._state = recurrent_states
        return recurrent_states


def _seed_full_attn(cache: DynamicCache, dims: HybridDims,
                    k_list, v_list, batch: int, device, dtype):
    full_map = {idx: n for n, idx in enumerate(dims.full_idx)}
    for idx, n in full_map.items():
        layer = cache.layers[idx]
        k = k_list[n].unsqueeze(0).expand(batch, *k_list[n].shape)
        v = v_list[n].unsqueeze(0).expand(batch, *v_list[n].shape)
        layer.keys = k.to(device=device, dtype=dtype)
        layer.values = v.to(device=device, dtype=dtype)
        layer.dtype, layer.device = dtype, device
        layer.is_initialized = True


def build_learner_cache(text_cfg, dims: HybridDims, *, s0_params, conv0_bufs,
                        k_params, v_params, batch: int, device, compute_dtype):
    cache = DynamicCache(config=text_cfg)
    lin_map = {idx: n for n, idx in enumerate(dims.linear_idx)}
    for idx in range(len(cache.layers)):
        if idx in lin_map:
            n = lin_map[idx]
            cache.layers[idx] = _LearnerS0Layer(s0_params[n], conv0_bufs[n], batch)
    _seed_full_attn(cache, dims, k_params, v_params, batch, device, compute_dtype)
    return cache


@torch.no_grad()
def build_rollout_cache(text_cfg, dims: HybridDims, *, s0, conv0, keys, values,
                        batch: int, device, compute_dtype):
    cache = DynamicCache(config=text_cfg)
    lin_map = {idx: n for n, idx in enumerate(dims.linear_idx)}
    for idx in range(len(cache.layers)):
        if idx in lin_map:
            n = lin_map[idx]
            cache.layers[idx] = _RolloutS0Layer(
                s0[n].to(device=device, dtype=torch.float32),
                conv0[n].to(device=device, dtype=compute_dtype),
                batch,
            )
    kf = [k.to(device=device, dtype=compute_dtype).contiguous() for k in keys]
    vf = [v.to(device=device, dtype=compute_dtype).contiguous() for v in values]
    _seed_full_attn(cache, dims, kf, vf, batch, device, compute_dtype)
    return cache


def _merged_s0_layer(state: torch.Tensor, conv: torch.Tensor) -> _RolloutS0Layer:
    layer = _RolloutS0Layer.__new__(_RolloutS0Layer)
    LinearAttentionCacheLayerMixin.__init__(layer)
    layer._state = state
    layer._conv = conv
    layer.has_previous_state = True
    layer.is_conv_states_initialized = True
    layer.is_recurrent_states_initialized = True
    return layer


@torch.no_grad()
def merge_rollout_caches(text_cfg, dims: HybridDims, caches: list[DynamicCache],
                         *, device, compute_dtype):
    assert caches, "need at least one row cache"
    B = len(caches)
    lin_set = set(dims.linear_idx)
    merged = DynamicCache(config=text_cfg)

    f0 = dims.full_idx[0]
    row_len = [c.layers[f0].keys.shape[2] for c in caches]
    lmax = max(row_len)

    for idx in range(len(merged.layers)):
        if idx in lin_set:
            state = torch.cat([c.layers[idx]._state for c in caches], dim=0)
            conv = torch.cat([c.layers[idx]._conv for c in caches], dim=0)
            merged.layers[idx] = _merged_s0_layer(state.contiguous(), conv.contiguous())
        else:
            ks, vs = [], []
            for c in caches:
                k, v = c.layers[idx].keys, c.layers[idx].values
                pad = lmax - k.shape[2]
                if pad:
                    zk = k.new_zeros(k.shape[0], k.shape[1], pad, k.shape[3])
                    k = torch.cat([zk, k], dim=2)
                    v = torch.cat([zk, v], dim=2)
                ks.append(k)
                vs.append(v)
            layer = merged.layers[idx]
            layer.keys = torch.cat(ks, dim=0).contiguous()
            layer.values = torch.cat(vs, dim=0).contiguous()
            layer.dtype, layer.device = compute_dtype, device
            layer.is_initialized = True

    attn_mask = torch.zeros(B, lmax, dtype=torch.long, device=device)
    for i, n in enumerate(row_len):
        attn_mask[i, lmax - n:] = 1
    next_pos = torch.tensor(row_len, dtype=torch.long, device=device)
    return merged, attn_mask, next_pos
