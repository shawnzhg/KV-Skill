
"""SkillConnector: out-of-tree vLLM v1 KV connector that injects a trained."""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.logger import init_logger


from kvskill.vllm_inject import op_patch as _op_patch


if os.environ.get("KVSKILL_GPTOSS_PATCH"):
    from kvskill.vllm_inject import op_patch_gptoss as _op_patch_gptoss
else:
    _op_patch_gptoss = None


if os.environ.get("KVSKILL_GLM_PATCH"):
    from kvskill.vllm_inject import op_patch_glm as _op_patch_glm
else:
    _op_patch_glm = None


if os.environ.get("KVSKILL_GDN_PATCH"):
    from kvskill.vllm_inject import op_patch_gdn as _op_patch_gdn
else:
    _op_patch_gdn = None

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

THETA_PATH_ENV = "KVSKILL_THETA_PATH"
PAYLOAD_FORMAT = "kvskill-vllm-theta-v1"

_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


class ThetaPayload:

    def __init__(self, path: str):
        from safetensors import safe_open

        self.path = path
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        if meta.get("format") != PAYLOAD_FORMAT:
            raise ValueError(
                f"SkillConnector: {path} has format={meta.get('format')!r}, "
                f"expected {PAYLOAD_FORMAT!r}. Re-run kvskill.vllm_inject.export_theta."
            )
        self.meta = meta
        self.p = int(meta["p"])
        self.placeholder_token_id = int(meta["placeholder_token_id"])
        self.n_kv_heads = int(meta["n_kv_heads"])
        self.head_dim = int(meta["head_dim"])
        self.full_attn_layers: list[int] = json.loads(meta["full_attn_layers"])
        self.linear_layers: list[int] = json.loads(meta["linear_layers"])
        self._tensors: dict[str, torch.Tensor] | None = None
        self._tensors_lock = threading.Lock()

    def tensors(self) -> dict[str, torch.Tensor]:
        if self._tensors is None:
            with self._tensors_lock:
                if self._tensors is None:
                    from safetensors.torch import load_file

                    self._tensors = load_file(self.path, device="cpu")
        return self._tensors


class _ThetaStore:

    def __init__(self):
        self._lock = threading.Lock()
        self._payload: ThetaPayload | None = None
        self._version = 0

    def configure_default(self, path: str | None):
        with self._lock:
            if self._payload is None:
                if not path:
                    raise ValueError(
                        "SkillConnector: no θ payload configured. Set the "
                        f"{THETA_PATH_ENV} env var (before engine start) or "
                        'kv_connector_extra_config={"theta_path": ...}.'
                    )
                self._payload = ThetaPayload(path)
                self._version += 1
                logger.info(
                    "SkillConnector: loaded θ payload %s (p=%d, placeholder=%d, v%d)",
                    path, self._payload.p, self._payload.placeholder_token_id,
                    self._version,
                )

    def reload(self, path: str):
        with self._lock:
            self._payload = ThetaPayload(path)
            self._version += 1
            logger.info(
                "SkillConnector: hot-reloaded θ payload %s (p=%d, v%d)",
                path, self._payload.p, self._version,
            )

    def get(self) -> tuple[ThetaPayload, int]:
        with self._lock:
            assert self._payload is not None, "θ payload not configured"
            return self._payload, self._version


_STORE = _ThetaStore()


def reload_theta(path: str) -> int:
    import os as _os

    _STORE.reload(path)
    _os.environ[THETA_PATH_ENV] = str(path)
    try:
        from kvskill.vllm_inject import op_patch
        op_patch.invalidate()
    except ImportError:
        pass

    import sys as _sys
    _gpt = _sys.modules.get("kvskill.vllm_inject.op_patch_gptoss")
    if _gpt is not None:
        _gpt.invalidate()
    _glm = _sys.modules.get("kvskill.vllm_inject.op_patch_glm")
    if _glm is not None:
        _glm.invalidate()
    _gdn = _sys.modules.get("kvskill.vllm_inject.op_patch_gdn")
    if _gdn is not None:
        _gdn.invalidate()
    return _STORE.get()[1]


def reload_theta_rpc(worker, path: str) -> int:
    return reload_theta(path)


@dataclass
class SkillConnectorMetadata(KVConnectorMetadata):


    reqs_to_inject: dict[str, tuple[tuple[list[int], ...], int, int]] = field(
        default_factory=dict
    )


class SkillConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)


        theta_path = self._kv_transfer_config.get_from_extra_config(
            "theta_path", None
        ) or os.environ.get(THETA_PATH_ENV)
        _STORE.configure_default(theta_path)


        if vllm_config.cache_config.enable_prefix_caching:


            payload, _ = _STORE.get()
            if payload.p > 0:
                raise ValueError(
                    "SkillConnector requires enable_prefix_caching=False for "
                    "p>0 payloads: placeholder prefixes must not be hash-shared "
                    "and local cache hits would overlap the externally-claimed "
                    "p tokens."
                )
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "SkillConnector does not support speculative decoding (GDN conv "
                "state gains num_spec extra columns and spec state indices are "
                "not filled by this connector). Disable spec decode for rollout."
            )
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise NotImplementedError(
                "SkillConnector: θ tensors are unsharded; tensor_parallel_size "
                "must be 1 (got "
                f"{vllm_config.parallel_config.tensor_parallel_size})."
            )
        mamba_mode = getattr(vllm_config.cache_config, "mamba_cache_mode", "none")
        if mamba_mode != "none":
            payload0, _ = _STORE.get()
            if not (payload0.p == 0 and mamba_mode == "align"):
                raise ValueError(
                    f"SkillConnector assumes mamba_cache_mode='none' (state slot "
                    f"= block_table[:, 0]); got {mamba_mode!r}. Exception: p=0 "
                    f"operator payloads support 'align' (prefix caching) via the "
                    f"scheduler-computed first-chunk gather slot."
                )

        self._scheduler: _SkillScheduler | None = None
        self._worker: _SkillWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self._scheduler = _SkillScheduler(vllm_config, kv_cache_config)
        elif role == KVConnectorRole.WORKER:
            self._worker = _SkillWorker(vllm_config, kv_cache_config)


    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self._worker is not None
        self._worker.register_kv_caches(kv_caches)

    def register_cross_layers_kv_cache(self, kv_cache, attn_backend):

        raise NotImplementedError(
            "SkillConnector: cross-layer (uniform) KV cache registration is not "
            "supported; expected per-layer register_kv_caches."
        )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        assert self._worker is not None
        meta = self._get_connector_metadata()
        assert isinstance(meta, SkillConnectorMetadata), type(meta)
        self._worker.inject(meta)

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        pass

    def wait_for_save(self):
        pass


    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self._scheduler is not None
        return self._scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self._scheduler is not None
        self._scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        assert self._scheduler is not None
        return self._scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:

        return False, None

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:

        return False, None


class _SkillScheduler:
    def __init__(self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self._mamba_bs: int | None = None


        self._pending: dict[str, tuple[tuple[list[int], ...], int]] = {}
        self._warned_short_prompt = False

    def _mamba_block_size(self) -> int:
        if self._mamba_bs is None:
            from vllm.v1.kv_cache_interface import MambaSpec
            bs = 0
            for g in self.kv_cache_config.kv_cache_groups:
                if isinstance(g.kv_cache_spec, MambaSpec):
                    bs = int(g.kv_cache_spec.block_size)
                    break
            self._mamba_bs = bs
        return self._mamba_bs


    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        payload, _ = _STORE.get()
        p = payload.p
        if p == 0:


            return 0, False
        pid = payload.placeholder_token_id
        toks = request.prompt_token_ids
        if toks is None or len(toks) < p:
            return 0, False
        if any(t != pid for t in toks[:p]):
            return 0, False
        if len(toks) == p:


            if not self._warned_short_prompt:
                logger.error(
                    "SkillConnector: request %s is ONLY placeholders (len==p==%d); "
                    "appending no real prompt is unsupported — not injecting.",
                    request.request_id, p,
                )
                self._warned_short_prompt = True
            return 0, False
        if num_computed_tokens >= p:
            return 0, False
        return p - num_computed_tokens, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        if num_external_tokens == 0:
            return


        block_ids = blocks.get_block_ids()
        assert len(block_ids) == len(self.kv_cache_config.kv_cache_groups), (
            f"group count mismatch: blocks={len(block_ids)} "
            f"config={len(self.kv_cache_config.kv_cache_groups)}"
        )
        self._pending[request.request_id] = (block_ids, num_external_tokens, 0)

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> SkillConnectorMetadata:
        payload, _ = _STORE.get()
        if payload.p == 0:


            mamba_bs = self._mamba_block_size()
            sched_tokens = scheduler_output.num_scheduled_tokens
            reqs = {}
            for r in scheduler_output.scheduled_new_reqs:
                if int(getattr(r, "num_computed_tokens", 0)) != 0:
                    continue
                n_first = int(sched_tokens.get(r.req_id, 1))
                pos = max(0, (n_first - 1) // mamba_bs) if mamba_bs else 0
                reqs[r.req_id] = (tuple(r.block_ids), 0, pos)
            return SkillConnectorMetadata(reqs_to_inject=reqs)
        meta = SkillConnectorMetadata(reqs_to_inject=self._pending.copy())
        self._pending.clear()
        return meta


@dataclass
class _AttnLayerInfo:
    layer_idx: int
    group_id: int
    mgr_block_size: int
    kernel_block_size: int
    layout: str


@dataclass
class _GdnLayerInfo:
    layer_idx: int
    group_id: int


class _SkillWorker:
    def __init__(self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config

        self.layer_to_group: dict[str, int] = {
            ln: gid
            for gid, g in enumerate(kv_cache_config.kv_cache_groups)
            for ln in g.layer_names
        }
        self.kv_caches: dict[str, Any] | None = None
        self.attn_layers: dict[str, _AttnLayerInfo] = {}
        self.gdn_layers: dict[str, _GdnLayerInfo] = {}

        self._dev_version: int | None = None
        self._dev_full: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._dev_linear: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._dev_p: int = 0


    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

        payload, _ = _STORE.get()
        self.kv_caches = kv_caches

        for layer_name, cache in kv_caches.items():
            m = _LAYER_IDX_RE.search(layer_name)
            if m is None:
                raise ValueError(
                    f"SkillConnector: cannot parse model layer index from KV "
                    f"cache layer name {layer_name!r} (expected '.layers.<i>.')."
                )
            layer_idx = int(m.group(1))
            gid = self.layer_to_group.get(layer_name)
            if gid is None:
                raise ValueError(
                    f"SkillConnector: layer {layer_name!r} not found in any "
                    f"kv_cache_group ({[g.layer_names for g in self.kv_cache_config.kv_cache_groups]})."
                )
            spec = self.kv_cache_config.kv_cache_groups[gid].kv_cache_spec

            if isinstance(spec, MambaSpec):


                if not (isinstance(cache, (list, tuple)) and len(cache) == 2):
                    raise ValueError(
                        f"SkillConnector: GDN layer {layer_name!r} KV cache is "
                        f"{type(cache).__name__} (len="
                        f"{len(cache) if isinstance(cache, (list, tuple)) else 'n/a'}), "
                        f"expected [conv_state, ssm_state]."
                    )
                if layer_idx not in payload.linear_layers:
                    raise ValueError(
                        f"SkillConnector: GDN layer index {layer_idx} "
                        f"({layer_name!r}) missing from payload linear_layers "
                        f"{payload.linear_layers}."
                    )
                if payload.p == 0:


                    cache[0].zero_()
                    cache[1].zero_()
                self.gdn_layers[layer_name] = _GdnLayerInfo(layer_idx, gid)
            elif isinstance(spec, AttentionSpec):
                if payload.p == 0:
                    continue
                if not isinstance(cache, torch.Tensor):
                    raise ValueError(
                        f"SkillConnector: attention layer {layer_name!r} KV cache "
                        f"is {type(cache).__name__}, expected a torch.Tensor."
                    )
                if layer_idx not in payload.full_attn_layers:
                    raise ValueError(
                        f"SkillConnector: full-attn layer index {layer_idx} "
                        f"({layer_name!r}) missing from payload full_attn_layers "
                        f"{payload.full_attn_layers}."
                    )
                layout, kbs = self._parse_attn_layout(
                    tuple(cache.shape), payload.n_kv_heads, payload.head_dim,
                    layer_name,
                )
                mgr_bs = spec.block_size
                if mgr_bs % kbs != 0:
                    raise ValueError(
                        f"SkillConnector: layer {layer_name!r}: manager block "
                        f"size {mgr_bs} not divisible by kernel block size {kbs} "
                        f"(tensor shape {tuple(cache.shape)})."
                    )
                self.attn_layers[layer_name] = _AttnLayerInfo(
                    layer_idx, gid, mgr_bs, kbs, layout
                )
            else:
                logger.warning(
                    "SkillConnector: layer %s has unhandled spec %s; skipping.",
                    layer_name, type(spec).__name__,
                )

        got_full = sorted(i.layer_idx for i in self.attn_layers.values())
        got_lin = sorted(i.layer_idx for i in self.gdn_layers.values())
        want_full = sorted(payload.full_attn_layers) if payload.p > 0 else []
        if got_full != want_full or got_lin != sorted(
            payload.linear_layers
        ):
            raise ValueError(
                f"SkillConnector: layer coverage mismatch.\n"
                f"  registered full-attn layers: {got_full}\n"
                f"  payload full_attn_layers:    {sorted(payload.full_attn_layers)}\n"
                f"  registered GDN layers:       {got_lin}\n"
                f"  payload linear_layers:       {sorted(payload.linear_layers)}"
            )


        _op_patch.stage_payload(payload.path)
        if _op_patch_gptoss is not None:
            _op_patch_gptoss.stage_payload(payload.path)
        if _op_patch_glm is not None:
            _op_patch_glm.stage_payload(payload.path)
        if _op_patch_gdn is not None:
            _op_patch_gdn.stage_payload(payload.path)
        logger.info(
            "SkillConnector: registered %d full-attn + %d GDN layers "
            "(attn layouts: %s)",
            len(self.attn_layers), len(self.gdn_layers),
            {n: i.layout for n, i in list(self.attn_layers.items())[:1]},
        )

    @staticmethod
    def _parse_attn_layout(
        shape: tuple[int, ...], n_kv: int, head_dim: int, layer_name: str
    ) -> tuple[str, int]:
        if len(shape) != 5:
            raise ValueError(
                f"SkillConnector: layer {layer_name!r}: unsupported paged-KV "
                f"tensor rank {len(shape)} (shape {shape}); expected 5D "
                f"(num_blocks, 2, block_size, {n_kv}, {head_dim})-like."
            )
        nb, d1, d2, d3, d4 = shape
        if d1 == 2 and d3 == n_kv and d4 == head_dim and d2 != n_kv:
            return "NHD", d2
        if d1 == 2 and d2 == n_kv and d4 == head_dim and d3 != n_kv:
            return "HND", d3
        if nb == 2 and d3 == n_kv and d4 == head_dim:
            return "KV_FIRST", d2
        raise ValueError(
            f"SkillConnector: layer {layer_name!r}: cannot identify paged-KV "
            f"layout from shape {shape} with n_kv_heads={n_kv}, "
            f"head_dim={head_dim}. If the block size equals n_kv_heads this is "
            f"ambiguous — extend _parse_attn_layout with the backend's "
            f"get_kv_cache_shape."
        )


    def _ensure_device_theta(self, device: torch.device):
        payload, version = _STORE.get()
        if self._dev_version == version:
            return payload
        tensors = payload.tensors()
        full: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in (payload.full_attn_layers if payload.p > 0 else []):
            k = tensors[f"full.{li}.k"]
            v = tensors[f"full.{li}.v"]
            exp = (payload.n_kv_heads, payload.p, payload.head_dim)
            if tuple(k.shape) != exp or tuple(v.shape) != exp:
                raise ValueError(
                    f"SkillConnector: payload full.{li}.k/v shape "
                    f"{tuple(k.shape)}/{tuple(v.shape)} != expected {exp}"
                )

            full[li] = (
                k.permute(1, 0, 2).contiguous().to(device, non_blocking=True),
                v.permute(1, 0, 2).contiguous().to(device, non_blocking=True),
            )
        linear: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in payload.linear_layers:
            conv = tensors[f"linear.{li}.conv"]
            ssm = tensors[f"linear.{li}.ssm"]
            linear[li] = (
                conv.to(device, non_blocking=True),
                ssm.to(device, non_blocking=True),
            )
        self._dev_full, self._dev_linear = full, linear
        self._dev_p = payload.p
        self._dev_version = version
        logger.info(
            "SkillConnector: staged θ v%d on %s (p=%d, %d attn + %d GDN layers)",
            version, device, payload.p, len(full), len(linear),
        )

        print(f"[SkillConnector] staged θ v{version} on {device} (p={payload.p}, "
              f"{len(full)} attn + {len(linear)} GDN layers)", flush=True)
        return payload


    def inject(self, meta: SkillConnectorMetadata):
        if not meta.reqs_to_inject:
            return
        if not self.attn_layers and not self.gdn_layers:


            return
        assert self.kv_caches is not None, "register_kv_caches not called"


        if self.attn_layers:
            device = self.kv_caches[next(iter(self.attn_layers))].device
        else:
            device = self.kv_caches[next(iter(self.gdn_layers))][0].device
        self._ensure_device_theta(device)
        p = self._dev_p

        for req_id, (block_ids_per_group, num_tokens, gdn_pos) in meta.reqs_to_inject.items():
            if num_tokens != p:
                raise RuntimeError(
                    f"SkillConnector: request {req_id} claims {num_tokens} "
                    f"external tokens but staged θ has p={p}. A reload_theta "
                    f"with a different p raced an in-flight request — reload θ "
                    f"only between rollout batches."
                )
            for layer_name, info in self.attn_layers.items():
                self._write_attn_prefix(
                    self.kv_caches[layer_name], info,
                    block_ids_per_group[info.group_id], req_id, layer_name,
                )
            for layer_name, info in self.gdn_layers.items():
                gdn_blocks = block_ids_per_group[info.group_id]
                if len(gdn_blocks) < 1:
                    raise RuntimeError(
                        f"SkillConnector: request {req_id}: no block allocated "
                        f"in GDN group {info.group_id} (layer {layer_name!r})."
                    )


                if gdn_pos >= len(gdn_blocks):
                    raise RuntimeError(
                        f"SkillConnector: request {req_id}: gdn slot pos "
                        f"{gdn_pos} >= allocated GDN blocks {len(gdn_blocks)}"
                    )
                self._write_gdn_state(
                    self.kv_caches[layer_name], info, gdn_blocks[gdn_pos],
                    req_id, layer_name,
                )
            logger.debug(
                "SkillConnector: injected θ (p=%d) into request %s", p, req_id
            )

    def _write_attn_prefix(
        self,
        kv_cache: torch.Tensor,
        info: _AttnLayerInfo,
        mgr_block_ids: list[int],
        req_id: str,
        layer_name: str,
    ):
        p = self._dev_p
        k_dev, v_dev = self._dev_full[info.layer_idx]
        mgr_bs, kbs = info.mgr_block_size, info.kernel_block_size
        r = mgr_bs // kbs
        n_mgr = _cdiv(p, mgr_bs)
        if len(mgr_block_ids) < n_mgr:
            raise RuntimeError(
                f"SkillConnector: request {req_id} layer {layer_name!r}: got "
                f"{len(mgr_block_ids)} manager blocks, need {n_mgr} to hold "
                f"p={p} tokens at block_size={mgr_bs}."
            )
        dev = kv_cache.device
        t = torch.arange(p, device=dev)
        mgr_ids = torch.tensor(mgr_block_ids[:n_mgr], dtype=torch.long, device=dev)
        off = t % mgr_bs


        kb = mgr_ids[t // mgr_bs] * r + off // kbs
        slot = off % kbs

        dt = kv_cache.dtype
        if dt not in (torch.bfloat16, torch.float16, torch.float32):
            raise RuntimeError(
                f"SkillConnector: layer {layer_name!r} cache dtype {dt} is "
                f"quantized/unsupported; run rollout with kv_cache_dtype auto "
                f"(bf16)."
            )
        k_src, v_src = k_dev.to(dt), v_dev.to(dt)

        nb_axis = kv_cache.shape[1] if info.layout == "KV_FIRST" else kv_cache.shape[0]
        if int(kb.max()) >= nb_axis:
            raise RuntimeError(
                f"SkillConnector: layer {layer_name!r}: kernel block id "
                f"{int(kb.max())} out of range (num kernel blocks {nb_axis}, "
                f"shape {tuple(kv_cache.shape)}); manager/kernel block-size "
                f"mapping is wrong (mgr_bs={mgr_bs}, kbs={kbs})."
            )
        if info.layout == "NHD":
            kv_cache[kb, 0, slot] = k_src
            kv_cache[kb, 1, slot] = v_src
        elif info.layout == "HND":

            kv_cache[kb, 0, :, slot] = k_src
            kv_cache[kb, 1, :, slot] = v_src
        else:
            kv_cache[0][kb, slot] = k_src
            kv_cache[1][kb, slot] = v_src

    def _write_gdn_state(
        self,
        state_tensors: Any,
        info: _GdnLayerInfo,
        slot: int,
        req_id: str,
        layer_name: str,
    ):
        conv_dev, ssm_dev = self._dev_linear[info.layer_idx]
        conv_dim, n_ctx = conv_dev.shape
        ssm_shape = tuple(ssm_dev.shape)

        conv_cache = ssm_cache = None
        for t in state_tensors:
            per_slot = tuple(t.shape[1:])
            if per_slot == ssm_shape:
                ssm_cache = t
            elif per_slot in ((conv_dim, n_ctx), (n_ctx, conv_dim)):
                conv_cache = t
        if conv_cache is None or ssm_cache is None:
            raise RuntimeError(
                f"SkillConnector: GDN layer {layer_name!r} (request {req_id}): "
                f"cannot match state buffers. Runtime per-slot shapes: "
                f"{[tuple(t.shape[1:]) for t in state_tensors]} "
                f"(dtypes {[t.dtype for t in state_tensors]}); payload expects "
                f"conv (dim,state_len)=({conv_dim},{n_ctx}) (or transposed, "
                f"mamba_utils.py:20-48) and ssm {ssm_shape}. A state_len != "
                f"conv_kernel-1 means spec decode is on (mamba_utils.py:226) — "
                f"disable it; other mismatches: dump these shapes and fix "
                f"export_theta."
            )
        if slot >= conv_cache.shape[0] or slot >= ssm_cache.shape[0]:
            raise RuntimeError(
                f"SkillConnector: GDN layer {layer_name!r}: state slot {slot} "
                f"out of range (conv {conv_cache.shape[0]}, ssm "
                f"{ssm_cache.shape[0]} slots)."
            )


        if tuple(conv_cache.shape[1:]) == (conv_dim, n_ctx):
            conv_cache[slot] = conv_dev.to(conv_cache.dtype)
        else:
            conv_cache[slot] = conv_dev.t().contiguous().to(conv_cache.dtype)

        ssm_cache[slot] = ssm_dev.to(ssm_cache.dtype)
        import os as _os
        if _os.environ.get("KVSKILL_OP_DEBUG") and info.layer_idx == 0:
            print(f"[SkillConnector/gdn] req={req_id} layer0 slot={slot} "
                  f"ssm|w|={float(ssm_cache[slot].float().norm()):.3f} "
                  f"conv|w|={float(conv_cache[slot].float().norm()):.3f}",
                  flush=True)
