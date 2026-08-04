
"""KV-Skill residual-stream branch for vLLM: a class patch installed into."""
from __future__ import annotations

import json
import os
import threading

import torch

_LOCK = threading.Lock()
_LAYERS: dict[int, torch.nn.Module] = {}
_DEPTHS: list[int] = []
_STAGED_PATH: str | None = None
_VERSION = 0

_BUFS = ("_cn_a", "_cn_b", "_cn_k", "_cn_v", "_cn_w", "_cn_bl")

_GAMMA = "_cn_gamma"


def _branch(mod, h):
    x = h.float()
    rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    q = torch.nn.functional.normalize(rms @ mod._cn_a.T, dim=-1)
    a = q @ mod._cn_k
    rv = a @ mod._cn_v.T
    g = torch.sigmoid(rms @ mod._cn_w + mod._cn_bl)
    return (mod._cn_gamma * (g.unsqueeze(-1) * (rv @ mod._cn_b.T))).to(h.dtype)


def _patch_layer_class(cls) -> None:
    if getattr(cls, "_kvskill_cn_patched", False):
        return
    orig = cls.forward

    def forward(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        if isinstance(out, tuple):
            h, res = out[0], out[1]
            if res is None:
                return (h + _branch(self, h),) + tuple(out[1:])

            return (h + _branch(self, h + res),) + tuple(out[1:])
        return out + _branch(self, out)

    cls.forward = forward
    cls._kvskill_cn_patched = True


def _register(model, d_s: int, d_m: int, r: int, n_layers: int, dtype) -> int:
    from kvskill.dims import _find_layer_stack

    stack = _find_layer_stack(model, n_layers)
    classes = set()

    for i, layer in enumerate(stack.layers):
        dev = next(layer.parameters()).device
        layer.register_buffer("_cn_a", torch.zeros(d_s, d_m, dtype=torch.float32,
                                                   device=dev), persistent=False)
        layer.register_buffer("_cn_b", torch.zeros(d_m, d_s, dtype=torch.float32,
                                                   device=dev), persistent=False)
        layer.register_buffer("_cn_k", torch.zeros(d_s, r, dtype=torch.float32,
                                                   device=dev), persistent=False)
        layer.register_buffer("_cn_v", torch.zeros(d_s, r, dtype=torch.float32,
                                                   device=dev), persistent=False)
        layer.register_buffer("_cn_w", torch.zeros(d_m, dtype=torch.float32,
                                                   device=dev), persistent=False)
        layer.register_buffer("_cn_bl", torch.zeros((), dtype=torch.float32,
                                                    device=dev), persistent=False)
        layer.register_buffer(_GAMMA, torch.ones((), dtype=torch.float32,
                                                 device=dev), persistent=False)
        classes.add(type(layer))
        with _LOCK:
            _LAYERS[i] = layer
    for cls in classes:
        _patch_layer_class(cls)
    print(f"[cn_vllm] armed {len(_LAYERS)} layers ({[c.__name__ for c in classes]}), "
          f"d_s={d_s} d_m={d_m} r={r}", flush=True)
    return len(_LAYERS)


def stage_payload(path: str | None = None, *, force: bool = False) -> int:
    global _STAGED_PATH, _VERSION
    path = path or os.environ.get("KVSKILL_CN_PATH", "")
    with _LOCK:
        if not path or not _LAYERS:
            return 0
        if _STAGED_PATH == path and not force:
            return _VERSION
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            assert meta.get("cn") == "1", f"{path}: not a KV-Skill payload"
            depths = json.loads(meta["cn_depths"])
            keys = f.keys()
            t = {k: f.get_tensor(k).float() for k in
                 ("cn_a", "cn_b", "cn_k", "cn_v", "cn_w", "cn_bl")}
            gl = f.get_tensor("cn_gl").float() if "cn_gl" in keys else None
        khat = torch.nn.functional.normalize(t["cn_k"], dim=0)
        per_depth = t["cn_a"].dim() == 3
        v_per_depth = t["cn_v"].dim() == 3
        for layer in _LAYERS.values():
            for b in _BUFS:
                getattr(layer, b).zero_()
            getattr(layer, _GAMMA).fill_(1.0)
        for li, idx in enumerate(depths):
            m = _LAYERS[int(idx)]
            m._cn_a.copy_((t["cn_a"][li] if per_depth else t["cn_a"]).to(m._cn_a.device))
            m._cn_b.copy_((t["cn_b"][li] if per_depth else t["cn_b"]).to(m._cn_b.device))
            m._cn_k.copy_(khat.to(m._cn_k.device))
            m._cn_v.copy_((t["cn_v"][li] if v_per_depth else t["cn_v"]).to(m._cn_v.device))
            m._cn_w.copy_(t["cn_w"].to(m._cn_w.device))
            m._cn_bl.copy_(t["cn_bl"][li].to(m._cn_bl.device))
            if gl is not None:
                getattr(m, _GAMMA).copy_(gl[li].exp().to(m._cn_bl.device))
        _STAGED_PATH = path
        _VERSION += 1
        print(f"[cn_vllm] staged KV-Skill θ into depths {depths} "
              f"(‖V‖={float(t['cn_v'].norm()):.4f}, v_per_depth={int(v_per_depth)}, "
              f"gamma={'1.0' if gl is None else [round(float(x.exp()), 4) for x in gl]}, "
              f"version {_VERSION})", flush=True)
        return _VERSION


def apply_patch() -> None:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_kvskill_cn_patched", False):
        return
    orig = GPUModelRunner.load_model

    def load_model(self, *a, **kw):
        out = orig(self, *a, **kw)
        spec = os.environ.get("KVSKILL_CN_SHAPE", "")
        if spec:
            d_s, d_m, r, L = (int(x) for x in spec.split(","))
            _register(self.model, d_s, d_m, r, L,
                      self.vllm_config.model_config.dtype)
            stage_payload()
        return out

    GPUModelRunner.load_model = load_model
    GPUModelRunner._kvskill_cn_patched = True


class SkillWorkerExtension:

    def kvskill_cn_reload(self, path: str) -> int:
        os.environ["KVSKILL_CN_PATH"] = str(path)
        return stage_payload(str(path), force=True)


if os.environ.get("KVSKILL_CN_NO_AUTOPATCH") != "1":
    apply_patch()
