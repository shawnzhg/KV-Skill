"""The trainable KV-Skill parameters and the residual-stream forward hooks."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from kvskill.artifact import KVSkillArtifact


class SkillTheta:

    def __init__(self, art: KVSkillArtifact, *, device="cuda",
                 compute_dtype=torch.bfloat16, seed: int = 0,
                 expand_per_depth: bool = False, depth_rank: int = 0,
                 expand_v_per_depth: bool = False, gain: bool = False):
        assert art.meta.get("is_kvskill"), \
            "SkillTheta requires a KV-Skill artifact (kvskill.init_theta)"
        self.device = device
        self.compute_dtype = compute_dtype
        self.meta = dict(art.meta)
        self.meta["logical_len"] = 0
        self.full_idx = list(art.meta["full_attn_layers"])
        self.linear_idx = list(art.meta["linear_layers"])
        self.depths = list(art.meta["cn_depths"])
        self.d_s = int(art.meta["cn_ds"])
        self.r = int(art.meta["cn_r"])
        self.gb_lr: float | None = None
        self.frozen: set[str] = set()

        leaf = lambda t: (t.detach().to(device=device, dtype=torch.float32)
                          .clone().requires_grad_(True))
        D = len(self.depths)


        self.per_depth = bool(art.meta.get("cn_per_depth")) or expand_per_depth
        self.depth_rank = int(art.meta.get("cn_depth_rank") or depth_rank)
        assert not (self.per_depth and self.depth_rank), \
            "A5 (per_depth) and A6 (depth_rank) are mutually exclusive arms"
        cn_a, cn_b = art.cn_a, art.cn_b
        if expand_per_depth and cn_a.dim() == 2:
            cn_a = cn_a.unsqueeze(0).expand(D, *cn_a.shape).contiguous()
            cn_b = cn_b.unsqueeze(0).expand(D, *cn_b.shape).contiguous()
            self.meta["cn_per_depth"] = True
        self.A = leaf(cn_a)
        self.B = leaf(cn_b)
        self.K = leaf(art.cn_k)


        self.v_per_depth = bool(art.meta.get("cn_v_per_depth")) or expand_v_per_depth
        cn_v = art.cn_v
        if expand_v_per_depth and cn_v.dim() == 2:
            cn_v = cn_v.unsqueeze(0).expand(D, *cn_v.shape).contiguous()
            self.meta["cn_v_per_depth"] = True
        self.V = leaf(cn_v)
        self.wg = leaf(art.cn_w)
        self.bl = leaf(art.cn_bl)


        self.gl = None
        if getattr(art, "cn_gl", None) is not None:
            self.gl = leaf(art.cn_gl)
        elif gain:
            self.gl = leaf(torch.zeros(D))
            self.meta["cn_gain"] = True
        self.Ua = self.Va = self.Ub = self.Vb = None
        if self.depth_rank:
            rk = self.depth_rank
            d_m = self.A.shape[-1]
            if getattr(art, "cn_ua", None) is not None:
                self.Ua, self.Va = leaf(art.cn_ua), leaf(art.cn_va)
                self.Ub, self.Vb = leaf(art.cn_ub), leaf(art.cn_vb)
            else:
                g = torch.Generator().manual_seed(seed + 7)
                mk = lambda *s: leaf(torch.randn(*s, generator=g) / (s[-2] ** 0.5))
                zk = lambda *s: leaf(torch.zeros(*s))
                self.Ua = mk(D, self.d_s, rk); self.Va = zk(D, d_m, rk)
                self.Ub = mk(D, d_m, rk);      self.Vb = zk(D, self.d_s, rk)
            self.meta["cn_depth_rank"] = rk


        s0_shape = tuple(art.meta.get("cn_s0_shape") or ())
        conv_shape = tuple(art.meta.get("cn_conv0_shape") or ())
        n_lin = len(self.linear_idx) if s0_shape else 0
        self._s0 = [torch.zeros(s0_shape, device=device, dtype=torch.float32)
                    for _ in range(n_lin)]
        self.conv0 = [torch.zeros(conv_shape, device=device, dtype=compute_dtype)
                      for _ in range(n_lin)]

        n_kv = art.n_kv_heads if art.keys else 1
        D = art.head_dim if art.keys else 1
        self._empty_bf16 = [torch.zeros(n_kv, 0, D, device=device,
                                        dtype=compute_dtype) for _ in self.full_idx]
        self._empty_fp32 = [torch.zeros(n_kv, 0, D, device=device,
                                        dtype=torch.float32) for _ in self.full_idx]
        self._n_kv, self._head_dim = n_kv, D


    @property
    def s0(self):
        return self._s0

    def s0_tensors(self):    return self._s0
    def conv0_tensors(self): return self.conv0

    @property
    def k_mirror(self): return self._empty_bf16
    @property
    def v_mirror(self): return self._empty_bf16
    @property
    def k_master(self): return self._empty_fp32
    @property
    def v_master(self): return self._empty_fp32
    def k_tensors(self):    return self._empty_bf16
    def v_tensors(self):    return self._empty_bf16

    @property
    def p(self): return 0


    def A_eff(self, li: int):
        if self.depth_rank:
            return self.A + self.Ua[li] @ self.Va[li].T
        return self.A[li] if self.per_depth else self.A

    def B_eff(self, li: int):
        if self.depth_rank:
            return self.B + self.Ub[li] @ self.Vb[li].T
        return self.B[li] if self.per_depth else self.B

    def V_eff(self, li: int):
        return self.V[li] if self.v_per_depth else self.V


    _FREEZABLE = {"A": "A", "B": "B", "K": "K", "V": "V", "w": "wg", "b": "bl",
                  "g": "gl",
                  "Ua": "Ua", "Va": "Va", "Ub": "Ub", "Vb": "Vb"}

    def freeze_names_(self, spec: str):
        names = [s.strip() for s in spec.split(",") if s.strip()]
        assert names, "freeze_names_ received an empty spec"
        bad = [n for n in names if n not in self._FREEZABLE]
        assert not bad, f"unknown freezable tensor name(s) {bad}; valid values {sorted(self._FREEZABLE)}"
        for n in names:
            t = getattr(self, self._FREEZABLE[n])
            assert t is not None, f"tensor {n} does not exist under this config (e.g. Ua/Va when depth_rank is off)"
            t.requires_grad_(False)
            self.frozen.add(n)
        assert self.trainable_params(), "all tensors are frozen, no trainable parameters left"
        return self

    def _is_frozen(self, t) -> bool:
        return any(getattr(self, self._FREEZABLE[n]) is t for n in self.frozen)


    def param_groups(self, lr: float, keys_lr_scale: float, s0_lr_scale: float):


        gb = self.gb_lr if self.gb_lr is not None else lr
        main = [self.K, self.V, self.A, self.B]
        if self.depth_rank:
            main += [self.Ua, self.Va, self.Ub, self.Vb]
        main = [t for t in main if not self._is_frozen(t)]

        cal = (self.wg, self.bl) if self.gl is None else (self.wg, self.bl, self.gl)
        gbp = [t for t in cal if not self._is_frozen(t)]
        groups = []
        if main:
            groups.append({"params": main, "lr": lr})
        if gbp:
            groups.append({"params": gbp, "lr": gb})
        return groups

    def _tensor_list(self):
        out = [self.A, self.B, self.K, self.V, self.wg, self.bl]
        if self.gl is not None:
            out.append(self.gl)
        if self.depth_rank:
            out += [self.Ua, self.Va, self.Ub, self.Vb]
        return out

    def trainable_params(self):
        return [t for t in self._tensor_list() if not self._is_frozen(t)]

    def all_params(self):
        return self._tensor_list()

    def num_trainable(self):
        return sum(t.numel() for t in self.trainable_params())

    def freeze_(self):
        for t in self.trainable_params():
            t.requires_grad_(False)
        return self

    @torch.no_grad()
    def sync_mirror_from_master(self):
        pass

    def accumulate_kv_grads(self):
        pass

    @torch.no_grad()
    def clip_delta_grads_(self, max_norm: float, s0_max_norm: float | None = None) -> float:
        mx = 0.0
        for t in self.trainable_params():
            if t.grad is not None:
                n = t.grad.norm()
                mx = max(mx, float(n))
                t.grad.mul_((max_norm / (n + 1e-12)).clamp(max=1.0))
        return mx


    def to_artifact(self, *, stage: str, **extra_meta) -> KVSkillArtifact:
        meta = dict(self.meta)
        meta.pop("format_version", None)
        meta["logical_len"] = 0
        meta.update(stage=stage, **extra_meta)
        n_kv, D = self._n_kv, self._head_dim
        art = KVSkillArtifact(
            keys=[torch.zeros(n_kv, 0, D, dtype=torch.bfloat16)
                  for _ in self.full_idx],
            values=[torch.zeros(n_kv, 0, D, dtype=torch.bfloat16)
                    for _ in self.full_idx],
            cn_a=self.A.detach().float().cpu(),
            cn_b=self.B.detach().float().cpu(),
            cn_k=self.K.detach().float().cpu(),
            cn_v=self.V.detach().float().cpu(),
            cn_w=self.wg.detach().float().cpu(),
            cn_bl=self.bl.detach().float().cpu(),
            cn_gl=(None if self.gl is None
                   else self.gl.detach().float().cpu()),
            **({n: getattr(self, m).detach().float().cpu()
                for n, m in (("cn_ua", "Ua"), ("cn_va", "Va"),
                             ("cn_ub", "Ub"), ("cn_vb", "Vb"))}
               if self.depth_rank else {}),
            meta=meta,
        )
        art.validate()
        return art


class SkillBranch:

    def __init__(self, flex, depths: list[int]):
        self.flex = flex
        self.depths = list(depths)
        self.src: SkillTheta | None = None
        self.probe = False
        self.scales: dict[int, float] = {}
        self.gates: dict[int, float] = {}


        self.record = False
        self.rec_g: dict[int, list] = {}
        self.rec_dn: dict[int, list] = {}


        self.capture = False
        self.captured: dict[int, torch.Tensor] = {}
        self._handles = []
        layers = flex.text_model.layers

        bad = [d for d in self.depths if not 0 <= d < len(layers)]
        if bad:
            raise ValueError(
                f"SkillBranch: injection depths {bad} out of range for a "
                f"{len(layers)}-layer model ({type(flex.model).__name__}); the "
                f"artifact was built for a DEEPER backbone. Check that --model_name "
                f"matches the artifact's base_model (cn_nlayers/cn_dm size the branch "
                f"to that specific model).")
        for li, idx in enumerate(depths):
            self._handles.append(
                layers[idx].register_forward_hook(self._hook(li, idx)))

    def bind(self, theta):
        self.src = theta if isinstance(theta, SkillTheta) else None

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _hook(self, li: int, layer_idx: int):
        def fn(module, args, output):
            src = self.src
            if src is None:
                return None
            is_t = torch.is_tensor(output)
            h = output if is_t else output[0]
            if not torch.is_tensor(h):
                raise TypeError(
                    f"KV-Skill hook on layer {layer_idx}: expected the residual "
                    f"stream as a tensor (or first tuple element), got "
                    f"{type(output).__name__}/{type(h).__name__}")
            x = h.float()
            rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            A_l, B_l = src.A_eff(li), src.B_eff(li)
            q = F.normalize(rms @ A_l.T, dim=-1)
            Kn = F.normalize(src.K, dim=0)
            a = q @ Kn
            rv = a @ src.V_eff(li).T
            g = torch.sigmoid(rms @ src.wg + src.bl[li])
            delta = g.unsqueeze(-1) * (rv @ B_l.T)
            if src.gl is not None:
                delta = src.gl[li].exp() * delta
            if self.probe:
                with torch.no_grad():
                    self.scales[layer_idx] = float(
                        delta.norm() / (x.norm() + 1e-12))
                    self.gates[layer_idx] = float(g.mean())
            if self.record:
                with torch.no_grad():
                    self.rec_g.setdefault(layer_idx, []).append(
                        g.reshape(-1).float().cpu())
                    self.rec_dn.setdefault(layer_idx, []).append(
                        delta.norm(dim=-1).reshape(-1).float().cpu())
            out = h + delta.to(h.dtype)
            if self.capture:
                self.captured[layer_idx] = out
            if is_t:
                return out
            return (out,) + tuple(output[1:])
        return fn
