"""KVSkillArtifact: the on-disk / in-memory format for a KV skill — per-layer."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

FORMAT_VERSION = 1


@dataclass
class KVSkillArtifact:


    keys: list[torch.Tensor]
    values: list[torch.Tensor]

    beta: list[torch.Tensor] | None = None


    s0: list[torch.Tensor] | None = None


    conv0: list[torch.Tensor] | None = None


    op_w: list[torch.Tensor] | None = None
    op_b: list[torch.Tensor] | None = None
    op_g: list[torch.Tensor] | None = None


    op_sk: list[torch.Tensor] | None = None
    op_sv: list[torch.Tensor] | None = None
    op_g2: list[torch.Tensor] | None = None
    op_ltau: list[torch.Tensor] | None = None


    op_w_gdn: list[torch.Tensor] | None = None
    op_b_gdn: list[torch.Tensor] | None = None
    op_g_gdn: list[torch.Tensor] | None = None


    cn_a: torch.Tensor | None = None
    cn_b: torch.Tensor | None = None
    cn_k: torch.Tensor | None = None
    cn_v: torch.Tensor | None = None
    cn_w: torch.Tensor | None = None
    cn_bl: torch.Tensor | None = None


    cn_gl: torch.Tensor | None = None


    cn_ua: torch.Tensor | None = None
    cn_va: torch.Tensor | None = None
    cn_ub: torch.Tensor | None = None
    cn_vb: torch.Tensor | None = None
    meta: dict = field(default_factory=dict)


    @property
    def is_hybrid(self) -> bool:
        return self.meta.get("arch") == "qwen3_5" or self.s0 is not None

    @property
    def n_layers(self) -> int:

        return len(self.keys)

    @property
    def p(self) -> int:
        return self.keys[0].shape[1]

    @property
    def n_kv_heads(self) -> int:
        return self.keys[0].shape[0]

    @property
    def head_dim(self) -> int:
        return self.keys[0].shape[2]

    def num_params(self) -> int:
        n = sum(t.numel() for t in self.keys) + sum(t.numel() for t in self.values)
        if self.beta is not None:
            n += sum(t.numel() for t in self.beta)
        if self.s0 is not None:
            n += sum(t.numel() for t in self.s0)
        if self.op_w is not None:
            n += sum(t.numel() for t in self.op_w + self.op_b + self.op_g)
        if self.op_sk is not None:
            n += sum(t.numel() for t in self.op_sk + self.op_sv + self.op_g2
                     + self.op_ltau)
        if self.op_w_gdn is not None:
            n += sum(t.numel() for t in self.op_w_gdn + self.op_b_gdn + self.op_g_gdn)
        if self.cn_a is not None:
            n += sum(t.numel() for t in self._cn_tensors())
        return n


    _CN_NAMES = ("cn_a", "cn_b", "cn_k", "cn_v", "cn_w", "cn_bl")
    _CN_LR_NAMES = ("cn_ua", "cn_va", "cn_ub", "cn_vb")
    _CN_OPT_NAMES = ("cn_gl",)

    @property
    def is_kvskill(self) -> bool:
        return self.cn_a is not None

    def _cn_tensors(self) -> list[torch.Tensor]:
        return [getattr(self, n) for n in self._CN_NAMES] + \
               [getattr(self, n) for n in self._CN_OPT_NAMES
                if getattr(self, n) is not None]

    def validate(self) -> None:
        if len(self.keys) != len(self.values):
            raise ValueError("keys/values layer count mismatch")
        shape = self.keys[0].shape
        for i, (k, v) in enumerate(zip(self.keys, self.values)):
            if k.shape != shape or v.shape != shape:
                raise ValueError(f"layer {i}: inconsistent shape {k.shape}/{v.shape} vs {shape}")
        if self.beta is not None:
            for i, b in enumerate(self.beta):
                if b.shape != (self.n_kv_heads, self.p):
                    raise ValueError(f"beta layer {i}: shape {b.shape} != {(self.n_kv_heads, self.p)}")

        if self.s0 is not None:
            s0_shape = self.s0[0].shape
            for i, s in enumerate(self.s0):
                if s.shape != s0_shape:
                    raise ValueError(f"s0 layer {i}: inconsistent shape {s.shape} vs {s0_shape}")
        if self.conv0 is not None:
            if self.s0 is None or len(self.conv0) != len(self.s0):
                raise ValueError("conv0 present but does not align 1:1 with s0 (per linear layer)")
            conv_shape = self.conv0[0].shape
            for i, c in enumerate(self.conv0):
                if c.shape != conv_shape:
                    raise ValueError(f"conv0 layer {i}: inconsistent shape {c.shape} vs {conv_shape}")
        if self.op_w is not None:
            if len(self.op_w) != self.n_layers:
                raise ValueError("op_w must align 1:1 with full-attn layers")
            if self.op_b is None or self.op_g is None or \
                    len(self.op_b) != len(self.op_w) or len(self.op_g) != len(self.op_w):
                raise ValueError("op_b/op_g must align 1:1 with op_w")


            per_qh = bool(self.meta.get("op_w_per_qhead"))
            want_dim = 4 if per_qh else 3
            for i, (w, b) in enumerate(zip(self.op_w, self.op_b)):
                if w.dim() != want_dim or b.dim() != want_dim - 1:
                    raise ValueError(
                        f"op layer {i}: shapes {tuple(w.shape)}/{tuple(b.shape)} "
                        f"do not match op_w_per_qhead={per_qh} "
                        f"(expect {want_dim}-D op_w, {want_dim - 1}-D op_b)")
                if w.shape[:-2] != b.shape[:-1] or w.shape[-1] != b.shape[-1]:
                    raise ValueError(
                        f"op layer {i}: op_b {tuple(b.shape)} inconsistent with "
                        f"op_w {tuple(w.shape)}")
            if per_qh:
                n_kv, G = self.op_w[0].shape[0], self.op_w[0].shape[1]
                if int(self.op_g[0].shape[0]) != n_kv * G:
                    raise ValueError(
                        f"op_w_per_qhead: op_g has {int(self.op_g[0].shape[0])} "
                        f"gates but op_w implies n_kv*G = {n_kv}*{G}")
        if self.op_sk is not None:
            if self.op_w is None or len(self.op_sk) != len(self.op_w):
                raise ValueError("op_sk requires op_w and 1:1 layer alignment")
            if self.op_sv is None or self.op_g2 is None or self.op_ltau is None or \
                    not (len(self.op_sv) == len(self.op_g2) == len(self.op_ltau)
                         == len(self.op_sk)):
                raise ValueError("op_sv/op_g2/op_ltau must align 1:1 with op_sk")
            r = self.op_sk[0].shape[1]
            for i, (sk, sv) in enumerate(zip(self.op_sk, self.op_sv)):
                if sk.shape != sv.shape or sk.shape[1] != r:
                    raise ValueError(f"op slot layer {i}: shape {sk.shape}/{sv.shape}")
        if self.op_w_gdn is not None:

            if self.s0 is None or len(self.op_w_gdn) != len(self.s0):
                raise ValueError("op_w_gdn must align 1:1 with s0 (per linear layer)")
            if self.op_b_gdn is None or self.op_g_gdn is None or \
                    len(self.op_b_gdn) != len(self.op_w_gdn) or \
                    len(self.op_g_gdn) != len(self.op_w_gdn):
                raise ValueError("op_b_gdn/op_g_gdn must align 1:1 with op_w_gdn")
            shp = self.op_w_gdn[0].shape
            if len(shp) != 3:
                raise ValueError(f"op_w_gdn must be 3-D (H,K,V), got {tuple(shp)}")
            for i, (w, b, g) in enumerate(zip(self.op_w_gdn, self.op_b_gdn,
                                              self.op_g_gdn)):
                if w.shape != shp or tuple(b.shape) != (shp[0], shp[2]) \
                        or tuple(g.shape) != (shp[0],):
                    raise ValueError(
                        f"op gdn layer {i}: shapes {tuple(w.shape)}/"
                        f"{tuple(b.shape)}/{tuple(g.shape)} vs {tuple(shp)}")
        if self.cn_a is not None:
            missing = [n for n in self._CN_NAMES if getattr(self, n) is None]
            if missing:
                raise ValueError(f"KV-Skill artifact missing {missing}")


            n_dep = len(self.meta.get("cn_depths", []))
            per_depth = bool(self.meta.get("cn_per_depth"))
            want = 3 if per_depth else 2
            if self.cn_a.dim() != want or self.cn_b.dim() != want:
                raise ValueError(
                    f"cn_a/cn_b dims {self.cn_a.dim()}/{self.cn_b.dim()} do not "
                    f"match cn_per_depth={per_depth} (expect {want}-D)")
            if per_depth:
                if self.cn_a.shape[0] != n_dep or self.cn_b.shape[0] != n_dep:
                    raise ValueError(
                        f"per-depth cn_a/cn_b leading dim "
                        f"{self.cn_a.shape[0]}/{self.cn_b.shape[0]} != n_depths {n_dep}")
            d_s, d_m = self.cn_a.shape[-2], self.cn_a.shape[-1]
            if tuple(self.cn_b.shape[-2:]) != (d_m, d_s):
                raise ValueError(f"cn_b {tuple(self.cn_b.shape)} != (*, {d_m}, {d_s})")

            v_per_depth = bool(self.meta.get("cn_v_per_depth"))
            want_v = 3 if v_per_depth else 2
            if self.cn_v.dim() != want_v:
                raise ValueError(
                    f"cn_v dim {self.cn_v.dim()} does not match "
                    f"cn_v_per_depth={v_per_depth} (expect {want_v}-D)")
            if v_per_depth and self.cn_v.shape[0] != n_dep:
                raise ValueError(
                    f"per-depth cn_v leading dim {self.cn_v.shape[0]} != "
                    f"n_depths {n_dep}")
            if self.cn_k.dim() != 2 or self.cn_k.shape[0] != d_s:
                raise ValueError(
                    f"cn_k {tuple(self.cn_k.shape)} must be (d_s={d_s}, r)")
            if tuple(self.cn_v.shape[-2:]) != tuple(self.cn_k.shape):
                raise ValueError(
                    f"cn_v {tuple(self.cn_v.shape)} trailing shape != cn_k "
                    f"{tuple(self.cn_k.shape)}")

            if self.cn_gl is not None:
                if self.cn_gl.dim() != 1 or self.cn_gl.shape[0] != n_dep:
                    raise ValueError(
                        f"cn_gl {tuple(self.cn_gl.shape)} must be one log-gain per "
                        f"injection depth ({self.meta.get('cn_depths')})")
            if tuple(self.cn_w.shape) != (d_m,):
                raise ValueError(f"cn_w {tuple(self.cn_w.shape)} != {(d_m,)}")
            if self.cn_bl.dim() != 1 or self.cn_bl.shape[0] != len(self.meta.get("cn_depths", [])):
                raise ValueError(
                    f"cn_bl {tuple(self.cn_bl.shape)} must be one bias per "
                    f"injection depth ({self.meta.get('cn_depths')})")
            rk = int(self.meta.get("cn_depth_rank") or 0)
            have_lr = [n for n in self._CN_LR_NAMES if getattr(self, n) is not None]
            if rk:
                if len(have_lr) != 4:
                    raise ValueError(f"cn_depth_rank={rk} but factors present: {have_lr}")
                Dn = len(self.meta.get("cn_depths", []))
                for n in self._CN_LR_NAMES:
                    t = getattr(self, n)
                    if t.dim() != 3 or t.shape[0] != Dn or t.shape[2] != rk:
                        raise ValueError(f"{n} {tuple(t.shape)} != ({Dn}, *, {rk})")
            elif have_lr:
                raise ValueError(f"low-rank factors {have_lr} without meta.cn_depth_rank")
        mode = self.meta.get("position_mode")
        if mode not in ("orig_phase", "contiguous"):
            raise ValueError(f"meta.position_mode must be set (got {mode!r})")

    def to(self, device=None, dtype=None) -> "KVSkillArtifact":
        f = lambda t: t.to(device=device or t.device, dtype=dtype or t.dtype)
        return KVSkillArtifact(
            keys=[f(t) for t in self.keys],
            values=[f(t) for t in self.values],
            beta=None if self.beta is None else [f(t.float()) for t in self.beta],
            s0=None if self.s0 is None else [f(t) for t in self.s0],
            conv0=None if self.conv0 is None else [f(t) for t in self.conv0],
            op_w=None if self.op_w is None else [f(t) for t in self.op_w],
            op_b=None if self.op_b is None else [f(t) for t in self.op_b],
            op_g=None if self.op_g is None else [f(t) for t in self.op_g],
            op_sk=None if self.op_sk is None else [f(t) for t in self.op_sk],
            op_sv=None if self.op_sv is None else [f(t) for t in self.op_sv],
            op_g2=None if self.op_g2 is None else [f(t) for t in self.op_g2],
            op_ltau=None if self.op_ltau is None else [f(t) for t in self.op_ltau],
            op_w_gdn=None if self.op_w_gdn is None else [f(t) for t in self.op_w_gdn],
            op_b_gdn=None if self.op_b_gdn is None else [f(t) for t in self.op_b_gdn],
            op_g_gdn=None if self.op_g_gdn is None else [f(t) for t in self.op_g_gdn],
            **{n: (None if getattr(self, n) is None else f(getattr(self, n)))
               for n in self._CN_NAMES + self._CN_LR_NAMES + self._CN_OPT_NAMES},
            meta=dict(self.meta),
        )


    def save(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        self.validate()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        for i, (k, v) in enumerate(zip(self.keys, self.values)):
            tensors[f"key.{i}"] = k.contiguous().cpu()
            tensors[f"value.{i}"] = v.contiguous().cpu()
        if self.beta is not None:
            for i, b in enumerate(self.beta):
                tensors[f"beta.{i}"] = b.contiguous().cpu()
        if self.s0 is not None:
            for i, s in enumerate(self.s0):
                tensors[f"s0.{i}"] = s.contiguous().cpu()
        if self.conv0 is not None:
            for i, c in enumerate(self.conv0):
                tensors[f"conv0.{i}"] = c.contiguous().cpu()
        if self.op_w is not None:
            for i, (w, b, g) in enumerate(zip(self.op_w, self.op_b, self.op_g)):
                tensors[f"op_w.{i}"] = w.contiguous().cpu()
                tensors[f"op_b.{i}"] = b.contiguous().cpu()
                tensors[f"op_g.{i}"] = g.contiguous().cpu()
        if self.op_sk is not None:
            for i in range(len(self.op_sk)):
                tensors[f"op_sk.{i}"] = self.op_sk[i].contiguous().cpu()
                tensors[f"op_sv.{i}"] = self.op_sv[i].contiguous().cpu()
                tensors[f"op_g2.{i}"] = self.op_g2[i].contiguous().cpu()
                tensors[f"op_ltau.{i}"] = self.op_ltau[i].contiguous().cpu()
        if self.op_w_gdn is not None:
            for i, (w, b, g) in enumerate(zip(self.op_w_gdn, self.op_b_gdn,
                                              self.op_g_gdn)):
                tensors[f"op_w_gdn.{i}"] = w.contiguous().cpu()
                tensors[f"op_b_gdn.{i}"] = b.contiguous().cpu()
                tensors[f"op_g_gdn.{i}"] = g.contiguous().cpu()
        if self.cn_a is not None:
            for n in self._CN_NAMES:
                tensors[n] = getattr(self, n).contiguous().cpu()
            for n in self._CN_LR_NAMES + self._CN_OPT_NAMES:
                if getattr(self, n) is not None:
                    tensors[n] = getattr(self, n).contiguous().cpu()
        save_file(tensors, str(path / "tensors.safetensors"))
        meta = dict(self.meta)
        meta.update(
            format_version=FORMAT_VERSION,
            n_layers=self.n_layers,
            p=self.p,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            has_beta=self.beta is not None,
            n_s0=0 if self.s0 is None else len(self.s0),
            n_conv0=0 if self.conv0 is None else len(self.conv0),
            n_op=0 if self.op_w is None else len(self.op_w),

            op_w_group=(0 if self.op_w is None else
                        (int(self.op_w[0].shape[1]) if self.op_w[0].dim() == 4 else 1)),
            n_op_slots=0 if self.op_sk is None else len(self.op_sk),
            op_slot_r=0 if self.op_sk is None else int(self.op_sk[0].shape[1]),

            n_op_gdn=0 if self.op_w_gdn is None else len(self.op_w_gdn),
            has_theta=self.cn_a is not None,
            saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        (path / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "KVSkillArtifact":
        from safetensors.torch import load_file

        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        tensors = load_file(str(path / "tensors.safetensors"), device=device)
        L = meta["n_layers"]
        art = cls(
            keys=[tensors[f"key.{i}"] for i in range(L)],
            values=[tensors[f"value.{i}"] for i in range(L)],
            beta=[tensors[f"beta.{i}"] for i in range(L)] if meta.get("has_beta") else None,
            s0=[tensors[f"s0.{i}"] for i in range(meta.get("n_s0", 0))] or None,
            conv0=[tensors[f"conv0.{i}"] for i in range(meta.get("n_conv0", 0))] or None,
            op_w=[tensors[f"op_w.{i}"] for i in range(meta.get("n_op", 0))] or None,
            op_b=[tensors[f"op_b.{i}"] for i in range(meta.get("n_op", 0))] or None,
            op_g=[tensors[f"op_g.{i}"] for i in range(meta.get("n_op", 0))] or None,
            op_sk=[tensors[f"op_sk.{i}"] for i in range(meta.get("n_op_slots", 0))] or None,
            op_sv=[tensors[f"op_sv.{i}"] for i in range(meta.get("n_op_slots", 0))] or None,
            op_g2=[tensors[f"op_g2.{i}"] for i in range(meta.get("n_op_slots", 0))] or None,
            op_ltau=[tensors[f"op_ltau.{i}"] for i in range(meta.get("n_op_slots", 0))] or None,
            op_w_gdn=[tensors[f"op_w_gdn.{i}"] for i in range(meta.get("n_op_gdn", 0))] or None,
            op_b_gdn=[tensors[f"op_b_gdn.{i}"] for i in range(meta.get("n_op_gdn", 0))] or None,
            op_g_gdn=[tensors[f"op_g_gdn.{i}"] for i in range(meta.get("n_op_gdn", 0))] or None,
            **({n: tensors[n] for n in cls._CN_NAMES}
               if meta.get("has_theta") else {}),
            **({n: tensors[n]
                for n in cls._CN_LR_NAMES + cls._CN_OPT_NAMES if n in tensors}
               if meta.get("has_theta") else {}),
            meta=meta,
        )
        art.validate()
        return art


    @classmethod
    def from_layer_kv(
        cls,
        keys: list[torch.Tensor],
        values: list[torch.Tensor],
        *,
        base_model: str,
        position_mode: str,
        logical_len: int | None = None,
        stage: str = "init",
        **extra_meta,
    ) -> "KVSkillArtifact":
        squeeze = lambda t: t.squeeze(0) if t.dim() == 4 else t
        art = cls(
            keys=[squeeze(k).detach().clone() for k in keys],
            values=[squeeze(v).detach().clone() for v in values],
            meta=dict(
                base_model=base_model,
                position_mode=position_mode,
                logical_len=logical_len,
                stage=stage,
                **extra_meta,
            ),
        )
        art.validate()
        return art

    @classmethod
    def from_hybrid_states(
        cls,
        keys: list[torch.Tensor],
        values: list[torch.Tensor],
        s0: list[torch.Tensor],
        conv0: list[torch.Tensor],
        *,
        base_model: str,
        full_attn_layers: list[int],
        linear_layers: list[int],
        position_mode: str = "orig_phase",
        logical_len: int | None = None,
        stage: str = "warmstart",
        **extra_meta,
    ) -> "KVSkillArtifact":

        drop = lambda t: t.squeeze(0) if t.dim() >= 3 and t.shape[0] == 1 else t
        art = cls(
            keys=[drop(k).detach().clone() for k in keys],
            values=[drop(v).detach().clone() for v in values],
            s0=[drop(s).detach().float().clone() for s in s0],
            conv0=[drop(c).detach().float().clone() for c in conv0],
            meta=dict(
                arch="qwen3_5",
                base_model=base_model,
                position_mode=position_mode,
                logical_len=logical_len,
                stage=stage,
                full_attn_layers=list(full_attn_layers),
                linear_layers=list(linear_layers),
                **extra_meta,
            ),
        )
        art.validate()
        return art
