"""Builds a fresh KV-Skill artifact on CPU: A/B/K random, V zero by default."""

from __future__ import annotations

import argparse

import torch

from kvskill.artifact import KVSkillArtifact
from kvskill.dims import SkillDims


def _value_init(d_s: int, r: int, kind: str, fro: float,
                g: torch.Generator) -> torch.Tensor:
    if kind == "zero":
        return torch.zeros(d_s, r)
    if kind != "rand":
        raise ValueError(f"unknown --v_init {kind!r} (expected zero|rand)")
    if not fro > 0:
        raise ValueError(
            "--v_init rand needs a positive target Frobenius norm; pass "
            "--v_fro directly or --v_ref <artifact> to copy an existing one")
    q, _ = torch.linalg.qr(torch.randn(d_s, r, generator=g))
    q = q * (fro / (r ** 0.5))

    return q * torch.sign(q[0].where(q[0] != 0, torch.ones(())))


def build_theta(out_path: str, *, model_name: str = "Qwen/Qwen3.5-4B",
                    d_s: int = 256, r: int = 32, seed: int = 0,
                    rhos=(0.25, 0.5, 0.75, 1.0), b_l: float = 0.0,
                    v_init: str = "zero", v_fro: float = 0.0,
                    v_per_depth: bool = False, gain: bool = False) -> None:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name)
    dims = SkillDims.from_config(cfg)
    d_m = dims.d_m
    depths = dims.depths(rhos)
    g = torch.Generator().manual_seed(seed)

    meta = dict(
        arch=dims.model_type,
        base_model=model_name,
        position_mode="contiguous",
        logical_len=0,
        stage="kvskill-init",
        full_attn_layers=list(dims.full_attn_layers),
        linear_layers=list(dims.linear_layers),
        is_kvskill=True,
        cn_depths=depths,
        cn_rhos=list(rhos),
        cn_ds=d_s,
        cn_r=r,
        cn_dm=d_m,
        cn_nlayers=dims.n_layers,
        cn_seed=seed,
        cn_bl_init=b_l,
        cn_s0_shape=list(dims.s0_shape),
        cn_conv0_shape=list(dims.conv0_shape),
        cn_v_init=v_init,
        cn_v_fro=float(v_fro),
    )

    cn_v = _value_init(d_s, r, v_init, v_fro,
                       torch.Generator().manual_seed(seed + 991))


    if v_per_depth:
        cn_v = cn_v.unsqueeze(0).expand(len(depths), *cn_v.shape).contiguous()
        meta["cn_v_per_depth"] = True
    cn_gl = torch.zeros(len(depths)) if gain else None
    if gain:
        meta["cn_gain"] = True
    art = KVSkillArtifact(

        keys=[torch.zeros(dims.n_kv, 0, dims.head_dim, dtype=torch.bfloat16)
              for _ in dims.full_attn_layers],
        values=[torch.zeros(dims.n_kv, 0, dims.head_dim, dtype=torch.bfloat16)
                for _ in dims.full_attn_layers],
        cn_a=torch.randn(d_s, d_m, generator=g) / (d_m ** 0.5),
        cn_b=torch.randn(d_m, d_s, generator=g) / (d_s ** 0.5),
        cn_k=torch.randn(d_s, r, generator=g),
        cn_v=cn_v,
        cn_w=torch.zeros(d_m),
        cn_bl=torch.full((len(depths),), float(b_l)),
        cn_gl=cn_gl,
        meta=meta,
    )
    art.validate()
    art.save(out_path)
    n = art.num_params()
    if v_init == "zero":
        note = "V_s=0 -> exact no-op start"
    else:
        import torch.nn.functional as _F
        vn = _F.normalize(cn_v, dim=0)
        cos = vn.T @ vn
        off = cos[~torch.eye(r, dtype=torch.bool)].abs().mean()
        note = (f"V_s={v_init} ||V||_F={float(cn_v.norm()):.4f} "
                f"mean|cos|={float(off):.4f} -> NOT a no-op; theta0 != no-skill")
    print(f"[theta_init] {out_path}: arch={dims.model_type} d_m={d_m} "
          f"L={dims.n_layers} d_s={d_s} r={r} depths={depths} "
          f"(rho={list(rhos)}) b_l={b_l} v_per_depth={v_per_depth} gain={gain} "
          f"params={n:,} ({n/1e6:.3f}M)  ({note})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--d_s", type=int, default=256)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--b_l", type=float, default=0.0,
                    help="per-depth gate bias init (0 -> sigma=0.5 open; -2 -> 0.12)")
    ap.add_argument("--rhos", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--v_init", default="zero", choices=["zero", "rand"],
                    help="slot VALUE init. zero = bitwise no-op (main line); "
                         "rand = norm-matched orthonormal basis (A1-rand arm, "
                         "Experiment 35) -- gives up the no-op anchor")
    ap.add_argument("--v_fro", type=float, default=0.0,
                    help="target ||V||_F for --v_init rand")
    ap.add_argument("--v_ref",
                    help="artifact dir whose ||V||_F to copy (sets --v_fro)")
    ap.add_argument("--v_per_depth", action="store_true",
                    help="S2: one slot-VALUE matrix per injection depth "
                         "(cn_v (D,d_s,r)); addressing cn_k stays shared. With "
                         "--v_init zero theta0 is still the exact no-op.")
    ap.add_argument("--gain", action="store_true",
                    help="S3: materialize the per-depth log-gain at 0 "
                         "(gamma_l = 1, numerically a no-op) so the D scalars train")
    a = ap.parse_args()
    rhos = tuple(float(x) for x in a.rhos.split(",") if x.strip())
    v_fro = a.v_fro
    if a.v_ref:
        import os
        from safetensors.torch import safe_open
        st = os.path.join(a.v_ref, "tensors.safetensors")
        with safe_open(st, "pt") as f:
            v_fro = float(f.get_tensor("cn_v").float().norm())
        print(f"[theta_init] ||V||_F copied from {a.v_ref}: {v_fro:.6f}")
    build_theta(a.out, model_name=a.model, d_s=a.d_s, r=a.r, seed=a.seed,
                    rhos=rhos, b_l=a.b_l, v_init=a.v_init, v_fro=v_fro,
                    v_per_depth=a.v_per_depth, gain=a.gain)


if __name__ == "__main__":
    main()
