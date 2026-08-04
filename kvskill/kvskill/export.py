"""Exports a KV-Skill theta as a vLLM safetensors payload."""

from __future__ import annotations

import argparse
import json

import torch


def export_tensors(*, cn_a, cn_b, cn_k, cn_v, cn_w, cn_bl, meta: dict, out: str,
                   cn_gl=None) -> str:
    from safetensors.torch import save_file

    t = {"cn_a": cn_a, "cn_b": cn_b, "cn_k": cn_k, "cn_v": cn_v,
         "cn_w": cn_w, "cn_bl": cn_bl}
    if cn_gl is not None:
        t["cn_gl"] = cn_gl
    t = {k: v.detach().float().contiguous().cpu() for k, v in t.items()}
    per_depth = t["cn_a"].dim() == 3
    v_per_depth = t["cn_v"].dim() == 3
    hdr = {
        "cn": "1",
        "cn_depths": json.dumps([int(x) for x in meta["cn_depths"]]),
        "cn_ds": str(int(meta["cn_ds"])),
        "cn_r": str(int(meta["cn_r"])),
        "cn_dm": str(int(meta.get("cn_dm") or t["cn_a"].shape[-1])),
        "cn_nlayers": str(int(meta["cn_nlayers"])),
        "cn_per_depth": "1" if per_depth else "0",
        "cn_v_per_depth": "1" if v_per_depth else "0",
        "cn_gain": "1" if cn_gl is not None else "0",
        "base_model": str(meta.get("base_model", "")),
        "stage": str(meta.get("stage", "")),
    }
    save_file(t, out, metadata=hdr)
    return out


def _folded_ab(theta):
    import torch
    if theta.per_depth or theta.depth_rank:
        D = len(theta.depths)
        return (torch.stack([theta.A_eff(i) for i in range(D)]),
                torch.stack([theta.B_eff(i) for i in range(D)]))
    return theta.A, theta.B


def export_from_theta(theta, out: str) -> str:
    A, B = _folded_ab(theta)
    return export_tensors(cn_a=A, cn_b=B, cn_k=theta.K, cn_v=theta.V,
                          cn_w=theta.wg, cn_bl=theta.bl,
                          cn_gl=getattr(theta, "gl", None),
                          meta=theta.meta, out=out)


def export_from_artifact(path: str, out: str) -> str:
    import torch
    from kvskill.artifact import KVSkillArtifact

    art = KVSkillArtifact.load(path)
    assert art.meta.get("is_kvskill"), f"{path} is not a KV-Skill artifact"
    A, B = art.cn_a, art.cn_b
    if art.meta.get("cn_depth_rank"):
        A = torch.stack([art.cn_a + art.cn_ua[i] @ art.cn_va[i].T
                         for i in range(art.cn_ua.shape[0])])
        B = torch.stack([art.cn_b + art.cn_ub[i] @ art.cn_vb[i].T
                         for i in range(art.cn_ub.shape[0])])
    return export_tensors(cn_a=A, cn_b=B, cn_k=art.cn_k,
                          cn_v=art.cn_v, cn_w=art.cn_w, cn_bl=art.cn_bl,
                          cn_gl=art.cn_gl, meta=art.meta, out=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact_path", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = export_from_artifact(a.artifact_path, a.out)
    from safetensors import safe_open
    with safe_open(p, framework="pt", device="cpu") as f:
        print(f"[cn_export] {p} meta={f.metadata()}", flush=True)


if __name__ == "__main__":
    main()
