"""Export a KVSkillArtifact into the SkillConnector payload format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from kvskill.artifact import KVSkillArtifact


PLACEHOLDER_TOKEN_ID_DEFAULT = 151643


def build_payload(keys, values, s0, conv0, *, full_layers, linear_layers,
                  base_model: str = "", stage: str = "", source: str = "",
                  placeholder_token_id: int = PLACEHOLDER_TOKEN_ID_DEFAULT,
                  ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    assert len(full_layers) == len(keys) == len(values)
    assert len(linear_layers) == len(s0) == len(conv0)

    tensors: dict[str, torch.Tensor] = {}
    for n, L in enumerate(full_layers):
        k, v = keys[n].detach(), values[n].detach()
        assert k.dim() == 3 and k.shape == v.shape, (L, k.shape, v.shape)
        tensors[f"full.{L}.k"] = k.to(torch.bfloat16).cpu().contiguous()
        tensors[f"full.{L}.v"] = v.to(torch.bfloat16).cpu().contiguous()

    conv_kernel = conv0[0].shape[-1]
    for n, L in enumerate(linear_layers):
        s, c = s0[n].detach(), conv0[n].detach()
        assert s.dim() == 3, (L, s.shape)
        assert c.dim() == 2, (L, c.shape)

        tensors[f"linear.{L}.ssm"] = s.float().transpose(-1, -2).cpu().contiguous()

        tensors[f"linear.{L}.conv"] = (
            c[:, -(conv_kernel - 1):].to(torch.bfloat16).cpu().contiguous()
        )

    meta = {
        "format": "kvskill-vllm-theta-v1",
        "p": str(keys[0].shape[-2]),
        "n_kv_heads": str(keys[0].shape[0]),
        "head_dim": str(keys[0].shape[-1]),
        "placeholder_token_id": str(placeholder_token_id),
        "base_model": str(base_model),
        "full_attn_layers": json.dumps(list(full_layers)),
        "linear_layers": json.dumps(list(linear_layers)),
        "ssm_layout": "h_v_k",
        "conv_cols": str(conv_kernel - 1),
        "conv_order": "oldest_to_newest",
        "source_artifact": str(source),
        "stage": str(stage),
    }
    return tensors, meta


def save_payload(tensors: dict, meta: dict, out_path: str):
    from safetensors.torch import save_file
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata=meta)
    tmp.replace(out)


def _maybe_shift_keys(keys, *, p: int, logical_len: int | None, base_model: str):
    n = int(logical_len or p)
    if n == p:
        return keys, 0
    raise RuntimeError(
        f"Only KV-Skill artifacts are supported; a compressed KV prefix "
        f"(p={p} < logical_len={n}) is not supported.")


def export_from_theta(theta, out_path: str,
                      placeholder_token_id: int = PLACEHOLDER_TOKEN_ID_DEFAULT) -> dict:
    if getattr(theta, "meta", {}).get("operator") and hasattr(theta, "op_w_eff"):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            art_dir = f"{td}/artifact-live"
            theta.to_artifact(stage="rl-live").save(art_dir)
            return export_operator_payload(art_dir, out_path, placeholder_token_id)
    keys = theta.k_tensors()
    keys, delta = _maybe_shift_keys(
        keys, p=keys[0].shape[-2],
        logical_len=theta.meta.get("logical_len"), base_model=theta.base_model)
    tensors, meta = build_payload(
        keys, theta.v_tensors(),
        [s.detach() for s in theta.s0], theta.conv0,
        full_layers=theta.full_idx, linear_layers=theta.linear_idx,
        base_model=theta.base_model, stage="rl-live",
        placeholder_token_id=placeholder_token_id,
    )
    meta["phase_shift"] = str(delta)
    meta["orig_logical_len"] = str(theta.meta.get("logical_len") or keys[0].shape[-2])
    save_payload(tensors, meta, out_path)
    return meta


def export_operator_payload(artifact_path: str, out_path: str,
                            placeholder_token_id: int = PLACEHOLDER_TOKEN_ID_DEFAULT) -> dict:
    art = KVSkillArtifact.load(artifact_path)
    if not art.meta.get("operator") or art.op_w is None:
        raise ValueError(f"{artifact_path} is not an operator artifact")
    if not art.is_hybrid or art.s0 is None or art.conv0 is None:
        return _export_operator_payload_pure(art, out_path, artifact_path,
                                             placeholder_token_id)
    full_layers = list(art.meta["full_attn_layers"])
    empty_k = [torch.zeros_like(k) for k in art.keys]
    tensors, meta = build_payload(
        empty_k, art.values, art.s0, art.conv0,
        full_layers=full_layers,
        linear_layers=art.meta["linear_layers"],
        base_model=art.meta.get("base_model", ""),
        stage=art.meta.get("stage", ""), source=artifact_path,
        placeholder_token_id=placeholder_token_id,
    )
    tensors = {k: v for k, v in tensors.items() if not k.startswith("full.")}
    meta["p"] = "0"
    meta["op"] = "1"
    meta["op_layers"] = json.dumps(sorted(full_layers))

    meta["op_per_qhead"] = "1" if art.op_w[0].dim() == 4 else "0"
    meta["op_group"] = str(int(art.op_w[0].shape[1]) if art.op_w[0].dim() == 4 else 1)
    for i, lid in enumerate(full_layers):
        tensors[f"op.{lid}.w"] = art.op_w[i].detach().to(torch.bfloat16).contiguous()
        tensors[f"op.{lid}.b"] = art.op_b[i].detach().to(torch.bfloat16).contiguous()
        tensors[f"op.{lid}.g"] = art.op_g[i].detach().to(torch.float32).contiguous()

    meta["op_slot_r"] = str(0 if art.op_sk is None else int(art.op_sk[0].shape[1]))
    if art.op_sk is not None:
        for i, lid in enumerate(full_layers):
            tensors[f"op.{lid}.sk"] = art.op_sk[i].detach().to(torch.bfloat16).contiguous()
            tensors[f"op.{lid}.sv"] = art.op_sv[i].detach().to(torch.bfloat16).contiguous()
            tensors[f"op.{lid}.g2"] = art.op_g2[i].detach().to(torch.float32).contiguous()
            tensors[f"op.{lid}.ltau"] = art.op_ltau[i].detach().to(torch.float32).contiguous()


    meta["op_gdn"] = "1" if art.op_w_gdn is not None else "0"
    if art.op_w_gdn is not None:
        lin_layers = list(art.meta["linear_layers"])
        meta["op_gdn_layers"] = json.dumps(lin_layers)
        meta["op_gdn_hook"] = str(art.meta.get("op_gdn_hook", "prenorm"))
        for i, lid in enumerate(lin_layers):
            tensors[f"op.{lid}.wg"] = art.op_w_gdn[i].detach().to(torch.bfloat16).contiguous()
            tensors[f"op.{lid}.bg"] = art.op_b_gdn[i].detach().to(torch.bfloat16).contiguous()
            tensors[f"op.{lid}.gg"] = art.op_g_gdn[i].detach().to(torch.float32).contiguous()
    save_payload(tensors, meta, out_path)
    return meta


def _export_operator_payload_pure(art: KVSkillArtifact, out_path: str,
                                  source: str, placeholder_token_id: int) -> dict:
    if art.op_sk is not None:
        raise NotImplementedError(
            "pure-transformer operator payload: v2 slot dictionaries are not "
            "supported (llama3_1 backend is v1 matrix-form only)")
    layers = sorted(art.meta.get("full_attn_layers") or range(len(art.op_w)))
    if len(layers) != len(art.op_w):
        raise ValueError(f"op layer map {layers} does not cover "
                         f"{len(art.op_w)} operator tensors")
    tensors: dict[str, torch.Tensor] = {}
    for i, lid in enumerate(layers):
        tensors[f"op.{lid}.w"] = art.op_w[i].detach().to(torch.bfloat16).contiguous()
        tensors[f"op.{lid}.b"] = art.op_b[i].detach().to(torch.bfloat16).contiguous()
        tensors[f"op.{lid}.g"] = art.op_g[i].detach().to(torch.float32).contiguous()
    meta = {
        "format": "kvskill-vllm-theta-v1",
        "p": "0",
        "n_kv_heads": str(int(art.op_w[0].shape[0])),
        "head_dim": str(int(art.op_w[0].shape[-2])),
        "placeholder_token_id": str(placeholder_token_id),
        "base_model": str(art.meta.get("base_model", "")),
        "full_attn_layers": json.dumps(layers),
        "linear_layers": "[]",
        "ssm_layout": "h_v_k",
        "conv_cols": "0",
        "conv_order": "oldest_to_newest",
        "source_artifact": str(source),
        "stage": str(art.meta.get("stage", "")),
        "op": "1",
        "op_layers": json.dumps(layers),
        "op_slot_r": "0",

        "op_per_qhead": "1" if art.op_w[0].dim() == 4 else "0",
        "op_group": str(int(art.op_w[0].shape[1]) if art.op_w[0].dim() == 4 else 1),
    }
    save_payload(tensors, meta, out_path)
    return meta


def export_payload(artifact_path: str, out_path: str,
                   placeholder_token_id: int = PLACEHOLDER_TOKEN_ID_DEFAULT) -> dict:
    art = KVSkillArtifact.load(artifact_path)
    if art.meta.get("operator") and art.op_w is not None:
        return export_operator_payload(artifact_path, out_path, placeholder_token_id)
    if not art.is_hybrid or art.s0 is None or art.conv0 is None:
        raise ValueError(
            f"{artifact_path} is not a hybrid (qwen3_5) artifact with s0+conv0; "
            f"meta={art.meta.get('arch')!r}, n_s0={art.meta.get('n_s0')}"
        )
    keys, delta = _maybe_shift_keys(
        art.keys, p=art.p, logical_len=art.meta.get("logical_len"),
        base_model=art.meta.get("base_model", "Qwen/Qwen3.5-4B"))
    tensors, meta = build_payload(
        keys, art.values, art.s0, art.conv0,
        full_layers=art.meta["full_attn_layers"],
        linear_layers=art.meta["linear_layers"],
        base_model=art.meta.get("base_model", ""),
        stage=art.meta.get("stage", ""), source=artifact_path,
        placeholder_token_id=placeholder_token_id,
    )
    meta["phase_shift"] = str(delta)
    meta["orig_logical_len"] = str(art.meta.get("logical_len") or art.p)
    save_payload(tensors, meta, out_path)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifact_path", required=True,
                    help="KVSkillArtifact directory (meta.json + tensors.safetensors)")
    ap.add_argument("--out", required=True,
                    help="output payload path (.safetensors)")
    ap.add_argument("--placeholder_token_id", type=int,
                    default=PLACEHOLDER_TOKEN_ID_DEFAULT)
    a = ap.parse_args()

    meta = export_payload(a.artifact_path, a.out, a.placeholder_token_id)
    size_mb = Path(a.out).stat().st_size / 1e6
    print(f"[export_theta] wrote {a.out} ({size_mb:.1f} MB)")
    for k in ("p", "n_kv_heads", "head_dim", "placeholder_token_id",
              "full_attn_layers", "linear_layers", "base_model", "stage"):
        print(f"  {k} = {meta[k]}")


if __name__ == "__main__":
    main()
