"""Resolves the GRPO KL reference policy independently from the training."""

from __future__ import annotations

from kvskill.artifact import KVSkillArtifact


def resolve_ref_artifact(art0: KVSkillArtifact, ref_path: str, model_name: str,
                         *, start_path: str = "") -> KVSkillArtifact:
    if not ref_path:
        return art0
    ref_art = KVSkillArtifact.load(ref_path)
    assert ref_art.meta.get("is_kvskill"), \
        f"--ref_artifact {ref_path} is not a KV-Skill artifact"
    assert ref_art.meta.get("base_model") == model_name, (
        f"--ref_artifact base_model {ref_art.meta.get('base_model')!r} != "
        f"--model_name {model_name!r}")

    assert list(ref_art.meta["cn_depths"]) == list(art0.meta["cn_depths"]), (
        f"--ref_artifact depths {ref_art.meta['cn_depths']} != start "
        f"{art0.meta['cn_depths']}")
    assert (int(ref_art.meta["cn_ds"]), int(ref_art.meta["cn_r"])) == \
           (int(art0.meta["cn_ds"]), int(art0.meta["cn_r"])), \
        "--ref_artifact (d_s, r) must match the starting artifact"
    print(f"[KV-Skill] KL ANCHOR SPLIT FROM THE START (T1): "
          f"start={start_path} ‖V‖={float(art0.cn_v.norm()):.4f} | "
          f"ref={ref_path} ‖V‖={float(ref_art.cn_v.norm()):.4f}. "
          f"beta_kl now bounds the distance to the REFERENCE, not to the start.",
          flush=True)
    return ref_art
