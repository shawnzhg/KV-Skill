"""GRPO/DAPO loss pieces as pure, unit-testable functions."""

from __future__ import annotations

import torch


def group_advantages(rewards: torch.Tensor, eps: float = 1e-4) -> tuple[torch.Tensor, bool]:
    r = rewards.float()
    std = r.std(correction=0)
    if std.item() < 1e-8:
        return torch.zeros_like(r), False
    return (r - r.mean()) / (std + eps), True


def grpo_clip_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    tok_weight: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> tuple[torch.Tensor, dict]:
    ratio = torch.exp(new_logp - old_logp)
    s1 = ratio * adv
    s2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
    per_tok = -torch.min(s1, s2)
    loss = (per_tok * tok_weight).sum()
    with torch.no_grad():
        stats = {
            "ratio_mean": ratio.mean().item(),
            "ratio_max": ratio.max().item() if ratio.numel() else 0.0,
            "clip_frac": ((s2 < s1).float() * (adv.abs() > 0).float()).mean().item(),
            "approx_kl_old": (old_logp - new_logp).mean().item(),
        }
    return loss, stats


def tis_weights(
    learner_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    cap: float = 2.0,
) -> tuple[torch.Tensor, dict]:
    log_w = (learner_logp.detach() - behavior_logp.detach()).float()
    w = log_w.exp().clamp(max=cap)
    with torch.no_grad():
        stats = {
            "tis_w_mean": w.mean().item() if w.numel() else 1.0,
            "tis_clip_frac": (log_w.exp() > cap).float().mean().item() if w.numel() else 0.0,
            "tis_abs_logw_mean": log_w.abs().mean().item() if w.numel() else 0.0,
        }
    return w, stats


def k3_kl(new_logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    d = ref_logp - new_logp
    return torch.exp(d) - d - 1.0


def resolve_kl_reference(art0, ref_artifact: str, *, start_path: str = ""):
    if not ref_artifact:
        return art0, ""
    from kvskill.artifact import KVSkillArtifact
    ref = KVSkillArtifact.load(ref_artifact)
    where = f" {start_path!r}" if start_path else ""
    for k in ("is_kvskill", "base_model", "cn_depths", "cn_ds", "cn_r"):
        if ref.meta.get(k) != art0.meta.get(k):
            raise ValueError(
                f"--ref_artifact {ref_artifact!r}: meta.{k} = {ref.meta.get(k)!r} "
                f"but --artifact_path{where} has {art0.meta.get(k)!r}. The KL "
                f"reference θ must be the SAME carrier on the SAME backbone at the "
                f"SAME injection depths — beta_kl anchors π_θ to π_ref through the "
                f"k3 estimate of their per-token log-prob difference, which means "
                f"nothing across two different (base_model, d_s, r, depths) "
                f"configurations. Build the reference with "
                f"kvskill.init_theta using the same dims as the start "
                f"artifact (typical use: THIS backbone's V=0 identity artifact).")
    for n in ("cn_a", "cn_b", "cn_k", "cn_v", "cn_w", "cn_bl"):
        a, b = getattr(art0, n, None), getattr(ref, n, None)
        if (a is None) != (b is None) or (a is not None and a.shape != b.shape):
            raise ValueError(
                f"--ref_artifact {ref_artifact!r}: tensor {n} has shape "
                f"{None if b is None else tuple(b.shape)} but --artifact_path{where} "
                f"has {None if a is None else tuple(a.shape)}. Matching meta with "
                f"mismatched tensor shapes means a different interface "
                f"parameterization (cn_per_depth / cn_depth_rank); the KL reference "
                f"must match the start's carrier exactly.")
    note = (f"KL reference = {ref_artifact} (‖V‖={float(ref.cn_v.norm()):.4f}), "
            f"start = {start_path or '--artifact_path'} "
            f"(‖V‖={float(art0.cn_v.norm()):.4f})")
    return ref, note


def slot_row_grad_clip_(params, max_row_norm: float) -> float:
    max_seen = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad
        row = g.norm(dim=-1, keepdim=True)
        max_seen = max(max_seen, row.max().item())
        scale = (max_row_norm / (row + 1e-12)).clamp(max=1.0)
        g.mul_(scale)
    return max_seen


def s0_head_grad_clip_(params, max_head_norm: float) -> float:
    max_seen = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad
        row = g.flatten(1).norm(dim=-1)
        max_seen = max(max_seen, row.max().item())
        scale = (max_head_norm / (row + 1e-12)).clamp(max=1.0)
        g.mul_(scale.view(-1, 1, 1))
    return max_seen


@torch.no_grad()
def s0_effective_rank(delta_s0: torch.Tensor) -> float:
    if delta_s0.numel() == 0:
        return 0.0
    m = delta_s0.reshape(-1, delta_s0.shape[-1])
    return effective_rank(m)


@torch.no_grad()
def effective_rank(delta: torch.Tensor) -> float:
    if delta.numel() == 0:
        return 0.0
    s = torch.linalg.svdvals(delta.float())
    p = (s * s) / (s * s).sum().clamp_min(1e-12)
    h = -(p * p.clamp_min(1e-12).log()).sum()
    return float(torch.exp(h).item())
