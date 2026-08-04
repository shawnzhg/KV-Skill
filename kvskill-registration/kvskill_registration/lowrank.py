"""Rank-r truncation of a derived KV-Skill operator, plus rank-matched controls."""

from __future__ import annotations

import torch

from kvskill_registration.skill import KVSkill

MODES = ("trunc", "sham", "energy", "proj", "slots", "randsub", "mean")


def _tied(skill: KVSkill) -> None:
    for li in skill.layers:
        if not torch.equal(skill.K[li], skill.V[li]):
            raise ValueError(
                f"lowrank expects the DERIVED regime (K == V); layer {li} has K != V. "
                "The compact/RL lineage learns K and V separately -- its rank is a training "
                "hyperparameter, not a truncation of a derived operator.")


class SkillSVD:

    def __init__(self, skill: KVSkill):
        _tied(skill)
        self.skill = skill
        self.N = skill.rank
        self.S: dict[int, torch.Tensor] = {}
        self.Vh: dict[int, torch.Tensor] = {}
        self.H: dict[int, torch.Tensor] = {}
        for li in skill.layers:
            H = skill.K[li].detach().to("cpu", torch.float64)
            _, S, Vh = torch.linalg.svd(H, full_matrices=False)
            self.H[li], self.S[li], self.Vh[li] = H, S, Vh


    def energy(self, r: int) -> dict[str, float]:
        eH, eM = [], []
        for li in self.skill.layers:
            s2 = self.S[li] ** 2
            s4 = s2 ** 2
            eH.append(float(s2[:r].sum() / s2.sum()))
            eM.append(float(s4[:r].sum() / s4.sum()))
        return {"energy_H": sum(eH) / len(eH), "energy_M": sum(eM) / len(eM)}

    def rel_error(self, r: int) -> float:
        out = []
        for li in self.skill.layers:
            s4 = (self.S[li] ** 2) ** 2
            out.append(float((s4[r:].sum() / s4.sum()).sqrt()))
        return sum(out) / len(out)


    def truncate(self, r: int, mode: str = "trunc", seed: int = 0) -> KVSkill:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        N = self.N
        r_eff = min(int(r), N)
        if r_eff < 1:
            raise ValueError(f"rank must be >= 1, got {r}")
        c = (r_eff / N) ** 0.25
        K: dict[int, torch.Tensor] = {}
        for li in self.skill.layers:
            S, Vh, H = self.S[li], self.Vh[li], self.H[li]
            if mode == "sham":
                F = (N / r_eff) ** 0.25 * H
            elif mode == "slots":
                idx = torch.linspace(0, N - 1, r_eff).long()
                F = c * H[idx]
            elif mode == "randsub":
                g = torch.Generator().manual_seed(seed * 1000 + li)
                A = torch.randn(Vh.shape[1], r_eff, generator=g, dtype=torch.float64)
                Q, R = torch.linalg.qr(A)
                Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
                F = c * (S[:r_eff, None] * Q.T)
            elif mode == "mean":
                v = H.mean(0)
                v = v / (v.norm() + 1e-12)
                F = c * (S[0] * v).unsqueeze(0)
            elif mode == "proj":
                F = c * Vh[:r_eff]
            else:
                F = c * (S[:r_eff, None] * Vh[:r_eff])
                if mode == "energy":
                    s4 = (S ** 2) ** 2
                    lam = float((s4.sum() / s4[:r_eff].sum()).sqrt())
                    F = F * (lam ** 0.5)
            K[li] = F.to(self.skill.K[li].dtype)
        meta = dict(self.skill.meta)
        meta.update({"num_tokens": N, "src_rank": N, "rank": r_eff, "rank_req": int(r),
                     "trunc_mode": mode, "scale_c": c, **self.energy(r_eff),
                     "rel_error_M": self.rel_error(r_eff)})
        return KVSkill(K=K, V={li: t.clone() for li, t in K.items()}, d_s=self.skill.d_s,
                       text=self.skill.text, model_name=self.skill.model_name, meta=meta)


def truncate_skill(skill: KVSkill, r: int, mode: str = "trunc", seed: int = 0) -> KVSkill:
    return SkillSVD(skill).truncate(r, mode, seed)


def spectrum(skill: KVSkill) -> dict[int, torch.Tensor]:
    return {li: s for li, s in SkillSVD(skill).S.items()}


def storage_bytes(r: int, n_layers: int = 4, d_s: int = 2560, dtype_bytes: int = 4,
                  tied: bool = False) -> int:
    return (1 if tied else 2) * n_layers * r * d_s * dtype_bytes
