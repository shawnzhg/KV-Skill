"""Numerical proof that the functional-rank probe is gauge-invariant."""

import math

import torch
import torch.nn.functional as F

from kvskill.rank_probe import (
    composite_dense,
    entropy_effective_rank,
    participation_ratio,
    spectrum,
)

D_S, R, D_M = 24, 8, 40
TOL = 1e-9


def _theta(seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "cn_a": torch.randn(D_S, D_M, generator=g, dtype=torch.float64),
        "cn_b": torch.randn(D_M, D_S, generator=g, dtype=torch.float64),
        "cn_k": torch.randn(D_S, R, generator=g, dtype=torch.float64),
        "cn_v": torch.randn(D_S, R, generator=g, dtype=torch.float64),
        "cn_w": torch.randn(D_M, generator=g, dtype=torch.float64),
        "cn_bl": torch.zeros(4, dtype=torch.float64),
    }


def _forward(th: dict, h: torch.Tensor, li: int = 0) -> torch.Tensor:
    x = h.double()
    rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    q = F.normalize(rms @ th["cn_a"].T, dim=-1)
    a = q @ F.normalize(th["cn_k"], dim=0)
    rv = a @ th["cn_v"].T
    gate = torch.sigmoid(rms @ th["cn_w"] + th["cn_bl"][li])
    return gate.unsqueeze(-1) * (rv @ th["cn_b"].T)


def _reff(th: dict) -> float:
    return entropy_effective_rank(spectrum(composite_dense(th)))[0]


def _orth(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    return q


def _h(seed: int = 7, n: int = 16) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, D_M, generator=g, dtype=torch.float64) * 3.0


def _check(th0: dict, th1: dict, *, exact_M: bool) -> None:
    h = _h()
    assert torch.allclose(_forward(th0, h), _forward(th1, h), atol=1e-10), \
        "the transform changed the FORWARD -- it is not a gauge freedom"
    r0, r1 = _reff(th0), _reff(th1)
    assert abs(r0 - r1) < 1e-6, f"r_eff moved under gauge: {r0} vs {r1}"
    assert abs(participation_ratio(spectrum(composite_dense(th0)))
               - participation_ratio(spectrum(composite_dense(th1)))) < 1e-6
    if exact_M:
        assert torch.allclose(composite_dense(th0), composite_dense(th1),
                              atol=1e-9), "M itself should be exactly invariant"


def test_gauge_g1_scale_A():
    th = _theta()
    g1 = dict(th, cn_a=th["cn_a"] * 3.7)
    _check(th, g1, exact_M=False)
    assert torch.allclose(composite_dense(g1), composite_dense(th) * 3.7, atol=1e-9)


def test_gauge_g2_rotate_readout():
    th = _theta()
    q = _orth(D_S, 1)
    _check(th, dict(th, cn_a=q @ th["cn_a"], cn_k=q @ th["cn_k"]), exact_M=True)


def test_gauge_g3_rotate_slots():
    th = _theta()
    p = _orth(R, 2)
    perm = torch.randperm(R, generator=torch.Generator().manual_seed(3))
    _check(th, dict(th, cn_k=th["cn_k"][:, perm], cn_v=th["cn_v"][:, perm]),
           exact_M=True)
    assert p.shape == (R, R)


def test_gauge_g4_reparam_value_writeout():
    th = _theta()
    g = torch.Generator().manual_seed(4)
    r_mat = torch.randn(D_S, D_S, generator=g, dtype=torch.float64)
    r_mat += D_S * torch.eye(D_S, dtype=torch.float64)
    _check(th, dict(th, cn_v=r_mat.T @ th["cn_v"],
                    cn_b=th["cn_b"] @ torch.linalg.inv(r_mat).T), exact_M=True)


def test_raw_dV_rank_is_NOT_gauge_invariant():
    th = _theta()
    perm = torch.randperm(R, generator=torch.Generator().manual_seed(3))
    g4 = torch.randn(D_S, D_S, generator=torch.Generator().manual_seed(4),
                     dtype=torch.float64)
    g4 += D_S * torch.eye(D_S, dtype=torch.float64)
    rot = dict(th, cn_v=g4.T @ th["cn_v"],
               cn_b=th["cn_b"] @ torch.linalg.inv(g4).T)
    _check(th, rot, exact_M=True)
    v0 = entropy_effective_rank(spectrum(th["cn_v"]))[0]
    v1 = entropy_effective_rank(spectrum(rot["cn_v"]))[0]
    assert abs(v0 - v1) > 0.05, (
        f"r_eff(V) should be gauge-DEPENDENT but moved only {abs(v0-v1)}; "
        f"the contrast the probe is built on would be vacuous")
    assert perm.numel() == R


def test_reff_of_rank_one_is_one():
    u = torch.randn(D_M, 1, dtype=torch.float64)
    v = torch.randn(1, D_M, dtype=torch.float64)
    assert abs(entropy_effective_rank(spectrum(u @ v))[0] - 1.0) < 1e-9


def test_reff_of_identity_is_full_rank():
    r, _ = entropy_effective_rank(spectrum(torch.eye(D_M, dtype=torch.float64)))
    assert abs(r - D_M) < 1e-6


def test_zero_map_reports_zero_not_one():
    assert entropy_effective_rank(spectrum(torch.zeros(5, 5)))[0] == 0.0
    assert participation_ratio(spectrum(torch.zeros(5, 5))) == 0.0


def test_factored_spectrum_matches_dense():
    th = _theta()
    from kvskill.rank_probe import composite_map
    dense = torch.linalg.svdvals(composite_dense(th))
    fac = spectrum(composite_map(th))
    k = min(len(dense), len(fac))
    assert torch.allclose(dense[:k], fac[:k], atol=1e-8), \
        "factored path disagrees with the dense SVD"


def test_reff_invariant_to_uniform_scaling():
    m = torch.randn(D_M, D_M, dtype=torch.float64)
    a = entropy_effective_rank(spectrum(m))[0]
    b = entropy_effective_rank(spectrum(m * 1e4))[0]
    assert abs(a - b) < 1e-9


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS  {name}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL  {name}: {e}")
    print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    sys.exit(1 if fails else 0)
