"""Tests for kvskill_registration.lowrank (no GPU/model needed)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvskill_registration.lowrank import MODES, SkillSVD, storage_bytes, truncate_skill
from kvskill_registration.skill import KVSkill

LAYERS = [9, 18, 27, 35]
N, D = 64, 128
RANKS = (1, 2, 4, 8, 16, 32, 64)


def make_skill(n=N, d=D, seed=0):
    g = torch.Generator().manual_seed(seed)
    K, V = {}, {}
    for li in LAYERS:
        h = torch.randn(n, d, generator=g)
        h = h / h.norm(dim=-1, keepdim=True)
        K[li], V[li] = h.clone(), h.clone()
    return KVSkill(K=K, V=V, d_s=d, text="unit-test skill", model_name="test",
                   meta={"num_tokens": n})


def composed(skill, li):
    K, V = skill.K[li].double(), skill.V[li].double()
    return (V.T @ K) / (K.shape[0] ** 0.5)


FP32_TOL = 1e-5


def test_c1_scale_identity():
    for r in RANKS:
        c = (r / N) ** 0.25
        assert abs(c ** 2 / r ** 0.5 - 1.0 / N ** 0.5) < 1e-12, r


def test_c2_full_rank_reconstruction():
    s = make_skill()
    t = truncate_skill(s, N)
    assert t.rank == N
    assert abs(t.meta["scale_c"] - 1.0) < 1e-12
    for li in LAYERS:
        a, b = composed(s, li), composed(t, li)
        rel = float((a - b).norm() / a.norm())
        assert rel < 1e-6, f"layer {li}: rel={rel:.2e}"


def test_c2_holds_when_rank_is_clipped():
    s = make_skill()
    t = truncate_skill(s, 4 * N)
    assert t.rank == N and t.meta["rank_req"] == 4 * N and t.meta["rank"] == N
    for li in LAYERS:
        assert float((composed(s, li) - composed(t, li)).norm() / composed(s, li).norm()) < 1e-6


def test_trunc_is_optimal_rank_r_approximation():
    s = make_skill()
    svd = SkillSVD(s)
    for r in (1, 4, 16, 32):
        t = svd.truncate(r)
        for li in LAYERS:
            M, Mr = composed(s, li), composed(t, li)
            assert torch.linalg.matrix_rank(Mr, tol=1e-9).item() == r

            ev = torch.linalg.eigvalsh(M).flip(0).clamp_min(0)
            assert abs(float((M - Mr).norm()) - float(ev[r:].pow(2).sum().sqrt())) < 1e-8


def test_rank_is_not_gain():
    s = make_skill()
    svd = SkillSVD(s)
    for r in (4, 16):
        tr, sh = svd.truncate(r, "trunc"), svd.truncate(r, "sham")
        assert sh.rank == N and tr.rank == r
        for li in LAYERS:
            amp = float(composed(sh, li).norm() / composed(s, li).norm())
            assert abs(amp - (N / r) ** 0.5) < FP32_TOL, (r, amp)

            assert float(composed(tr, li).norm()) <= float(composed(s, li).norm()) + 1e-9


def test_energy_mode_matches_frobenius_norm():
    s = make_skill()
    svd = SkillSVD(s)
    for r in (2, 8, 32):
        e = svd.truncate(r, "energy")
        for li in LAYERS:
            rel = float(composed(e, li).norm() / composed(s, li).norm())
            assert abs(rel - 1.0) < FP32_TOL, (r, rel)


def test_proj_mode_is_a_projector():
    s = make_skill()
    for r in (4, 16):
        p = truncate_skill(s, r, "proj")
        for li in LAYERS:
            P = composed(p, li) * (N ** 0.5)
            assert float((P @ P - P).norm()) < FP32_TOL
            assert abs(float(torch.diagonal(P).sum()) - r) < FP32_TOL


def test_slots_mode_keeps_real_unit_norm_rows():
    s = make_skill()
    t = truncate_skill(s, 8, "slots")
    for li in LAYERS:
        rows = t.K[li].double() / t.meta["scale_c"]
        assert torch.allclose(rows.norm(dim=-1), torch.ones(8, dtype=torch.float64), atol=1e-5)


def test_metadata_and_modes_roundtrip():
    s = make_skill()
    svd = SkillSVD(s)
    for mode in MODES:
        t = svd.truncate(8, mode)
        assert t.meta["trunc_mode"] == mode
        assert t.meta["src_rank"] == N and t.meta["rank"] == 8
        assert 0.0 <= t.meta["energy_M"] <= 1.0 + 1e-12
        assert t.d_s == s.d_s and t.text == s.text
        assert torch.equal(t.K[LAYERS[0]], t.V[LAYERS[0]])


def test_energy_and_error_are_consistent():
    global LAYERS
    saved = LAYERS
    try:
        LAYERS = [18]
        svd = SkillSVD(make_skill())
        for r in (1, 8, 32):
            assert abs(svd.rel_error(r) ** 2 + svd.energy(r)["energy_M"] - 1.0) < 1e-9, r
        assert svd.rel_error(N) < 1e-12
    finally:
        LAYERS = saved


def test_rejects_untied_skill():
    s = make_skill()
    s.V[LAYERS[0]] = s.V[LAYERS[0]] * 2.0
    try:
        SkillSVD(s)
    except ValueError as e:
        assert "K == V" in str(e)
    else:
        raise AssertionError("expected ValueError for an untied (compact-regime) skill")


def test_storage_bytes():

    assert storage_bytes(512, 4, 2560, 4, tied=False) == 41_943_040
    assert storage_bytes(512, 4, 2560, 2, tied=True) == 10_485_760

    assert storage_bytes(32, 1, 256, 4, tied=False) == 65_536


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fail = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:
            fail += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - fail}/{len(fns)} passed")
    sys.exit(1 if fail else 0)
