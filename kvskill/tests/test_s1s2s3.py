"""Contract for S1 (solve W) / S2 (per-depth V) / S3 (per-depth gain) + T1."""

import json
import os

import pytest
import torch
import torch.nn.functional as F

os.environ.setdefault("KVSKILL_CN_NO_AUTOPATCH", "1")

from kvskill.artifact import KVSkillArtifact
from kvskill.operator import SkillBranch, SkillTheta
from kvskill.seed_init import decompose_w, solve_v, solve_w

D_M, D_S, R = 64, 16, 4
DEPTHS = [1, 3, 5, 7]
N_LAYERS = 8


def make_art(*, v_per_depth=False, gain=None, v_scale=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    v2 = torch.randn(D_S, R, generator=g) * v_scale
    cn_v = (v2.unsqueeze(0).repeat(len(DEPTHS), 1, 1).contiguous()
            if v_per_depth else v2)
    meta = dict(
        arch="test", base_model="test/model", position_mode="contiguous",
        logical_len=0, stage="test", is_kvskill=True, full_attn_layers=[0, 1],
        linear_layers=[], cn_depths=list(DEPTHS), cn_rhos=[.25, .5, .75, 1.],
        cn_ds=D_S, cn_r=R, cn_dm=D_M, cn_nlayers=N_LAYERS, cn_seed=seed,
        cn_bl_init=0.0, cn_s0_shape=[], cn_conv0_shape=[],
    )
    if v_per_depth:
        meta["cn_v_per_depth"] = True


    kv = [torch.zeros(2, 0, 8) for _ in range(2)]
    return KVSkillArtifact(
        keys=list(kv), values=list(kv),
        cn_a=torch.randn(D_S, D_M, generator=g) / D_M ** 0.5,
        cn_b=torch.randn(D_M, D_S, generator=g) / D_S ** 0.5,
        cn_k=torch.randn(D_S, R, generator=g),
        cn_v=cn_v,
        cn_w=torch.randn(D_M, generator=g) * 0.1,
        cn_bl=torch.tensor([0.1, -0.2, 0.3, -0.4]),
        cn_gl=(None if gain is None else torch.tensor(gain, dtype=torch.float32)),
        meta=meta,
    )


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, h):
        return h


def _fake_flex():
    class Stack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(_Layer() for _ in range(N_LAYERS))

    class Flex:
        def __init__(self):
            self.text_model = Stack()
            self.model = self.text_model
            self.device = "cpu"
            self.dtype = torch.float32

    return Flex()


def hook_delta(art, h, *, expand_v=False, gain_flag=False):
    flex = _fake_flex()
    theta = SkillTheta(art, device="cpu", compute_dtype=torch.float32,
                           expand_v_per_depth=expand_v, gain=gain_flag)
    branch = SkillBranch(flex, DEPTHS)
    branch.bind(theta)
    try:
        return {d: (flex.text_model.layers[d](h) - h).clone() for d in DEPTHS}
    finally:
        branch.remove()


def test_per_depth_v_at_zero_is_still_an_exact_noop():
    art = make_art(v_per_depth=True, v_scale=0.0)
    art.validate()
    h = torch.randn(2, 5, D_M)
    for d, dl in hook_delta(art, h).items():
        assert torch.equal(dl, torch.zeros_like(dl)), f"depth {d} is not a no-op"


def test_per_depth_v_expansion_is_bitwise_the_shared_branch():
    shared = make_art(v_per_depth=False, v_scale=0.3, seed=1)
    h = torch.randn(2, 6, D_M)
    a = hook_delta(shared, h)
    b = hook_delta(shared, h, expand_v=True)
    for d in DEPTHS:
        assert torch.equal(a[d], b[d]), f"depth {d} drifted under expansion"


def test_per_depth_v_actually_differs_per_depth():
    art = make_art(v_per_depth=True, v_scale=0.3, seed=2)
    art.cn_v = art.cn_v.clone()
    art.cn_v[2].zero_()
    h = torch.randn(1, 4, D_M)
    d = hook_delta(art, h)
    assert torch.equal(d[DEPTHS[2]], torch.zeros_like(d[DEPTHS[2]]))
    for i in (0, 1, 3):
        assert d[DEPTHS[i]].abs().max() > 0, f"depth index {i} lost its V"


def test_theta_roundtrips_per_depth_v_through_the_artifact():
    art = make_art(v_per_depth=True, v_scale=0.2, seed=3)
    theta = SkillTheta(art, device="cpu", compute_dtype=torch.float32)
    assert theta.v_per_depth and theta.V.shape == (len(DEPTHS), D_S, R)
    out = theta.to_artifact(stage="t")
    assert out.meta["cn_v_per_depth"] is True
    assert torch.equal(out.cn_v, art.cn_v)


def test_absent_gain_leaves_the_expression_alone():
    art = make_art(v_scale=0.3, seed=4)
    theta = SkillTheta(art, device="cpu", compute_dtype=torch.float32)
    assert theta.gl is None
    assert len(theta.all_params()) == 6
    assert theta.to_artifact(stage="t").cn_gl is None


def test_zero_gain_is_bitwise_the_no_gain_branch():
    art = make_art(v_scale=0.3, seed=5)
    h = torch.randn(3, 7, D_M)
    off = hook_delta(art, h)
    on = hook_delta(art, h, gain_flag=True)
    for d in DEPTHS:
        assert torch.equal(off[d], on[d]), f"depth {d} moved when gain was enabled"


def test_gain_scales_exactly_and_only_its_own_depth():
    import math
    art = make_art(v_scale=0.3, seed=6,
                   gain=[0.0, math.log(2.0), 0.0, math.log(0.5)])
    base = make_art(v_scale=0.3, seed=6)
    h = torch.randn(2, 5, D_M)
    d0, d1 = hook_delta(base, h), hook_delta(art, h)
    for i, factor in enumerate([1.0, 2.0, 1.0, 0.5]):
        got, want = d1[DEPTHS[i]], d0[DEPTHS[i]] * factor
        assert (got - want).abs().max() < 1e-6, (i, factor)


def test_gain_joins_the_calibration_lr_group_not_the_main_one():
    art = make_art(v_scale=0.1, seed=7, gain=[0.0] * 4)
    theta = SkillTheta(art, device="cpu", compute_dtype=torch.float32)
    theta.gb_lr = 1e-3
    groups = theta.param_groups(1e-4, 1.0, 1.0)
    cal = [g for g in groups if g["lr"] == 1e-3][0]
    assert any(t is theta.gl for t in cal["params"])
    main = [g for g in groups if g["lr"] == 1e-4][0]
    assert not any(t is theta.gl for t in main["params"])
    assert any(t is theta.gl for t in theta.trainable_params())


def test_gain_is_freezable_and_frozen_gain_leaves_the_optimizer():
    art = make_art(v_scale=0.1, seed=8, gain=[0.0] * 4)
    theta = SkillTheta(art, device="cpu", compute_dtype=torch.float32)
    theta.freeze_names_("g")
    assert not any(t is theta.gl for t in theta.trainable_params())
    assert any(t is theta.gl for t in theta.all_params())


def _synth(n=400, d_m=D_M, r=R, seed=0):
    torch.manual_seed(seed)
    c = torch.randn(n, r).double()
    y = torch.randn(n, d_m).double()
    return c, y, (c.T @ c), (y.T @ c), float(y.pow(2).sum())


def test_solve_w_is_the_least_squares_optimum():
    c, y, C, Yc, ysq = _synth(seed=11)
    W, rel, sq = solve_w(C, Yc, ysq, ridge=1e-12)
    ref = torch.linalg.lstsq(c, y).solution.T
    assert (W - ref).abs().max() < 1e-8, (W - ref).abs().max()
    resid = float((y - c @ W.T).pow(2).sum())
    assert abs(sq - resid) / resid < 1e-8
    assert abs(rel - (resid / ysq) ** 0.5) < 1e-12


def test_solve_w_explains_at_least_as_much_as_solve_v():
    c, y, C, Yc, ysq = _synth(n=600, seed=12)

    class Art:
        cn_b = torch.randn(D_M, D_S) / D_S ** 0.5
        cn_a = torch.randn(D_S, D_M) / D_M ** 0.5

    _, rel_v, _ = solve_v(Art, C, Yc, ysq, ridge=1e-12)
    _, rel_w, _ = solve_w(C, Yc, ysq, ridge=1e-12)
    assert rel_w <= rel_v + 1e-12, (rel_w, rel_v)
    e_v, e_w = 1 - rel_v ** 2, 1 - rel_w ** 2
    assert 0.2 < (e_v / e_w) / (D_S / D_M) < 5.0, (e_v, e_w)


def test_decompose_w_is_exact_and_preserves_the_write_norm():
    torch.manual_seed(13)
    B0 = torch.randn(D_M, D_S) / D_S ** 0.5
    Ws = [torch.randn(D_M, R).double() for _ in DEPTHS]
    B, Vs, info = decompose_w(Ws, B0)
    assert B.shape == (D_M, D_S) and len(Vs) == len(DEPTHS)
    for V, W in zip(Vs, Ws):
        assert V.shape == (D_S, R)
        err = (B.double() @ V.double() - W).norm() / W.norm()
        assert err < 1e-6, err
    assert abs(info["b_fro_after"] - info["b_fro_before"]) < 1e-6
    assert info["q_orth_err"] < 1e-8
    assert info["keep"] == len(DEPTHS) * R


def test_decompose_w_keeps_random_directions_for_rl():
    torch.manual_seed(14)
    B0 = torch.randn(D_M, D_S) / D_S ** 0.5
    W = torch.randn(D_M, 2).double()
    B, Vs, info = decompose_w([W], B0)
    assert info["keep"] == 2
    Q = B.double() / info["scale"]
    proj = Q[:, 2:].T @ (B0.double() - Q[:, :2] @ (Q[:, :2].T @ B0.double()))
    assert proj.abs().max() > 1e-6
    assert info["q_orth_err"] < 1e-9
    assert (Q.T @ Q - torch.eye(D_S, dtype=torch.float64)).abs().max() < 1e-6


def test_decompose_w_refuses_when_the_span_exceeds_d_s():
    torch.manual_seed(15)
    B0 = torch.randn(D_M, D_S) / D_S ** 0.5
    Ws = [torch.randn(D_M, D_S).double() for _ in range(3)]
    with pytest.raises(ValueError, match="span"):
        decompose_w(Ws, B0)


def test_solve_w_plus_decompose_reproduces_the_reported_residual():
    c, y, C, Yc, ysq = _synth(n=500, seed=16)
    B0 = torch.randn(D_M, D_S) / D_S ** 0.5
    W, rel, sq = solve_w(C, Yc, ysq, ridge=1e-12)
    B, (V,), _ = decompose_w([W], B0)
    got = float((y - c @ (B.double() @ V.double()).T).pow(2).sum())
    assert abs(got - sq) / max(sq, 1e-30) < 1e-8


def test_artifact_roundtrip_per_depth_v_and_gain(tmp_path):
    art = make_art(v_per_depth=True, v_scale=0.2, gain=[0.1, 0.2, 0.3, 0.4], seed=17)
    art.validate()
    p = tmp_path / "a"
    art.save(p)
    back = KVSkillArtifact.load(p)
    assert torch.equal(back.cn_v, art.cn_v) and back.cn_v.dim() == 3
    assert torch.equal(back.cn_gl, art.cn_gl)
    assert back.meta["cn_v_per_depth"] is True

    json.loads((p / "meta.json").read_text(),
               parse_constant=lambda s: (_ for _ in ()).throw(
                   ValueError(f"non-JSON constant {s}")))
    shared = make_art(v_scale=0.2, seed=17)
    assert (art.num_params() - shared.num_params()
            == (len(DEPTHS) - 1) * D_S * R + len(DEPTHS))


def test_validate_rejects_a_lying_per_depth_flag():
    art = make_art(v_per_depth=True, v_scale=0.1, seed=18)
    art.meta.pop("cn_v_per_depth")
    with pytest.raises(ValueError, match="cn_v_per_depth"):
        art.validate()
    art2 = make_art(v_scale=0.1, seed=18)
    art2.meta["cn_v_per_depth"] = True
    with pytest.raises(ValueError, match="cn_v_per_depth"):
        art2.validate()


def test_validate_rejects_wrong_depth_count_and_bad_gain():
    art = make_art(v_per_depth=True, v_scale=0.1, seed=19)
    art.cn_v = art.cn_v[:3].contiguous()
    with pytest.raises(ValueError, match="n_depths"):
        art.validate()
    art2 = make_art(v_scale=0.1, gain=[0.0, 0.0], seed=19)
    with pytest.raises(ValueError, match="cn_gl"):
        art2.validate()


def _stage_into_fake_engine(art, tmp_path):
    from kvskill import vllm_patch as vp
    from kvskill.export import export_from_artifact

    p = tmp_path / "art"
    art.save(p)
    payload = str(tmp_path / "payload.safetensors")
    export_from_artifact(str(p), payload)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, h):
            return h

    class Stack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(Layer() for _ in range(N_LAYERS))

    vp._LAYERS.clear()
    vp._STAGED_PATH = None
    model = Stack()
    vp._register(model, D_S, D_M, R, N_LAYERS, torch.float32)
    assert vp.stage_payload(payload, force=True) > 0
    return model


def test_vllm_branch_matches_the_hf_hook_with_per_depth_v_and_gain(tmp_path):
    import math
    art = make_art(v_per_depth=True, v_scale=0.3, seed=20,
                   gain=[0.0, math.log(1.7), math.log(0.6), 0.25])
    h = torch.randn(2, 5, D_M)
    ref = hook_delta(art, h)
    model = _stage_into_fake_engine(art, tmp_path)
    for d in DEPTHS:
        got = model.layers[d](h) - h
        assert torch.equal(got, ref[d]), (d, (got - ref[d]).abs().max())
    for d in set(range(N_LAYERS)) - set(DEPTHS):
        assert torch.equal(model.layers[d](h), h)


def test_vllm_gamma_defaults_to_one_for_a_payload_without_cn_gl(tmp_path):
    from kvskill import vllm_patch as vp
    art = make_art(v_scale=0.3, seed=21)
    assert art.cn_gl is None
    h = torch.randn(1, 4, D_M)
    ref = hook_delta(art, h)
    model = _stage_into_fake_engine(art, tmp_path)
    for d in DEPTHS:
        assert float(getattr(model.layers[d], vp._GAMMA)) == 1.0
        assert torch.equal(model.layers[d](h) - h, ref[d])


def test_export_header_flags_the_new_shapes(tmp_path):
    from safetensors import safe_open

    from kvskill.export import export_from_artifact
    for vpd, gain, want_v, want_g in ((False, None, "0", "0"),
                                      (True, [0.0] * 4, "1", "1")):
        art = make_art(v_per_depth=vpd, gain=gain, v_scale=0.1, seed=22)
        d = tmp_path / f"a{int(vpd)}"
        art.save(d)
        out = str(tmp_path / f"p{int(vpd)}.safetensors")
        export_from_artifact(str(d), out)
        with safe_open(out, framework="pt", device="cpu") as f:
            m = f.metadata()
            assert m["cn_v_per_depth"] == want_v and m["cn_gain"] == want_g
            assert ("cn_gl" in f.keys()) == (gain is not None)


def test_grpo_exposes_ref_artifact_and_defaults_to_the_start():
    import dataclasses

    from kvskill.grpo import SkillConfig
    f = {x.name: x for x in dataclasses.fields(SkillConfig)}
    assert "ref_artifact" in f and f["ref_artifact"].default == ""


    assert type(f["ref_artifact"].default) is str


def test_seed_init_refuses_the_new_knobs_in_derive_mode():
    from kvskill.seed_init import build_seeded
    with pytest.raises(ValueError, match="mode fit"):
        build_seeded("x", "y", "z", mode="derive", solve="w")
    with pytest.raises(ValueError, match="mode fit"):
        build_seeded("x", "y", "z", mode="derive", v_per_depth=True)
    with pytest.raises(ValueError, match="solve"):
        build_seeded("x", "y", "z", mode="fit", solve="q")
