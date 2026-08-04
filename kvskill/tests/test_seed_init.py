"""CPU smoke test for the seeded-start loader."""

import torch
import torch.nn.functional as F

from kvskill.artifact import KVSkillArtifact
from kvskill.seed_init import derive_slots, rms_norm

D_S, R = 32, 8


def test_rank_truncation_is_exact():
    torch.manual_seed(0)
    d_m, n_tok = 64, 20
    A = torch.randn(D_S, d_m) / d_m ** 0.5
    states = {i: torch.randn(n_tok, d_m) * (1.0 + i) for i in range(4)}

    U, lam, retained, spec = derive_slots(states, A, R)

    R_pool = torch.zeros(D_S, D_S, dtype=torch.float64)
    for h in states.values():
        s = F.normalize(rms_norm(h) @ A.T, dim=-1)
        R_pool += (s.T @ s).double()
    R_pool /= len(states)

    K, V = U.float(), (U * lam.unsqueeze(0)).float()
    q = F.normalize(torch.randn(7, D_S), dim=-1)
    rv_fwd = (q @ F.normalize(K, dim=0)) @ V.T

    ev, evec = torch.linalg.eigh(R_pool)
    Ur, lr = evec.flip(1)[:, :R], ev.flip(0)[:R]
    rv_ref = (q.double() @ Ur) * lr @ Ur.T

    assert (rv_fwd.double() - rv_ref).abs().max() / rv_ref.abs().max() < 1e-5
    assert (K.norm(dim=0) - 1).abs().max() < 1e-5
    assert (F.normalize(V, dim=0) * F.normalize(K, dim=0)).sum(0).abs().min() > 1 - 1e-5
    assert abs(retained - float((spec[:R] ** 2).sum() / (spec ** 2).sum())) < 1e-12
    assert 0.0 < retained <= 1.0


def test_solve_v_recovers_an_exactly_representable_target():
    from kvskill.seed_init import solve_v

    torch.manual_seed(0)
    d_m, n = 64, 500

    class Art:
        cn_b = torch.randn(d_m, D_S) / D_S ** 0.5
        cn_a = torch.randn(D_S, d_m) / d_m ** 0.5

    V_true = torch.randn(D_S, R) * 0.1
    c = torch.randn(n, R)
    y = (Art.cn_b.double() @ V_true.double() @ c.double().T).T

    C = (c.double().T @ c.double())
    Yc = (y.T @ c.double())
    ysq = float(y.pow(2).sum())
    V, rel, sq = solve_v(Art, C, Yc, ysq, ridge=1e-10)
    assert abs(sq / ysq - rel ** 2) < 1e-9
    assert rel < 1e-6, rel
    assert (V - V_true.double()).abs().max() < 1e-6

    y2 = y + 0.5 * torch.randn(n, d_m).double() * y.abs().mean()
    C2, Yc2, ysq2 = C, (y2.T @ c.double()), float(y2.pow(2).sum())
    _, rel2, _ = solve_v(Art, C2, Yc2, ysq2, ridge=1e-10)
    assert rel2 > 0.1, rel2


def test_seed_init_end_to_end(tmp_path, monkeypatch):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    import kvskill.dims as dims_mod
    from kvskill.dims import SkillDims
    from kvskill.seed_init import build_seeded

    hub = "Qwen/Qwen3.5-4B"
    cfg = AutoConfig.from_pretrained(hub)
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    text_cfg.hidden_size, text_cfg.num_hidden_layers = 128, 8
    text_cfg.intermediate_size = 256
    text_cfg.num_attention_heads, text_cfg.num_key_value_heads = 4, 2
    text_cfg.head_dim = 32
    text_cfg.layer_types = None
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).eval().requires_grad_(False)
    d = SkillDims.from_config(cfg)
    depths = d.depths()
    assert len(depths) == 4, depths

    class FakeFlex:
        def __init__(self):
            self.model = model
            self.text_model = model.model
            self.tokenizer = AutoTokenizer.from_pretrained(hub)
            self.device, self.dtype = "cpu", torch.float32
            self.dims = d

    monkeypatch.setattr(dims_mod, "FlexAuto", lambda name, **kw: FakeFlex())

    base = tmp_path / "theta0"
    KVSkillArtifact(
        keys=[torch.zeros(d.n_kv, 0, d.head_dim) for _ in d.full_attn_layers],
        values=[torch.zeros(d.n_kv, 0, d.head_dim) for _ in d.full_attn_layers],
        cn_a=torch.randn(D_S, d.d_m) / d.d_m ** 0.5,
        cn_b=torch.randn(d.d_m, D_S) / D_S ** 0.5,
        cn_k=torch.randn(D_S, R), cn_v=torch.zeros(D_S, R),
        cn_w=torch.zeros(d.d_m), cn_bl=torch.zeros(len(depths)),
        meta=dict(arch=d.model_type, base_model=hub, position_mode="contiguous",
                  logical_len=0, stage="kvskill-init", is_kvskill=True,
                  full_attn_layers=list(d.full_attn_layers),
                  linear_layers=list(d.linear_layers), cn_depths=depths,
                  cn_rhos=[0.25, 0.5, 0.75, 1.0], cn_ds=D_S, cn_r=R, cn_dm=d.d_m,
                  cn_nlayers=d.n_layers, cn_seed=0, cn_bl_init=0.0,
                  cn_s0_shape=list(d.s0_shape), cn_conv0_shape=list(d.conv0_shape),
                  cn_v_init="zero", cn_v_fro=0.0),
    ).save(str(base))

    skill = tmp_path / "initial.md"
    skill.write_text("Read the evidence before answering. Cite the page you used. "
                     "Give the final answer inside <answer> tags and nothing else.\n")

    from kvskill.operator import SkillBranch, SkillTheta
    from kvskill.seed_init import measure_inj

    def realized(art):
        flex = FakeFlex()
        branch = SkillBranch(flex, depths)
        theta = SkillTheta(art, device="cpu", compute_dtype=torch.float32)
        ids = flex.tokenizer(skill.read_text(), return_tensors="pt").input_ids
        got = measure_inj(flex, branch, theta, ids)
        branch.remove()
        return got

    b0 = KVSkillArtifact.load(str(base))
    target = 0.10

    out = tmp_path / "seeded"
    stats = build_seeded(str(base), str(skill), str(out), inj_target=target,
                         calib_task=None, n_probe=2, probe_len=64, mode="derive")
    art = KVSkillArtifact.load(str(out))
    assert art.meta["stage"] == "KV-Skill-init-seed"
    assert float(art.cn_v.norm()) > 0
    assert torch.equal(art.cn_a, b0.cn_a) and torch.equal(art.cn_b, b0.cn_b)
    assert torch.equal(art.cn_w, b0.cn_w)
    assert torch.equal(art.cn_bl, b0.cn_bl)
    assert (art.cn_k.norm(dim=0) - 1).abs().max() < 1e-5
    assert art.num_params() == b0.num_params()
    assert stats["seed_tokens"] > 0 and 0 < stats["retained_energy"] <= 1.0
    assert not stats["gate_clipped_depths"]

    got = realized(art)
    assert set(got) == set(depths)
    assert abs(max(got.values()) - target) < 0.1 * target, got
    assert max(got.values()) <= 0.30 + 1e-9
    assert got[depths[0]] > got[depths[-1]]
    for li in depths:
        assert abs(got[li] - stats["inj_final"][str(li)]) < 1e-4, li

    out_eq = tmp_path / "seeded-eq"
    st_eq = build_seeded(str(base), str(skill), str(out_eq), inj_target=target,
                         calib_task=None, n_probe=2, probe_len=64, equalize=True,
                         mode="derive")
    art_eq = KVSkillArtifact.load(str(out_eq))
    assert not st_eq["gate_clipped_depths"], st_eq["gate_g"]
    assert not torch.equal(art_eq.cn_bl, b0.cn_bl)
    got_eq = realized(art_eq)
    for li, v in got_eq.items():
        assert abs(v - target) < 0.1 * target, (li, v, target)
        assert 0.01 <= v <= 0.30, (li, v)


def _tiny_backbone(tmp_path, monkeypatch):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    import kvskill.dims as dims_mod
    from kvskill.dims import SkillDims

    hub = "Qwen/Qwen3.5-4B"
    cfg = AutoConfig.from_pretrained(hub)
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    text_cfg.hidden_size, text_cfg.num_hidden_layers = 128, 8
    text_cfg.intermediate_size = 256
    text_cfg.num_attention_heads, text_cfg.num_key_value_heads = 4, 2
    text_cfg.head_dim = 32
    text_cfg.layer_types = None
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).eval().requires_grad_(False)
    d = SkillDims.from_config(cfg)
    depths = d.depths()

    class FakeFlex:
        def __init__(self):
            self.model = model
            self.text_model = model.model
            self.tokenizer = AutoTokenizer.from_pretrained(hub)
            self.device, self.dtype = "cpu", torch.float32
            self.dims = d

    monkeypatch.setattr(dims_mod, "FlexAuto", lambda name, **kw: FakeFlex())
    base = tmp_path / "theta0"
    KVSkillArtifact(
        keys=[torch.zeros(d.n_kv, 0, d.head_dim) for _ in d.full_attn_layers],
        values=[torch.zeros(d.n_kv, 0, d.head_dim) for _ in d.full_attn_layers],
        cn_a=torch.randn(D_S, d.d_m) / d.d_m ** 0.5,
        cn_b=torch.randn(d.d_m, D_S) / D_S ** 0.5,
        cn_k=torch.randn(D_S, R), cn_v=torch.zeros(D_S, R),
        cn_w=torch.zeros(d.d_m), cn_bl=torch.zeros(len(depths)),
        meta=dict(arch=d.model_type, base_model=hub, position_mode="contiguous",
                  logical_len=0, stage="kvskill-init", is_kvskill=True,
                  full_attn_layers=list(d.full_attn_layers),
                  linear_layers=list(d.linear_layers), cn_depths=depths,
                  cn_rhos=[0.25, 0.5, 0.75, 1.0], cn_ds=D_S, cn_r=R, cn_dm=d.d_m,
                  cn_nlayers=d.n_layers, cn_seed=0, cn_bl_init=0.0,
                  cn_s0_shape=list(d.s0_shape), cn_conv0_shape=list(d.conv0_shape),
                  cn_v_init="zero", cn_v_fro=0.0),
    ).save(str(base))
    return base, depths, FakeFlex


def _register_fake_task(monkeypatch, name="faketask"):
    import kvskill.rl.tasks as tasks_mod

    class Mod:
        @staticmethod
        def build_messages(item, skill_content=""):
            sys_txt = ("You are a helpful assistant." if not skill_content
                       else "You are a helpful assistant.\n\n" + skill_content)
            return [{"role": "system", "content": sys_txt},
                    {"role": "user", "content": item["q"]}]

    class FakeTask:
        name = "faketask"
        _mod = Mod

        def __init__(self):
            self.train_items = [{"q": f"What is {i} plus {i + 1}? Answer briefly, "
                                      f"and explain the arithmetic step by step."}
                                for i in range(6)]

        def build_messages(self, item):
            return Mod.build_messages(item, skill_content="")

    monkeypatch.setitem(tasks_mod.TASKS, name, FakeTask)
    monkeypatch.setattr(tasks_mod, "get_task", lambda n, **kw: FakeTask())
    return name


def test_refine_pass_solves_the_remainder_not_the_whole_shift(tmp_path, monkeypatch):
    from kvskill.seed_init import (collect_fit_normal_eqs, derive_slots,
                                             prefill_states, solve_v)
    from kvskill.rl.tasks import get_task

    base, depths, FakeFlex = _tiny_backbone(tmp_path, monkeypatch)
    task_name = _register_fake_task(monkeypatch)
    art = KVSkillArtifact.load(str(base))
    flex = FakeFlex()
    task = get_task(task_name)
    skill_text = "Show the arithmetic. Give the final number inside <answer> tags.\n"

    states, _ = prefill_states(flex, depths, skill_text)
    U, _, _, _ = derive_slots(states, art.cn_a, R)
    K = U.float().contiguous()
    kw = dict(n_items=4, suffix_cap=32, max_teacher_prompt=8192)

    C, Yc, ysq, _, _ = collect_fit_normal_eqs(flex, depths, task, skill_text, art, K, **kw)
    V, rel, sq = solve_v(art, C, Yc, ysq)
    assert 0.0 < rel <= 1.0 and float(V.norm()) > 0

    C2, Yc2, ysq2, _, _ = collect_fit_normal_eqs(flex, depths, task, skill_text, art, K,
                                                 v_cur=V, **kw)
    dV, rel2, sq2 = solve_v(art, C2, Yc2, ysq2)
    ratio = float(dV.norm()) / max(float(V.norm()), 1e-30)
    assert ratio < 1e-3, (
        f"a pass at the optimum returned a non-trivial increment: ||dV||/||V|| = "
        f"{ratio:.3e} — the current-V term is not coming off the target")
    assert abs(ysq2 - sq) < 1e-6 * max(sq, 1.0), (ysq2, sq)


def test_seeded_meta_is_strict_json(tmp_path, monkeypatch):
    import json

    from kvskill.seed_init import build_seeded

    base, _, _ = _tiny_backbone(tmp_path, monkeypatch)
    task = _register_fake_task(monkeypatch)
    skill = tmp_path / "initial.md"
    skill.write_text("Answer briefly.\n")
    out = tmp_path / "seeded"
    build_seeded(str(base), str(skill), str(out), fit_task=task, refine=1,
                 fit_items=3, suffix_cap=32, n_probe=1, probe_len=64)

    def boom(c):
        raise AssertionError(f"meta.json contains the non-JSON constant {c}")

    json.load(open(out / "meta.json"), parse_constant=boom)


def test_fit_mode_rejects_derive_only_knobs(tmp_path, monkeypatch):
    import pytest

    from kvskill.seed_init import build_seeded

    base, _, _ = _tiny_backbone(tmp_path, monkeypatch)
    task = _register_fake_task(monkeypatch)
    skill = tmp_path / "initial.md"
    skill.write_text("Answer briefly.\n")
    with pytest.raises(ValueError, match="equalize"):
        build_seeded(str(base), str(skill), str(tmp_path / "x"), fit_task=task,
                     equalize=True, refine=1, fit_items=2, n_probe=1, probe_len=64)
    with pytest.raises(ValueError, match="fit_task"):
        build_seeded(str(base), str(skill), str(tmp_path / "y"), fit_task=None,
                     refine=1, fit_items=2, n_probe=1, probe_len=64)
    with pytest.raises(ValueError, match="refine must be 1"):
        build_seeded(str(base), str(skill), str(tmp_path / "z"), fit_task=task,
                     refine=3, fit_items=2, n_probe=1, probe_len=64)


def test_resolve_seed_covers_every_task_we_run_and_labels_the_kind():
    import pytest

    from kvskill.seed_init import SEED_SOURCES, resolve_seed

    skillopt = {t for t, (k, _) in SEED_SOURCES.items() if k == "skillopt"}
    human = {t for t, (k, _) in SEED_SOURCES.items() if k == "human"}
    assert {"searchqa", "livemath", "docvqa"} <= skillopt
    assert human == {"csqa", "openbookqa", "arc"}, human
    assert not (skillopt & human)

    p, kind = resolve_seed("searchqa", root="/ROOT")
    assert kind == "skillopt" and p.endswith("envs/searchqa/skills/initial.md")
    p, kind = resolve_seed("csqa", root="/ROOT")
    assert kind == "human" and p == "/ROOT/data/skills_mcq/csqa.md"

    with pytest.raises(KeyError, match="no known seed source"):
        resolve_seed("not_a_registered_task")

    for t, (_, rel) in SEED_SOURCES.items():
        assert not rel.startswith("/"), (t, rel)


def test_refuses_skillopt_optimized_product_as_a_seed(tmp_path, monkeypatch):
    import pytest

    from kvskill.seed_init import build_seeded

    base, _, _ = _tiny_backbone(tmp_path, monkeypatch)
    bad = tmp_path / "gpt5.5_skill.md"
    bad.write_text("their optimized skill\n")
    task = _register_fake_task(monkeypatch)
    with pytest.raises(ValueError, match="OPTIMIZED OUTPUT"):
        build_seeded(str(base), str(bad), str(tmp_path / "x"),
                     fit_task=task, refine=1, fit_items=2)
    st = build_seeded(str(base), str(bad), str(tmp_path / "prod"), fit_task=task,
                      refine=1, fit_items=3, suffix_cap=32, n_probe=1, probe_len=64,
                      allow_product=True)
    assert st["seed_skill"].endswith("gpt5.5_skill.md")
    art = KVSkillArtifact.load(str(tmp_path / "prod"))
    assert float(art.cn_v.norm()) > 0


def test_multimodal_task_loads_the_vision_tower(tmp_path, monkeypatch):
    import kvskill.dims as dims_mod
    import kvskill.rl.tasks as tasks_mod
    from kvskill.seed_init import build_seeded

    base, _, FakeFlex = _tiny_backbone(tmp_path, monkeypatch)
    seen = {}

    def spy(name, **kw):
        seen.update(kw)
        raise RuntimeError("stop after the load decision")

    monkeypatch.setattr(dims_mod, "FlexAuto", spy)

    class MMTask:
        name = "fakemm"
        is_multimodal = True
        _mod = None
        train_items: list = []

        def build_messages(self, item):
            return []

    monkeypatch.setitem(tasks_mod.TASKS, "fakemm", MMTask)
    monkeypatch.setattr(tasks_mod, "get_task", lambda n, **kw: MMTask())
    skill = tmp_path / "initial.md"
    skill.write_text("Answer from the page.\n")
    try:
        build_seeded(str(base), str(skill), str(tmp_path / "mm"), fit_task="fakemm",
                     refine=1, fit_items=1)
    except RuntimeError as e:
        assert "stop after the load decision" in str(e)
    assert seen.get("multimodal") is True, seen

    seen.clear()
    try:
        build_seeded(str(base), str(skill), str(tmp_path / "txt"),
                     fit_task=_register_fake_task(monkeypatch), refine=1, fit_items=1)
    except RuntimeError:
        pass
    assert seen.get("multimodal") is False, seen
