"""End-to-end CPU test of the multimodal learner path, on a random-weight."""

import json
import os
import shutil
from pathlib import Path

import pytest
import torch

pytest.importorskip("PIL", reason="needs Pillow (envs/site-docvqa)")
transformers = pytest.importorskip("transformers")


ROOT = os.environ.get("KVSKILL_ROOT",
                      str(Path(__file__).resolve().parent.parent))
SPLIT = os.path.join(ROOT, "data/docvqa/splits")
REAL = "Qwen/Qwen3.5-4B"

pytestmark = pytest.mark.skipif(
    not os.path.isdir(SPLIT),
    reason="DocVQA split not materialized (scripts/materialize_docvqa.py)")


TEXT = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=2,
            num_key_value_heads=1, head_dim=32, intermediate_size=128,
            linear_num_value_heads=2, linear_num_key_heads=1,
            linear_key_head_dim=16, linear_value_head_dim=16,
            linear_conv_kernel_dim=4, full_attention_interval=2)
VISION = dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2,
              out_hidden_size=64)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from huggingface_hub import snapshot_download

    try:
        src = snapshot_download(REAL, allow_patterns=["*.json", "*.jinja", "*.txt"])
    except Exception as e:
        pytest.skip(f"no local {REAL} config/tokenizer: {e}")

    cfg = transformers.AutoConfig.from_pretrained(REAL)
    for k, v in TEXT.items():
        setattr(cfg.text_config, k, v)
    for k, v in VISION.items():
        setattr(cfg.vision_config, k, v)

    cfg.text_config.layer_types = ["linear_attention", "full_attention"] * 2
    cfg.tie_word_embeddings = True

    out = tmp_path_factory.mktemp("tiny_vl")
    torch.manual_seed(0)
    model = transformers.AutoModelForImageTextToText.from_config(cfg)
    model.save_pretrained(out)
    for name in os.listdir(src):
        if name == "config.json" or name.endswith(".safetensors"):
            continue
        if name.endswith((".json", ".jinja", ".txt")):
            shutil.copy(os.path.join(src, name), out / name)

    (out / "generation_config.json").write_text(json.dumps(
        {"eos_token_id": [cfg.text_config.eos_token_id]}))
    return str(out)


@pytest.fixture(scope="module")
def flex(tiny_model):
    from kvskill.dims import FlexAuto

    return FlexAuto(tiny_model, device="cpu", dtype=torch.float32, multimodal=True)


def _prompts(flex, n=2):
    from kvskill.mm import build_mm_prompt
    from kvskill.data import docvqa

    return [build_mm_prompt(flex, docvqa.build_messages(it))
            for it in docvqa.load_split("val")[:n]]


def test_loader_finds_the_wrapper_that_calls_the_hooked_stack(flex):
    assert flex.multimodal and flex.processor is not None
    assert flex.mm_model is not None
    assert flex.mm_model.language_model is flex.text_model
    assert len(flex.text_model.layers) == flex.dims.n_layers == TEXT["num_hidden_layers"]


def test_v_zero_is_bitwise_identity_through_the_wrapper(flex):
    from kvskill.artifact import KVSkillArtifact
    from kvskill.init_theta import build_theta
    from kvskill.mm import mm_forward, stack_mm
    from kvskill.operator import SkillBranch, SkillTheta

    import tempfile

    art_dir = tempfile.mkdtemp()
    build_theta(art_dir, model_name=flex.model_name, d_s=16, r=4, seed=0)
    theta = SkillTheta(KVSkillArtifact.load(art_dir), device="cpu",
                           compute_dtype=torch.float32)
    branch = SkillBranch(flex, theta.depths)

    ps = _prompts(flex)
    width = max(len(p) for p in ps)
    ids = torch.full((len(ps), width), flex.tokenizer.pad_token_id, dtype=torch.long)
    for i, p in enumerate(ps):
        ids[i, : len(p)] = torch.tensor(p.ids)
    mm = stack_mm(ps, width, "cpu", torch.float32)

    with torch.no_grad():
        branch.bind(None)
        off = mm_forward(flex, ids, mm)
        branch.bind(theta)
        on = mm_forward(flex, ids, mm)
    assert torch.equal(off, on), (
        f"V=0 changed the stream: max|d| = {(off - on).abs().max():.3e}")

    with torch.no_grad():
        theta.V.copy_(torch.randn_like(theta.V) * 0.5)
        branch.probe = True
        hot = mm_forward(flex, ids, mm)
        branch.probe = False
    assert not torch.equal(off, hot), "V != 0 produced no change at all"
    assert set(branch.scales) == set(theta.depths), branch.scales
    assert all(v > 0 for v in branch.scales.values()), branch.scales
    branch.remove()


def test_image_tokens_are_where_the_processor_said(flex):
    from kvskill.mm import mm_forward, stack_mm

    p = _prompts(flex, 1)[0]
    img_id = flex.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    n_img = sum(1 for t in p.ids if t == img_id)
    assert n_img > 100
    ids = torch.tensor(p.ids).unsqueeze(0)
    with torch.no_grad():
        h = mm_forward(flex, ids, stack_mm([p], len(p), "cpu", torch.float32))
    assert h.shape == (1, len(p), TEXT["hidden_size"])
    assert torch.isfinite(h).all()


def test_seed_fit_two_pass_runs_through_the_vision_tower(flex, monkeypatch):
    import torch as _t

    from kvskill import mm as mm_mod
    from kvskill.seed_init import (collect_fit_normal_eqs, derive_slots,
                                             prefill_states, solve_v)
    from kvskill.rl.tasks import get_task

    task = get_task("docvqa")
    assert getattr(task, "is_multimodal", False)
    depths = flex.dims.depths()
    d_s, r = 32, 8

    calls = {"mm": 0}
    real = mm_mod.mm_forward
    monkeypatch.setattr(mm_mod, "mm_forward",
                        lambda *a, **k: (calls.__setitem__("mm", calls["mm"] + 1),
                                         real(*a, **k))[1])

    _t.manual_seed(0)
    A = _t.randn(d_s, flex.dims.d_m) / flex.dims.d_m ** 0.5
    B = _t.randn(flex.dims.d_m, d_s) / d_s ** 0.5
    states, n_tok = prefill_states(flex, depths, "Answer from the page.\n")
    U, lam, retained, _ = derive_slots(states, A, r)
    assert n_tok > 0 and 0 < retained <= 1.0

    class Art:
        cn_a, cn_b = A, B
        cn_w = _t.zeros(flex.dims.d_m)
        cn_bl = _t.zeros(len(depths))

    C, Yc, ysq, used, rows = collect_fit_normal_eqs(
        flex, depths, task, "Answer from the page.\n", Art, U.float(),
        n_items=2, suffix_cap=16, max_teacher_prompt=20480)

    assert used >= 1 and rows == used * len(depths) * 16
    assert calls["mm"] == 2 * used, calls
    assert ysq > 0, "Delta-h is identically zero — the two passes saw the same prompt"
    V, rel, sq = solve_v(Art, C, Yc, ysq)
    assert V.shape == (d_s, r) and 0.0 < rel <= 1.0


def test_seed_derive_mode_refuses_an_image_task(tmp_path):
    import pytest

    from kvskill.seed_init import build_seeded

    with pytest.raises(ValueError, match="multimodal task"):
        build_seeded("/nonexistent", "/nonexistent", str(tmp_path / "x"),
                     mode="derive", calib_task="docvqa")
