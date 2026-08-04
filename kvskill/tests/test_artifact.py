"""Tests for KVSkillArtifact save/load round-trip and the deterministic split helper."""

import torch
import pytest

from kvskill.artifact import KVSkillArtifact
from kvskill.data.splits import split_indices


def _mk_art(L=3, H=2, p=5, d=8, beta=False):
    return KVSkillArtifact.from_layer_kv(
        keys=[torch.randn(H, p, d) for _ in range(L)],
        values=[torch.randn(H, p, d) for _ in range(L)],
        base_model="test/tiny",
        position_mode="orig_phase",
        logical_len=17,
    ) if not beta else KVSkillArtifact(
        keys=[torch.randn(H, p, d) for _ in range(L)],
        values=[torch.randn(H, p, d) for _ in range(L)],
        beta=[torch.randn(H, p) for _ in range(L)],
        meta=dict(base_model="test/tiny", position_mode="orig_phase", logical_len=17),
    )


def test_roundtrip(tmp_path):
    art = _mk_art()
    art.save(tmp_path / "a")
    back = KVSkillArtifact.load(tmp_path / "a")
    assert back.n_layers == art.n_layers and back.p == art.p
    for k1, k2 in zip(art.keys, back.keys):
        torch.testing.assert_close(k1, k2)
    for v1, v2 in zip(art.values, back.values):
        torch.testing.assert_close(v1, v2)
    assert back.meta["base_model"] == "test/tiny"
    assert back.meta["logical_len"] == 17


def test_roundtrip_beta(tmp_path):
    art = _mk_art(beta=True)
    art.save(tmp_path / "b")
    back = KVSkillArtifact.load(tmp_path / "b")
    assert back.beta is not None and len(back.beta) == art.n_layers
    for b1, b2 in zip(art.beta, back.beta):
        torch.testing.assert_close(b1, b2)


def test_batch_dim_squeeze():
    L, H, p, d = 2, 2, 4, 8
    art = KVSkillArtifact.from_layer_kv(
        keys=[torch.randn(1, H, p, d) for _ in range(L)],
        values=[torch.randn(1, H, p, d) for _ in range(L)],
        base_model="t", position_mode="contiguous", logical_len=4,
    )
    assert art.keys[0].shape == (H, p, d)
    assert art.num_params() == 2 * L * H * p * d


def test_validate_rejects_bad_position_mode():
    art = _mk_art()
    art.meta["position_mode"] = "whatever"
    with pytest.raises(ValueError):
        art.validate()


def test_split_protocol_deterministic():
    s1 = split_indices(1000)
    s2 = split_indices(1000)
    assert s1 == s2
    assert len(s1["train"]) == 200 and len(s1["val"]) == 100 and len(s1["test"]) == 700
    all_idx = sorted(s1["train"] + s1["val"] + s1["test"])
    assert all_idx == list(range(1000))
    assert s1["train"][:5] == split_indices(1000)["train"][:5]
