"""CPU unit tests for the GRPO building blocks (losses + packing)."""

import torch

from kvskill.rl.losses import (
    effective_rank,
    grpo_clip_loss,
    group_advantages,
    k3_kl,
    slot_row_grad_clip_,
)
from kvskill.rl.packing import gather_response_logprobs, pack_sequences, split_by_sequence


def test_group_advantages_normalization():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    adv, keep = group_advantages(r)
    assert keep
    assert abs(adv.mean().item()) < 1e-6
    assert adv[0] > 0 > adv[1]


def test_group_advantages_degenerate_dropped():
    for v in (0.0, 1.0):
        adv, keep = group_advantages(torch.full((8,), v))
        assert not keep and adv.abs().sum() == 0


def test_clip_loss_ratio_one():
    lp = torch.log(torch.tensor([0.5, 0.25, 0.125]))
    adv = torch.tensor([1.0, -1.0, 0.5])
    w = torch.full((3,), 1 / 3)
    loss, stats = grpo_clip_loss(lp.clone(), lp.clone(), adv, w)
    torch.testing.assert_close(loss, -(adv * w).sum())
    assert abs(stats["ratio_mean"] - 1.0) < 1e-6
    assert stats["clip_frac"] == 0.0


def test_clip_loss_clips_high_ratio_positive_adv():
    old = torch.log(torch.tensor([0.1]))
    new = torch.log(torch.tensor([0.9]))
    adv = torch.tensor([1.0])
    w = torch.tensor([1.0])
    loss, stats = grpo_clip_loss(new, old, adv, w, eps_low=0.2, eps_high=0.28)
    torch.testing.assert_close(loss, torch.tensor(-1.28))
    assert stats["clip_frac"] == 1.0


def test_clip_loss_negative_adv_uses_lower_bound():
    old = torch.log(torch.tensor([0.9]))
    new = torch.log(torch.tensor([0.1]))
    adv = torch.tensor([-1.0])
    w = torch.tensor([1.0])
    loss, _ = grpo_clip_loss(new, old, adv, w)
    torch.testing.assert_close(loss, torch.tensor(0.8))


def test_k3_kl_nonnegative_zero_at_equal():
    a = torch.randn(100)
    assert torch.all(k3_kl(a, a) == 0)
    b = a + 0.1 * torch.randn(100)
    assert torch.all(k3_kl(a, b) >= 0)


def test_slot_row_grad_clip():
    p = torch.nn.Parameter(torch.zeros(1, 2, 3, 4))
    g = torch.zeros(1, 2, 3, 4)
    g[0, 0, 0] = torch.tensor([3.0, 4.0, 0.0, 0.0])
    g[0, 1, 2] = torch.tensor([0.1, 0.0, 0.0, 0.0])
    p.grad = g.clone()
    max_seen = slot_row_grad_clip_([p], max_row_norm=1.0)
    assert abs(max_seen - 5.0) < 1e-6
    torch.testing.assert_close(p.grad[0, 0, 0].norm(), torch.tensor(1.0))
    torch.testing.assert_close(p.grad[0, 1, 2], g[0, 1, 2])


def test_effective_rank_limits():
    rank1 = torch.outer(torch.randn(16), torch.randn(8))
    assert effective_rank(rank1) < 1.2
    iso = torch.eye(8)
    assert effective_rank(iso) > 7.5


def test_pack_and_gather_matches_unpacked():
    torch.manual_seed(0)
    V = 11
    prompts = [[1, 2, 3], [4, 5], [6]]
    responses = [[7, 8], [9], [10, 1, 2]]
    batch = pack_sequences(prompts, responses)
    N = sum(len(p) + len(r) for p, r in zip(prompts, responses))
    assert batch.input_ids.shape == (N,)
    assert batch.response_mask.sum().item() == sum(len(r) for r in responses)
    assert batch.position_ids[0].item() == 0 and batch.position_ids[5].item() == 0

    logits = torch.randn(1, N, V)
    flat = gather_response_logprobs(logits, batch)
    per_seq = split_by_sequence(flat, batch)

    off = 0
    for p, r, got in zip(prompts, responses, per_seq):
        L = len(p) + len(r)
        seq_logits = logits[0, off : off + L]
        ref = []
        for t in range(len(p), L):
            lp = torch.log_softmax(seq_logits[t - 1].float(), dim=-1)
            ref.append(lp[batch.input_ids[off + t]])
        torch.testing.assert_close(got, torch.stack(ref))
        off += L


def test_tis_weights_identity_at_match():
    from kvskill.rl.losses import tis_weights
    lp = torch.tensor([-1.0, -2.0, -0.5])
    w, s = tis_weights(lp, lp.clone(), cap=2.0)
    assert torch.allclose(w, torch.ones(3))
    assert s["tis_clip_frac"] == 0.0 and abs(s["tis_abs_logw_mean"]) < 1e-8


def test_tis_weights_truncates_and_downweights():
    from kvskill.rl.losses import tis_weights
    learner = torch.tensor([-1.0, -1.0, -1.0])
    behavior = torch.tensor([-3.0, -1.0, -0.2])
    w, s = tis_weights(learner, behavior, cap=2.0)
    assert w[0].item() == 2.0
    assert abs(w[1].item() - 1.0) < 1e-6
    assert w[2].item() < 1.0
    assert s["tis_clip_frac"] > 0


def test_tis_weights_detached():
    from kvskill.rl.losses import tis_weights
    lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    w, _ = tis_weights(lp, torch.tensor([-1.5, -1.5]), cap=2.0)
    assert not w.requires_grad
