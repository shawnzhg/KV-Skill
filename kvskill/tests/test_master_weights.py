"""Regression test: a small AdamW update must move an fp32 master parameter."""

import torch


def _adam_step(params, lr):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    for _ in range(50):
        for p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        opt.zero_grad(set_to_none=True)


def test_bf16_param_stagnates_at_small_lr():
    p = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16))
    _adam_step([p], lr=3e-4)
    moved = (p.detach().float() - 1.0).abs().mean().item()
    assert moved < 1e-3


def test_fp32_master_moves_at_small_lr():
    master = torch.nn.Parameter(torch.ones(64, dtype=torch.float32))
    _adam_step([master], lr=3e-4)
    moved = (master.detach() - 1.0).abs().mean().item()
    assert moved > 5e-3, f"fp32 master should move, moved={moved}"


def test_master_sync_roundtrip():
    master = torch.nn.Parameter(torch.ones(8, 4, dtype=torch.float32))
    bf16 = torch.ones(8, 4, dtype=torch.bfloat16)
    bf16_grad = torch.full((8, 4), 0.01, dtype=torch.bfloat16)
    master.grad = bf16_grad.detach().float()
    opt = torch.optim.AdamW([master], lr=1e-2, weight_decay=0.0)
    opt.step()
    with torch.no_grad():
        bf16.copy_(master)
    assert not torch.equal(bf16, torch.ones(8, 4, dtype=torch.bfloat16))
    assert (master < 1.0).all()
