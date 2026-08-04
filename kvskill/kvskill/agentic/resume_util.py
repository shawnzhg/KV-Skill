"""Crash-safe (atomic-write) checkpointing of trainable tensors, optimizer."""
from __future__ import annotations

import os
import random
from pathlib import Path

import torch

CKPT_NAME = "resume_ckpt.pt"


def save_resume(out_dir, *, step: int, opt, best_val: float, rng) -> None:
    params = [p.detach().cpu().clone() for g in opt.param_groups for p in g["params"]]
    payload = {
        "step": int(step),
        "best_val": float(best_val),
        "params": params,
        "opt": opt.state_dict(),
        "py_rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    out = Path(out_dir)
    tmp = out / (CKPT_NAME + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out / CKPT_NAME)


def load_resume(out_dir, *, opt, theta, rng):
    path = Path(out_dir) / CKPT_NAME
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    flat = [p for g in opt.param_groups for p in g["params"]]
    saved = payload["params"]
    if len(flat) != len(saved):
        raise RuntimeError(
            f"resume param count mismatch: optimizer has {len(flat)}, "
            f"checkpoint has {len(saved)} — config/artifact changed since the run started")
    with torch.no_grad():
        for p, s in zip(flat, saved):
            if p.shape != s.shape:
                raise RuntimeError(
                    f"resume param shape mismatch: {tuple(p.shape)} vs {tuple(s.shape)}")
            p.copy_(s.to(device=p.device, dtype=p.dtype))
    opt.load_state_dict(payload["opt"])
    theta.sync_mirror_from_master()
    rng.setstate(payload["py_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if payload.get("cuda_rng") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        except Exception:
            pass
    return payload["step"], payload["best_val"]
