"""--exec_bonus shaped reward on the SpreadsheetBench GRPO trainer."""

import argparse
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

import kvskill.agentic.grpo_ssb as G
from kvskill.agentic.grpo_ssb import SSBAgenticTrainer, SSBConfig, unit_exec_ok
from kvskill.rl.losses import group_advantages

N_ITEMS = 10


def _trainer(out_dir, units, **cfg_kw):
    cfg_kw.setdefault("prompts_per_step", 3)
    cfg_kw.setdefault("group_size", 4)
    cfg_kw.setdefault("beta_kl", 0.0)
    cfg = SSBConfig(artifact_path="x", out_dir=str(out_dir), **cfg_kw)
    t = object.__new__(SSBAgenticTrainer)
    t.cfg = cfg
    t.rng = random.Random(cfg.seed)
    t.out = Path(out_dir)
    t.train_items = [{"id": f"{k:05d}"} for k in range(N_ITEMS)]
    t.curr = None
    t._collapse_stats = lambda: {}
    t._collect_train = lambda step, its: [dict(u) for u in units]
    t.learner_calls = []

    def fake_epochs(**kw):
        t.learner_calls.append(kw)
        return {}, {"kl_ref": 0.0, "kv_grad_row_max": 0.0,
                    "s0_grad_head_max": 0.0, "epochs": None}

    t._learner_epochs = fake_epochs
    return t


def _unit(eid, g, *, hard, exec_ok, turns=1, tlen=8, n_cases=1):
    ne = n_cases if exec_ok else 0
    return {"episode_id": eid, "sample_idx": g, "hard": hard,
            "soft": float(hard), "n_cases": n_cases,
            "n_pass": hard * n_cases, "n_exec_pass": ne,
            "n_turns": max(1, turns), "n_train_turns": turns,
            "code_ok": bool(exec_ok or hard),
            "fail_reason": ("" if hard else
                            ("eval-mismatch: wrong cell" if exec_ok
                             else "exec-error: Traceback")),
            "turns": [{"prompt_token_ids": list(range(tlen)),
                       "response_token_ids": list(range(100, 100 + tlen)),
                       "n_prompt": tlen, "n_resp": tlen, "fallback": False}
                      for _ in range(turns)]}


class _AdvSpy:

    def __init__(self):
        self.calls = []

    def __enter__(self):
        self._real = G.group_advantages
        def spy(r, *a, **kw):
            self.calls.append(r.detach().clone())
            return self._real(r, *a, **kw)
        G.group_advantages = spy
        return self

    def __exit__(self, *exc):
        G.group_advantages = self._real


def _oracle_old_path(units, cfg):
    rng = random.Random(cfg.seed)
    rng.sample(range(N_ITEMS), min(cfg.prompts_per_step, N_ITEMS))
    r_used = {id(u): (1.0 if rng.random() < 0.5 else 0.0) if cfg.synthetic_reward
              else float(u["soft"] if cfg.use_soft_reward else u["hard"]) for u in units}
    by_ep = {}
    for u in units:
        by_ep.setdefault(u["episode_id"], []).append(u)
    rewards, advs, kept = [], [], 0
    for ep, grp in by_ep.items():
        r = torch.tensor([r_used[id(u)] for u in grp], dtype=torch.float32)
        rewards.append(r)
        adv, keep = group_advantages(r)
        if not keep:
            continue
        kept += 1
        for j, u in enumerate(grp):
            for tr in u["turns"]:
                if tr.get("fallback") or not tr["response_token_ids"]:
                    continue
                if cfg.max_train_seq_len and (
                        tr["n_prompt"] + tr["n_resp"]) > cfg.max_train_seq_len:
                    continue
                advs.append(adv[j].item())
    return rewards, advs, kept / max(1, len(by_ep)), rng


def _mixed_units(G_sz=4):
    ex = {"A": [1, 1, 0, 0], "B": [1, 0, 0, 1], "C": [0, 0, 0, 0]}
    hd = {"A": [0, 0, 0, 0], "B": [1, 0, 0, 0], "C": [0, 0, 0, 0]}
    return [_unit(eid, g, hard=hd[eid][g], exec_ok=ex[eid][g])
            for eid in ("A", "B", "C") for g in range(G_sz)]


def test_bonus_zero_regression():
    units = _mixed_units()
    for mode_kw in ({}, {"use_soft_reward": True}, {"synthetic_reward": True}):
        with tempfile.TemporaryDirectory() as d:
            t = _trainer(d, units, **mode_kw)
            assert t.cfg.exec_bonus == 0.0
            exp_r, exp_adv, exp_gk, oracle_rng = _oracle_old_path(units, t.cfg)
            with _AdvSpy() as spy:
                s = t.train_step(1)
            assert len(spy.calls) == len(exp_r) == 3
            for got, want in zip(spy.calls, exp_r):
                assert torch.equal(got, want), (mode_kw, got, want)
            assert s["groups_kept"] == exp_gk
            if exp_adv:
                assert t.learner_calls, mode_kw
                assert t.learner_calls[0]["turns_adv"] == exp_adv
            else:
                assert not t.learner_calls
            assert t.rng.random() == oracle_rng.random(), mode_kw
            assert s["reward_mean"] == 1 / 12 and s["exec_ok_rate"] == 4 / 12
    print("  3 reward modes: rewards/keep/advantages/RNG bit-identical to the "
          "pre-flag oracle; exec_ok_rate logged")


def test_bonus_rescues_exec_mixed_all_fail_group():
    b = 0.3
    ex = {"A": [1, 1, 0, 0], "C": [0, 0, 0, 0]}
    units = [_unit(eid, g, hard=0, exec_ok=ex[eid][g])
             for eid in ("A", "C") for g in range(4)]

    with tempfile.TemporaryDirectory() as d:
        t0 = _trainer(d, units)
        s0 = t0.train_step(1)
    assert s0["groups_kept"] == 0.0 and s0.get("skipped") is True
    assert s0["reason"] == "no_trainable_turns_or_all_degenerate"
    assert not t0.learner_calls
    assert s0["exec_ok_rate"] == 0.25

    with tempfile.TemporaryDirectory() as d:
        t1 = _trainer(d, units, exec_bonus=b)
        with _AdvSpy() as spy:
            s1 = t1.train_step(1)
    assert torch.equal(spy.calls[0],
                       torch.tensor([b, b, 0.0, 0.0], dtype=torch.float32))
    assert s1["groups_kept"] == 0.5 and "skipped" not in s1
    assert len(t1.learner_calls) == 1
    adv = t1.learner_calls[0]["turns_adv"]
    assert len(adv) == 4
    assert adv[0] > 0 and adv[1] > 0 and adv[2] < 0 and adv[3] < 0
    assert adv[0] == adv[1] and adv[2] == adv[3]
    assert s1["reward_mean"] == 0.0 and s1["soft_mean"] == 0.0
    assert s1["exec_ok_rate"] == 0.25
    print(f"  b={b}: A kept (adv +{adv[0]:.3f}/-{-adv[2]:.3f}), all-garbage C "
          f"still dropped, reward_mean still hard")


def test_monotone_win_gt_exec_gt_garbage():
    assert unit_exec_ok(_unit("x", 0, hard=1, exec_ok=True)) == 1
    for b in (0.05, 0.3, 0.5, 1.0, 2.0):
        r = {k: float(h) + b * e for k, (h, e)
             in {"win": (1, 1), "exec": (0, 1), "garbage": (0, 0)}.items()}
        assert r["win"] > r["exec"] > r["garbage"], (b, r)
        assert r["win"] == 1 + b and r["exec"] == b and r["garbage"] == 0.0

    units = [_unit("A", 0, hard=1, exec_ok=True),
             _unit("A", 1, hard=0, exec_ok=True),
             _unit("A", 2, hard=0, exec_ok=False)]
    with tempfile.TemporaryDirectory() as d:
        t = _trainer(d, units, group_size=3, exec_bonus=0.5)
        s = t.train_step(1)
    assert s["groups_kept"] == 1.0
    a_win, a_exec, a_bad = t.learner_calls[0]["turns_adv"]
    assert a_win > a_exec > a_bad, (a_win, a_exec, a_bad)
    print(f"  advantages ordered: win {a_win:.3f} > exec {a_exec:.3f} > "
          f"garbage {a_bad:.3f} (b=0.5)")


def test_unit_exec_ok_edge_cases():
    assert unit_exec_ok(_unit("x", 0, hard=0, exec_ok=True)) == 1
    assert unit_exec_ok(_unit("x", 0, hard=0, exec_ok=False)) == 0
    assert unit_exec_ok({"episode_id": "x", "sample_idx": 0, "hard": 0,
                         "soft": 0.0, "n_pass": 0, "n_exec_pass": 0,
                         "n_cases": 0, "n_turns": 0, "n_train_turns": 0,
                         "turns": [], "code_ok": False,
                         "fail_reason": "unit-crash: RuntimeError: x"}) == 0
    assert unit_exec_ok({"n_cases": 0, "n_exec_pass": 0, "hard": 0}) == 0
    assert unit_exec_ok({"n_cases": 1, "n_exec_pass": 0, "hard": 0,
                         "fail_reason": "TIMEOUT: task exceeded wall-clock budget"}) == 0
    assert unit_exec_ok({"n_cases": 1, "n_exec_pass": 1, "n_pass": 1, "hard": 0,
                         "fail_reason": "TIMEOUT: task exceeded wall-clock "
                                        "budget (final scoring)"}) == 1
    assert unit_exec_ok({"n_cases": 2, "n_exec_pass": 1, "hard": 0}) == 0
    assert unit_exec_ok({"n_cases": 2, "n_exec_pass": 2, "hard": 0}) == 1
    assert unit_exec_ok({"episode_id": "x", "hard": 0, "soft": 0.0, "turns": []}) == 0
    print("  crash / no-case / both TIMEOUT paths / partial-exec / missing keys pinned")


def test_cli_surface_matches_main():
    f = SSBConfig.__dataclass_fields__["exec_bonus"]
    assert type(f.default) is float and f.default == 0.0
    ap = argparse.ArgumentParser()
    for fld in SSBConfig.__dataclass_fields__.values():
        if fld.type in (bool, "bool"):
            ap.add_argument(f"--{fld.name}", action="store_true")
        else:
            ap.add_argument(f"--{fld.name}", type=type(fld.default),
                            default=fld.default)
    assert SSBConfig(**vars(ap.parse_args([]))).exec_bonus == 0.0
    cfg = SSBConfig(**vars(ap.parse_args(["--exec_bonus", "0.35"])))
    assert cfg.exec_bonus == 0.35 and isinstance(cfg.exec_bonus, float)
    print("  --exec_bonus reaches SSBConfig through main()'s parser, default 0.0")


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"PASS {f.__name__}")
    print(f"[test_ssb_exec_bonus] {len(fns)} tests passed")


if __name__ == "__main__":
    main()
