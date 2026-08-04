"""Learnable-frontier curriculum wiring on the SpreadsheetBench GRPO trainer."""

import argparse
import json
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from kvskill.agentic.curriculum import (FRONTIER, HARD, MASTERED,
                                        LearnableFrontier, p_nondeg)
from kvskill.agentic.grpo_ssb import SSBAgenticTrainer, SSBConfig

N_TRAIN = 80


def _stub(*, curriculum, seed=42, prompts_per_step=6, n_items=N_TRAIN,
          group_size=6, **cfg_kw):
    t = object.__new__(SSBAgenticTrainer)
    t.cfg = SimpleNamespace(prompts_per_step=prompts_per_step, **cfg_kw)
    t.rng = random.Random(seed)
    t.curr = None
    if curriculum:
        t.curr = LearnableFrontier([f"i{k:04d}" for k in range(n_items)],
                                   group_size, rng=t.rng)
    return t


def _cfg_stub(out_dir, **kw):
    kw.setdefault("group_size", 6)
    kw.setdefault("prompts_per_step", 4)
    return SSBConfig(artifact_path="x", out_dir=str(out_dir), curriculum=True, **kw)


def _trainer_with_items(items, cfg):
    t = object.__new__(SSBAgenticTrainer)
    t.cfg = cfg
    t.rng = random.Random(cfg.seed)
    t.out = Path(cfg.out_dir)
    t.train_items = items
    t.curr = t._build_curriculum()
    return t


def test_backcompat_sampling_identical_when_off():
    for n_items, P in ((N_TRAIN, 6), (N_TRAIN, 8), (3, 6)):
        for seed in (0, 42, 12345):
            oracle_rng = random.Random(seed)
            oracle = [oracle_rng.sample(range(n_items), min(P, n_items))
                      for _ in range(40)]
            t = _stub(curriculum=False, seed=seed, prompts_per_step=P,
                      n_items=n_items)
            got = [t._sample_train_idxs(n_items) for _ in range(40)]
            assert got == oracle, (
                f"SSB seed={seed} N={n_items} P={P}: draw sequence CHANGED\n"
                f"  step0 old={oracle[0]} new={got[0]}")
            assert t.rng.random() == oracle_rng.random()
    print("  3 shapes x 3 seeds x 40 steps identical, RNG stream intact")

    t_on = _stub(curriculum=True, seed=42)
    t_off = _stub(curriculum=False, seed=42)
    seq_on = [t_on._sample_train_idxs(N_TRAIN) for _ in range(40)]
    seq_off = [t_off._sample_train_idxs(N_TRAIN) for _ in range(40)]
    assert seq_on != seq_off, "curriculum ON produced the identical stream — test is blind"
    assert all(len(x) == 6 and len(set(x)) == 6 for x in seq_on)
    print("  negative control: curriculum ON does change the stream")


def test_backcompat_defaults_are_off():
    from kvskill.agentic.grpo_alfworld import AgenticConfig as AlfCfg
    from kvskill.agentic.grpo_officeqa import AgenticConfig as OqaCfg

    cfg = SSBConfig()
    assert cfg.curriculum is False
    assert cfg.curr_frontier_thresh == 0.5
    assert cfg.curr_low == 0.05 and cfg.curr_high == 0.95
    assert cfg.curr_mix == "0.8,0.1,0.1" and cfg.curr_state == ""
    assert LearnableFrontier.from_cfg(cfg, ["a", "b"], out_dir="/tmp") is None
    keys = ("curriculum", "curr_frontier_thresh", "curr_low", "curr_high",
            "curr_mix", "curr_state")
    for other in (AlfCfg(), OqaCfg()):
        for k in keys:
            assert getattr(cfg, k) == getattr(other, k), k
            assert (SSBConfig.__dataclass_fields__[k].type
                    == type(other).__dataclass_fields__[k].type), k
    print("  SSB curriculum defaults OFF and identical to alfworld/officeqa")


def test_cli_surface_matches_main():
    ap = argparse.ArgumentParser()
    for f in SSBConfig.__dataclass_fields__.values():
        if f.type in (bool, "bool"):
            ap.add_argument(f"--{f.name}", action="store_true")
        else:
            ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    a = ap.parse_args(["--curriculum", "--curr_mix", "0.6,0.3,0.1",
                       "--curr_low", "0.02", "--curr_frontier_thresh", "0.4",
                       "--curr_high", "0.9", "--curr_state", "/tmp/c.json"])
    cfg = SSBConfig(**vars(a))
    assert cfg.curriculum is True and cfg.curr_mix == "0.6,0.3,0.1"
    assert cfg.curr_low == 0.02 and cfg.curr_frontier_thresh == 0.4
    assert cfg.curr_high == 0.9 and cfg.curr_state == "/tmp/c.json"
    assert SSBConfig(**vars(ap.parse_args([]))).curriculum is False
    print("  --curriculum / --curr_* reach SSBConfig through main()'s parser")


def test_frontier_split_matches_p_nondeg_formula():
    for G in (6, 4):
        c = LearnableFrontier([f"i{k:04d}" for k in range(1)], G,
                              rng=random.Random(0))
        c.a0 = c.b0 = 0.0
        for k in range(1, 100):
            p = k / 100
            c.counts["i0000"] = [k, 100 - k]
            want = FRONTIER if (p_nondeg(p, G) >= 0.5 and 0.05 < p < 0.95) else (
                HARD if p < 0.5 else MASTERED)
            assert c.queue_of("i0000") == want, (G, p)
        c.counts["i0000"] = [0, 48]
        assert c.queue_of("i0000") == HARD and c.p_nondeg_of("i0000") == 0.0
        c.counts["i0000"] = [48, 0]
        assert c.queue_of("i0000") == MASTERED and c.p_nondeg_of("i0000") == 0.0
    fresh = LearnableFrontier(["a", "b"], 6, rng=random.Random(0))
    assert fresh.queue_of("a") == FRONTIER
    assert abs(fresh.p_nondeg_of("a") - (1 - 2 * 0.5 ** 6)) < 1e-12
    print("  frontier band == {p : P_nondeg >= thresh} for G=6 and G=4 (binary evidence)")


def test_sampling_weights_track_curr_mix():
    G, P = 6, 8
    c = LearnableFrontier([f"i{k:04d}" for k in range(60)], G,
                          mix="0.8,0.1,0.1", rng=random.Random(7))
    c.a0 = c.b0 = 0.0
    for k in range(60):
        c.counts[f"i{k:04d}"] = ([24, 24] if k < 20 else
                                 ([0, 48] if k < 40 else [48, 0]))
    qi = c.queue_indices()
    assert (len(qi[FRONTIER]), len(qi[HARD]), len(qi[MASTERED])) == (20, 20, 20)

    tally = {FRONTIER: 0, HARD: 0, MASTERED: 0}
    for _ in range(3000):
        idxs = c.sample_indices(P)
        assert len(idxs) == P and len(set(idxs)) == P
        for q, n in c.composition(idxs).items():
            tally[q] += n
    tot = sum(tally.values())
    frac = {q: tally[q] / tot for q in tally}
    assert abs(frac[FRONTIER] - 0.8) < 0.02, frac
    assert abs(frac[HARD] - 0.1) < 0.02, frac
    assert abs(frac[MASTERED] - 0.1) < 0.02, frac
    assert tally[HARD] > 0 and tally[MASTERED] > 0

    s = c.step_stats()
    for k in ("n_frontier", "n_hard", "n_mastered", "frontier_size", "hard_size",
              "mastered_size", "frontier_share", "hard_share", "mastered_share",
              "sr_frontier", "sr_hard", "sr_mastered", "w_frontier", "w_hard",
              "w_mastered", "mean_p_hat", "curr_items_seen", "curr_obs",
              "curr_fallback_uniform"):
        assert k in s, k
    assert s["n_frontier"] + s["n_hard"] + s["n_mastered"] == P
    assert abs(s["w_frontier"] - 0.8) < 1e-9 and abs(s["w_hard"] - 0.1) < 1e-9
    assert abs(s["sr_hard"] - 0.0) < 1e-9 and abs(s["sr_mastered"] - 1.0) < 1e-9
    assert all(isinstance(v, (int, float)) for v in s.values())
    print(f"  realised mix over 3000 draws of {P}: {frac[FRONTIER]:.3f}/"
          f"{frac[HARD]:.3f}/{frac[MASTERED]:.3f} (target .800/.100/.100)")


def test_curriculum_raises_expected_nondegeneracy_over_uniform():
    G, P = 6, 8
    ids = [f"i{k:04d}" for k in range(N_TRAIN)]
    c = LearnableFrontier(ids, G, mix="0.8,0.1,0.1", rng=random.Random(13))
    c.a0 = c.b0 = 0.0
    for k in range(N_TRAIN):
        c.counts[ids[k]] = ([12, 36] if k < 8 else
                            ([0, 48] if k < 72 else [48, 0]))
    uni_rng = random.Random(13)

    def mean_pnd(idxs):
        return sum(c.p_nondeg_of(ids[i]) for i in idxs) / max(1, len(idxs))

    curr = sum(mean_pnd(c.sample_indices(P)) for _ in range(500)) / 500
    uni = sum(mean_pnd(uni_rng.sample(range(N_TRAIN), P)) for _ in range(500)) / 500
    assert curr > uni, (curr, uni)
    print(f"  E[P_nondeg] per drawn item: curriculum {curr:.3f} vs uniform {uni:.3f} "
          f"(x{curr / max(1e-9, uni):.1f})")


def test_build_curriculum_and_resume_round_trip():
    with tempfile.TemporaryDirectory() as d:
        items = [{"id": f"{k:05d}", "instruction": "x"} for k in range(20)]

        t1 = _trainer_with_items(items, _cfg_stub(d))
        assert t1.curr is not None
        assert str(t1.curr.state_path) == str(Path(d) / "curriculum.json")
        assert t1.curr.ids == [it["id"] for it in items]
        assert t1.curr.G == 6

        for step in range(1, 13):
            idxs = t1._sample_train_idxs(len(items))
            assert len(idxs) == 4 and len(set(idxs)) == 4
            units = [{"episode_id": items[i]["id"], "sample_idx": g,
                      "hard": int(random.Random(1000 * step + 7 * i + g).random()
                                  < i / 19),
                      "soft": 0.0, "turns": []}
                     for i in idxs for g in range(6)]
            t1.curr.observe_units(units, id_key="episode_id", outcome_key="hard")
            t1.curr.save(step=step)
        st1 = t1.curr.step_stats()
        assert t1.curr.n_obs == 12 * 4 * 6
        assert st1["frontier_size"] < 20 and st1["hard_size"] + st1["mastered_size"] > 0
        raw = json.loads((Path(d) / "curriculum.json").read_text())
        assert raw["schema"] == 1 and raw["step"] == 12 and raw["group_size"] == 6

        t2 = _trainer_with_items(items, _cfg_stub(d, resume=True))
        assert t2.curr.counts == t1.curr.counts
        assert t2.curr.n_obs == t1.curr.n_obs and t2.curr.saved_step == 12
        assert t2.curr.queue_indices() == t1.curr.queue_indices()
        assert t2.curr.step_stats()["frontier_size"] == st1["frontier_size"]
        t3 = _trainer_with_items(items, _cfg_stub(d))
        assert all(cc == [0, 0] for cc in t3.curr.counts.values())
        alt = Path(d) / "elsewhere.json"
        t4 = _trainer_with_items(items, _cfg_stub(d, curr_state=str(alt)))
        assert str(t4.curr.state_path) == str(alt)
        print(f"  after 12 steps: frontier={st1['frontier_size']} "
              f"hard={st1['hard_size']} mastered={st1['mastered_size']}; "
              f"resume restored {t2.curr.n_obs} outcomes")


def test_curriculum_is_built_after_the_no_test_case_filter():
    with tempfile.TemporaryDirectory() as d:
        kept = [{"id": f"{k:05d}"} for k in range(5)]
        t = _trainer_with_items(kept, _cfg_stub(d))
        assert t.curr.ids == [it["id"] for it in kept]
        t.curr.observe("DROPPED_NO_TEST_CASES", 1)
        assert t.curr.n_unknown == 1 and t.curr.n_obs == 0
        print("  posteriors keyed only by sampleable ids; filtered ids are n_unknown")


def test_posterior_is_fed_binary_hard():
    c = LearnableFrontier(["a", "b"], 6, rng=random.Random(0))
    units = [{"episode_id": "a", "n_cases": 1, "n_pass": p, "hard": p, "soft": float(p)}
             for p in (1, 0, 1, 1)]
    assert all(u["soft"] == float(u["hard"]) for u in units)
    c.observe_units(units, id_key="episode_id", outcome_key="hard")
    c2 = LearnableFrontier(["a", "b"], 6, rng=random.Random(0))
    c2.observe_units(units, id_key="episode_id", outcome_key="soft")
    assert c.counts == c2.counts == {"a": [3, 1], "b": [0, 0]}
    c.observe_units([{"episode_id": "b", "hard": 0,
                      "fail_reason": "unit-crash: RuntimeError: x"}],
                    outcome_key="hard")
    assert c.counts["b"] == [0, 1]
    print("  hard is binary; soft ≡ hard at 1 case/item; crash units count as failures")


def test_train_step_observes_then_reports():
    with tempfile.TemporaryDirectory() as d:
        items = [{"id": f"{k:05d}"} for k in range(12)]
        cfg = _cfg_stub(d, prompts_per_step=4, group_size=3, max_train_seq_len=8192)
        t = _trainer_with_items(items, cfg)
        t._collapse_stats = lambda: {}
        drawn = {}

        def fake_collect(step, its):
            drawn[step] = [it["id"] for it in its]
            return [{"episode_id": it["id"], "sample_idx": g, "hard": 0,
                     "soft": 0.0, "turns": []}
                    for it in its for g in range(cfg.group_size)]

        t._collect_train = fake_collect
        s1 = t.train_step(1)
        assert s1["groups_kept"] == 0.0 and s1["skipped"] is True
        assert s1["reason"] == "no_trainable_turns_or_all_degenerate"
        assert s1["curr_obs"] == 4 * 3 and s1["curr_items_seen"] == 4
        assert s1["n_frontier"] + s1["n_hard"] + s1["n_mastered"] == 4
        assert (Path(d) / "curriculum.json").exists()
        assert json.loads((Path(d) / "curriculum.json").read_text())["step"] == 1
        assert (s1["hard_size"], s1["frontier_size"], s1["mastered_size"]) == (4, 8, 0)
        assert abs(p_nondeg(0.2, 3) - 0.48) < 1e-12

        s2 = t.train_step(2)
        assert s2["curr_obs"] == 2 * 4 * 3
        assert 4 <= s2["hard_size"] <= 8 and s2["frontier_size"] == 12 - s2["hard_size"]
        assert json.loads(json.dumps(s2))["curr_obs"] == s2["curr_obs"]
        assert len(drawn[1]) == 4 and len(set(drawn[1])) == 4
        print(f"  train_step wiring: curr_obs {s1['curr_obs']}->{s2['curr_obs']}, "
              f"frontier {s1['frontier_size']}->{s2['frontier_size']}, "
              f"hard {s1['hard_size']}->{s2['hard_size']}")


def test_train_step_with_curriculum_off_never_touches_curr():
    with tempfile.TemporaryDirectory() as d:
        items = [{"id": f"{k:05d}"} for k in range(12)]
        cfg = SSBConfig(artifact_path="x", out_dir=d, prompts_per_step=4,
                        group_size=3)
        assert cfg.curriculum is False
        t = _trainer_with_items(items, cfg)
        assert t.curr is None
        t._collapse_stats = lambda: {}
        t._collect_train = lambda step, its: [
            {"episode_id": it["id"], "sample_idx": g, "hard": 0, "soft": 0.0,
             "turns": []} for it in its for g in range(3)]
        oracle = random.Random(cfg.seed).sample(range(12), 4)
        s = t.train_step(1)
        assert not any(k.startswith("curr_") or k.endswith("_size") for k in s), s
        assert not (Path(d) / "curriculum.json").exists()
        t2 = _trainer_with_items(items, cfg)
        assert t2._sample_train_idxs(12) == oracle
        print("  OFF: no sidecar, no curr_* metrics, oracle draw preserved")


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"PASS {f.__name__}")
    print(f"[test_ssb_curriculum] {len(fns)} tests passed")


if __name__ == "__main__":
    main()
