"""Unit tests for the learnable-frontier curriculum."""

import json
import random
import tempfile
from pathlib import Path

from kvskill.agentic.curriculum import (FRONTIER, HARD, MASTERED,
                                        LearnableFrontier, degenerate_kind,
                                        p_nondeg, p_nondeg_predictive, parse_mix)


def _lf(n=20, **kw):
    kw.setdefault("rng", random.Random(0))
    return LearnableFrontier([f"i{k:03d}" for k in range(n)],
                             kw.pop("group_size", 6), **kw)


def test_p_nondeg_hand_computed():
    assert abs(p_nondeg(0.5, 6) - (1 - 2 * 0.5 ** 6)) < 1e-12
    assert abs(p_nondeg(0.5, 6) - 0.96875) < 1e-12
    for p in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        assert abs(p_nondeg(p, 2) - 2 * p * (1 - p)) < 1e-12
    assert p_nondeg(0.0, 6) == 0.0 and p_nondeg(1.0, 6) == 0.0
    assert p_nondeg(0.5, 1) == 0.0 and p_nondeg(0.5, 0) == 0.0
    assert abs(p_nondeg(0.2, 4) - 0.5888) < 1e-12
    assert abs(p_nondeg(0.2, 4) - p_nondeg(0.8, 4)) < 1e-12
    seq = [p_nondeg(0.3, g) for g in range(2, 12)]
    assert all(a <= b for a, b in zip(seq, seq[1:])), seq
    assert seq[0] < seq[-1] < 1.0
    print(f"  P_nondeg(.5,6)={p_nondeg(0.5, 6):.5f}  P_nondeg(.2,4)="
          f"{p_nondeg(0.2, 4):.4f}")


def test_p_nondeg_predictive_hand_computed():
    assert abs(p_nondeg_predictive(1.0, 1.0, 2) - 1.0 / 3.0) < 1e-12
    assert abs(p_nondeg_predictive(1.0, 1.0, 3) - 0.5) < 1e-12
    for (a, b, g) in [(1, 1, 6), (3, 7, 6), (20, 20, 4), (2, 50, 8)]:
        assert p_nondeg_predictive(a, b, g) <= p_nondeg(a / (a + b), g) + 1e-12
    assert abs(p_nondeg_predictive(5000, 5000, 6) - p_nondeg(0.5, 6)) < 1e-3
    assert p_nondeg_predictive(1.0, 1.0, 1) == 0.0
    print(f"  predictive(1,1,2)={p_nondeg_predictive(1., 1., 2):.5f} "
          f"vs plug-in {p_nondeg(0.5, 2):.5f}")


def test_posterior_update():
    c = _lf(4)
    assert c.p_hat("i000") == 0.5 and c.alpha_beta("i000") == (1.0, 1.0)
    assert c.raw_rate("i000") is None and c.n_seen("i000") == 0
    c.observe_many("i000", [1, 1, 1, 0])
    assert c.alpha_beta("i000") == (4.0, 2.0)
    assert abs(c.p_hat("i000") - 4 / 6) < 1e-12
    assert abs(c.raw_rate("i000") - 0.75) < 1e-12
    assert c.n_seen("i000") == 4 and c.n_obs == 4
    c.observe("i001", True); c.observe("i001", 0.0); c.observe("i001", 1.0)
    assert c.counts["i001"] == [2, 1]
    c2 = _lf(2, a0=2.0, b0=8.0)
    assert abs(c2.p_hat("i000") - 0.2) < 1e-12
    c2.observe("i000", 1)
    assert abs(c2.p_hat("i000") - 3 / 11) < 1e-12
    c.observe("NOT_IN_SPLIT", 1)
    assert c.n_unknown == 1 and c.n_obs == 7
    print(f"  p_hat after 3/4 wins = {c.p_hat('i000'):.4f} (raw {c.raw_rate('i000')})")


def test_observe_units():
    c = _lf(4)
    units = [{"episode_id": "i000", "won": 1}, {"episode_id": "i000", "won": 0},
             {"episode_id": "i001", "won": 0},
             {"episode_id": "i002"},
             {"episode_id": "i003", "won": None}]
    n = c.observe_units(units, id_key="episode_id", outcome_key="won")
    assert n == 3 and c.counts["i000"] == [1, 1] and c.counts["i001"] == [0, 1]
    assert c.counts["i002"] == [0, 0] and c.counts["i003"] == [0, 0]
    c2 = _lf(2)
    c2.observe_units([{"episode_id": "i000", "em": 1}], outcome_key="em")
    assert c2.counts["i000"] == [1, 0]
    print("  observe_units: crashed rollouts ignored, not counted as failures")


def test_queue_classification_boundaries():
    c = _lf(6, group_size=6)
    assert c.queue_of("i000") == FRONTIER
    c.a0 = c.b0 = 0.0
    c.counts["i000"] = [50, 50]
    c.counts["i001"] = [5, 95]
    c.counts["i002"] = [6, 94]
    c.counts["i003"] = [95, 5]
    c.counts["i004"] = [30, 70]
    c.counts["i005"] = [0, 100]
    assert c.queue_of("i001") == HARD
    assert c.queue_of("i003") == MASTERED
    assert c.queue_of("i004") == FRONTIER
    assert c.queue_of("i005") == HARD
    assert abs(p_nondeg(0.06, 6) - (1 - 0.06 ** 6 - 0.94 ** 6)) < 1e-12
    assert p_nondeg(0.06, 6) < 0.5
    assert c.queue_of("i002") == HARD
    c.counts["i002"] = [94, 6]
    assert c.queue_of("i002") == MASTERED
    qi = c.queue_indices()
    assert sorted(i for q in qi.values() for i in q) == list(range(6))
    rep = c.queue_report()
    assert (rep["frontier_size"] + rep["hard_size"] + rep["mastered_size"]) == 6
    assert abs(rep["frontier_share"] + rep["hard_share"]
               + rep["mastered_share"] - 1.0) < 1e-3
    print(f"  queues={ {q: len(v) for q, v in qi.items()} } report={rep}")


def test_frontier_band_matches_the_formula():
    c = _lf(1, group_size=6)
    c.a0 = c.b0 = 0.0
    for k in range(1, 100):
        p = k / 100
        c.counts["i000"] = [k, 100 - k]
        want_frontier = (p_nondeg(p, 6) >= 0.5) and (0.05 < p < 0.95)
        assert (c.queue_of("i000") == FRONTIER) == want_frontier, p
    c2 = _lf(1, group_size=2)
    c2.a0 = c2.b0 = 0.0
    c2.counts["i000"] = [50, 50]
    assert c2.queue_of("i000") == FRONTIER
    c2.counts["i000"] = [20, 80]
    assert c2.queue_of("i000") == HARD
    print("  frontier band == {p : P_nondeg >= thresh} for G=6 and G=2")


def test_predictive_mode_is_more_conservative():
    plug = _lf(1, group_size=6)
    pred = _lf(1, group_size=6, predictive=True)
    for c in (plug, pred):
        c.counts["i000"] = [1, 4]
    assert plug.p_nondeg_of("i000") >= pred.p_nondeg_of("i000")
    assert abs(plug.p_nondeg_of("i000") - p_nondeg(2 / 7, 6)) < 1e-12
    assert abs(pred.p_nondeg_of("i000") - p_nondeg_predictive(2.0, 5.0, 6)) < 1e-12
    print(f"  plug-in={plug.p_nondeg_of('i000'):.4f} "
          f"predictive={pred.p_nondeg_of('i000'):.4f}")


def test_sampling_mix_proportions():
    c = _lf(90, group_size=6, mix="0.8,0.1,0.1", rng=random.Random(7))
    c.a0 = c.b0 = 0.0
    for k in range(90):
        iid = f"i{k:03d}"
        c.counts[iid] = [50, 50] if k < 30 else ([0, 50] if k < 60 else [50, 0])
    qi = c.queue_indices()
    assert (len(qi[FRONTIER]), len(qi[HARD]), len(qi[MASTERED])) == (30, 30, 30)
    tally = {FRONTIER: 0, HARD: 0, MASTERED: 0}
    n_draws, per_draw = 4000, 6
    for _ in range(n_draws):
        idxs = c.sample_indices(per_draw)
        assert len(idxs) == per_draw and len(set(idxs)) == per_draw
        for q, n in c.composition(idxs).items():
            tally[q] += n
    tot = sum(tally.values())
    frac = {q: tally[q] / tot for q in tally}
    assert abs(frac[FRONTIER] - 0.8) < 0.02, frac
    assert abs(frac[HARD] - 0.1) < 0.02, frac
    assert abs(frac[MASTERED] - 0.1) < 0.02, frac
    assert tally[HARD] > 0 and tally[MASTERED] > 0
    print(f"  realised mix over {n_draws} draws: "
          f"{frac[FRONTIER]:.3f}/{frac[HARD]:.3f}/{frac[MASTERED]:.3f} "
          f"(target .800/.100/.100)")


def test_sampling_never_starves_a_small_queue():
    c = _lf(30, group_size=6, rng=random.Random(3))
    c.a0 = c.b0 = 0.0
    for k in range(30):
        c.counts[f"i{k:03d}"] = [50, 50] if k < 10 else ([0, 50] if k < 20 else [50, 0])
    seen = {FRONTIER: 0, HARD: 0, MASTERED: 0}
    for _ in range(500):
        for q, n in c.composition(c.sample_indices(3)).items():
            seen[q] += n
    assert all(v > 0 for v in seen.values()), seen
    print(f"  3-slot draws over 500 steps hit every queue: {seen}")


def test_sampling_exhausted_queue_spills():
    c = _lf(10, group_size=6, rng=random.Random(1))
    c.a0 = c.b0 = 0.0
    for k in range(10):
        c.counts[f"i{k:03d}"] = [50, 50] if k == 0 else [0, 50]
    idxs = c.sample_indices(6)
    assert len(idxs) == 6 and len(set(idxs)) == 6
    assert sorted(c.sample_indices(50)) == list(range(10))
    assert c.sample_indices(0) == []
    print("  exhausted-queue spill + n>N clamp: OK")


def test_empty_frontier_falls_back_to_uniform():
    c = _lf(20, group_size=6, rng=random.Random(11))
    c.a0 = c.b0 = 0.0
    for k in range(20):
        c.counts[f"i{k:03d}"] = [50, 0] if k % 2 else [0, 50]
    assert c.queue_indices()[FRONTIER] == []
    got = c.sample_indices(4)
    assert got == random.Random(11).sample(range(20), 4)
    assert c.step_stats()["curr_fallback_uniform"] == 1
    c.counts["i000"] = [50, 50]
    c.sample_indices(4)
    assert c.step_stats()["curr_fallback_uniform"] == 0
    print("  empty-frontier fallback == rng.sample(range(N), k): OK")


def test_step_stats_keys():
    c = _lf(30, group_size=6, rng=random.Random(5))
    c.a0 = c.b0 = 0.0
    for k in range(30):
        c.counts[f"i{k:03d}"] = [50, 50] if k < 10 else ([0, 50] if k < 20 else [50, 0])
    c.sample_indices(6)
    s = c.step_stats()
    for k in ("n_frontier", "n_hard", "n_mastered", "frontier_size", "hard_size",
              "mastered_size", "frontier_share", "hard_share", "mastered_share",
              "sr_frontier", "sr_hard", "sr_mastered", "w_frontier", "w_hard",
              "w_mastered", "mean_p_hat", "curr_items_seen", "curr_obs"):
        assert k in s, k
    assert s["n_frontier"] + s["n_hard"] + s["n_mastered"] == 6
    assert (s["frontier_size"], s["hard_size"], s["mastered_size"]) == (10, 10, 10)
    assert abs(s["sr_frontier"] - 0.5) < 1e-9
    assert abs(s["sr_hard"] - 0.0) < 1e-9 and abs(s["sr_mastered"] - 1.0) < 1e-9
    assert abs(s["w_frontier"] - 0.8) < 1e-9
    assert abs(s["mean_p_hat"] - 0.5) < 1e-9
    assert all(isinstance(v, (int, float)) for v in s.values())
    print(f"  step_stats={s}")


def test_step_stats_report_empty_queue_rate_as_sentinel():
    c = _lf(3, group_size=6)
    s = c.step_stats()
    assert s["hard_size"] == 0 and s["sr_hard"] == -1.0
    print("  empty queue reports sr=-1.0 sentinel, not a fake 0.0")


def test_save_load_round_trip():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "curriculum.json"
        a = _lf(8, group_size=6, state_path=p)
        a.observe_many("i000", [1, 1, 0])
        a.observe_many("i003", [0, 0, 0, 0])
        a.observe("NOPE", 1)
        a.save(step=17)
        raw = json.loads(p.read_text())
        assert raw["schema"] == 1 and raw["group_size"] == 6 and raw["step"] == 17
        assert raw["items"]["i000"] == {"s": 2, "f": 1}
        assert "i001" not in raw["items"]
        b = _lf(8, group_size=6, state_path=p)
        assert b.load() is True
        assert b.counts == a.counts and b.n_obs == a.n_obs
        assert b.n_unknown == 1 and b.saved_step == 17
        assert b.p_hat("i000") == a.p_hat("i000")
        assert b.queue_indices() == a.queue_indices()
        assert _lf(8, state_path=Path(d) / "nope.json").load() is False
        print(f"  round-trip OK ({len(raw['items'])} items, step {raw['step']})")


def test_load_is_robust_to_garbage_and_schema_drift():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "curriculum.json"
        p.write_text("{not json")
        assert _lf(4, state_path=p).load() is False
        p.write_text(json.dumps({"schema": 999, "items": {"i000": {"s": 9, "f": 0}}}))
        c = _lf(4, state_path=p)
        assert c.load() is False and c.counts["i000"] == [0, 0]
        p.write_text(json.dumps({"schema": 1, "group_size": 4, "n_obs": 5,
                                 "items": {"i000": {"s": 3, "f": 2},
                                           "GONE": {"s": 1, "f": 1}}}))
        c = _lf(4, group_size=6, state_path=p)
        assert c.load() is True
        assert c.counts["i000"] == [3, 2] and "GONE" not in c.counts
        print("  corrupt / schema-drift / stale-id state degrades to cold start")


def test_save_is_atomic_no_tmp_left():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sub" / "curriculum.json"
        c = _lf(3, state_path=p)
        c.observe("i000", 1)
        c.save(step=1)
        assert p.exists() and not list(p.parent.glob("*.tmp"))
        print("  atomic write (tmp+replace), parent dir created: OK")


def test_degenerate_kind():
    assert degenerate_kind([0.0, 0.0, 0.0]) == "zero"
    assert degenerate_kind([1.0, 1.0, 1.0, 1.0]) == "one"
    assert degenerate_kind([0.5, 0.5]) == "tie"
    assert degenerate_kind([]) == "zero"
    print("  degenerate_kind: zero / one / tie")


def test_officeqa_meta_counts_degenerate_groups():
    import torch
    from kvskill.agentic.grpo_officeqa import AgenticConfig, build_training_turns

    def turn(seed, n=6):
        return {"prompt_token_ids": list(range(10)),
                "response_token_ids": [seed * 10 + i for i in range(n)],
                "n_prompt": 10, "n_resp": n, "fallback": False}

    def unit(ep, s, em):
        return {"episode_id": ep, "sample_idx": s, "em": em, "turns": [turn(s + 1)]}

    units = ([unit("A", s, 0) for s in range(3)]
             + [unit("B", s, 1) for s in range(3)]
             + [unit("C", s, s % 2) for s in range(3)])
    r_used = {id(u): float(u["em"]) for u in units}
    *_, meta = build_training_turns(units, r_used, AgenticConfig(), tokenizer=None)
    assert meta["n_groups"] == 3 and meta["n_groups_kept"] == 1
    assert meta["degenerate_groups"] == 2
    assert meta["all_zero_groups"] == 1 and meta["all_one_groups"] == 1
    print(f"  officeqa meta: degenerate={meta['degenerate_groups']} "
          f"(zero={meta['all_zero_groups']}, one={meta['all_one_groups']})")


def _stub(trainer_cls, *, curriculum, seed=42, prompts_per_step=6, n_items=39):
    from types import SimpleNamespace
    t = object.__new__(trainer_cls)
    t.cfg = SimpleNamespace(prompts_per_step=prompts_per_step)
    t.rng = random.Random(seed)
    t.curr = None
    if curriculum:
        t.curr = LearnableFrontier([f"i{k:03d}" for k in range(n_items)], 6,
                                   rng=t.rng)
    return t


def test_backcompat_sampling_identical_when_off():
    from kvskill.agentic.grpo_alfworld import AlfworldAgenticTrainer
    from kvskill.agentic.grpo_officeqa import OfficeqaAgenticTrainer

    for cls, n_items, P in ((AlfworldAgenticTrainer, 39, 6),
                            (OfficeqaAgenticTrainer, 50, 4)):
        for seed in (0, 42, 12345):
            oracle_rng = random.Random(seed)
            oracle = [oracle_rng.sample(range(n_items), min(P, n_items))
                      for _ in range(40)]
            t = _stub(cls, curriculum=False, seed=seed, prompts_per_step=P,
                      n_items=n_items)
            got = [t._sample_train_idxs(n_items) for _ in range(40)]
            assert got == oracle, (
                f"{cls.__name__} seed={seed}: draw sequence CHANGED\n"
                f"  step0 old={oracle[0]} new={got[0]}")
            assert t.rng.random() == oracle_rng.random()
        print(f"  {cls.__name__}: 3 seeds x 40 steps identical, RNG stream intact")

    t_on = _stub(AlfworldAgenticTrainer, curriculum=True, seed=42)
    t_off = _stub(AlfworldAgenticTrainer, curriculum=False, seed=42)
    on = [t_on._sample_train_idxs(39) for _ in range(40)]
    off = [t_off._sample_train_idxs(39) for _ in range(40)]
    assert on != off, "curriculum ON produced the identical stream — test is blind"
    assert all(len(x) == 6 and len(set(x)) == 6 for x in on)
    print("  negative control: curriculum ON does change the stream")


def test_trainer_build_curriculum_and_resume_round_trip():
    from kvskill.agentic.grpo_alfworld import AgenticConfig as AlfCfg
    from kvskill.agentic.grpo_alfworld import AlfworldAgenticTrainer

    with tempfile.TemporaryDirectory() as d:
        eps = [{"id": f"train:{k:04d}"} for k in range(20)]

        def stub(**cfg_kw):
            t = object.__new__(AlfworldAgenticTrainer)
            t.cfg = AlfCfg(curriculum=True, group_size=6, prompts_per_step=4,
                           out_dir=d, artifact_path="x", **cfg_kw)
            t.rng = random.Random(42)
            t.out = Path(d)
            t.train_eps = eps
            t.curr = t._build_curriculum()
            return t

        t1 = stub()
        assert t1.curr is not None and str(t1.curr.state_path).endswith(
            "curriculum.json")
        for step in range(1, 13):
            idxs = t1._sample_train_idxs(len(eps))
            assert len(idxs) == 4 and len(set(idxs)) == 4
            units = [{"episode_id": eps[i]["id"],
                      "won": int(random.Random(1000 * step + i * 7 + g).random()
                                 < i / 19)}
                     for i in idxs for g in range(6)]
            t1.curr.observe_units(units, id_key="episode_id", outcome_key="won")
            t1.curr.save(step=step)
        st1 = t1.curr.step_stats()
        assert t1.curr.n_obs == 12 * 4 * 6
        assert st1["frontier_size"] < 20 and st1["hard_size"] + st1["mastered_size"] > 0

        t2 = stub(resume=True)
        assert t2.curr.counts == t1.curr.counts
        assert t2.curr.n_obs == t1.curr.n_obs and t2.curr.saved_step == 12
        assert t2.curr.queue_indices() == t1.curr.queue_indices()
        t3 = stub()
        assert all(c == [0, 0] for c in t3.curr.counts.values())
        print(f"  after 12 steps: frontier={st1['frontier_size']} "
              f"hard={st1['hard_size']} mastered={st1['mastered_size']} "
              f"mean_p_hat={st1['mean_p_hat']}; resume restored "
              f"{t2.curr.n_obs} outcomes")


def test_backcompat_defaults_are_off():
    from kvskill.agentic.grpo_alfworld import AgenticConfig as AlfCfg
    from kvskill.agentic.grpo_officeqa import AgenticConfig as OqaCfg
    for cfg in (AlfCfg(), OqaCfg()):
        assert cfg.curriculum is False
        assert cfg.curr_frontier_thresh == 0.5
        assert cfg.curr_low == 0.05 and cfg.curr_high == 0.95
        assert cfg.curr_mix == "0.8,0.1,0.1" and cfg.curr_state == ""
        assert LearnableFrontier.from_cfg(cfg, ["a", "b"], out_dir="/tmp") is None
    print("  curriculum defaults OFF in both trainers; from_cfg -> None")


def test_from_cfg_wiring():
    from types import SimpleNamespace
    cfg = SimpleNamespace(curriculum=True, group_size=8, curr_frontier_thresh=0.4,
                          curr_low=0.02, curr_high=0.9, curr_mix="0.6,0.3,0.1",
                          curr_state="")
    c = LearnableFrontier.from_cfg(cfg, ["a", "b", "c"], rng=random.Random(0),
                                   out_dir="/tmp/outdir")
    assert c.G == 8 and c.thresh == 0.4 and c.low == 0.02 and c.high == 0.9
    assert [round(w, 6) for w in c.mix] == [0.6, 0.3, 0.1]
    assert str(c.state_path) == "/tmp/outdir/curriculum.json"
    cfg.curr_state = "/tmp/elsewhere.json"
    assert str(LearnableFrontier.from_cfg(cfg, ["a"], out_dir="/tmp/outdir")
               .state_path) == "/tmp/elsewhere.json"
    print("  from_cfg: explicit --curr_state overrides <out_dir>/curriculum.json")


def test_parse_mix():
    assert parse_mix("0.8,0.1,0.1") == (0.8, 0.1, 0.1)
    assert parse_mix("8,1,1") == (0.8, 0.1, 0.1)
    assert parse_mix("") == (0.8, 0.1, 0.1)
    assert parse_mix([1, 0, 0]) == (1.0, 0.0, 0.0)
    for bad in ("0.5,0.5", "1,2,3,4", "0,0,0", "-1,1,1"):
        try:
            parse_mix(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse_mix accepted {bad!r}")
    print("  parse_mix validation: OK")


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"PASS {f.__name__}")
    print(f"[test_curriculum] {len(fns)} tests passed")


if __name__ == "__main__":
    main()
