"""Back-compat proof for the credit-assignment refactor (OfficeQA agentic GRPO)."""

import torch

from kvskill.agentic.grpo_officeqa import AgenticConfig, build_training_turns
from kvskill.rl.losses import group_advantages
from tests.test_credit import ET, TC, TO, FakeTok


def _legacy_train_step_block(units, r_used, cfg):
    by_ep = {}
    for u in units:
        by_ep.setdefault(u["episode_id"], []).append(u)
    turns_p, turns_r, turns_adv = [], [], []
    n_groups_kept = 0
    n_skipped_long = 0
    for ep, group in by_ep.items():
        r = torch.tensor([r_used[id(u)] for u in group], dtype=torch.float32)
        adv, keep = group_advantages(r)
        if not keep:
            continue
        n_groups_kept += 1
        for j, u in enumerate(group):
            a = adv[j].item()
            for t in u["turns"]:
                if t.get("fallback") or not t["response_token_ids"]:
                    continue
                if cfg.max_train_seq_len and (
                        t["n_prompt"] + t["n_resp"]) > cfg.max_train_seq_len:
                    n_skipped_long += 1
                    continue
                turns_p.append(t["prompt_token_ids"])
                turns_r.append(t["response_token_ids"])
                turns_adv.append(a)
    n_seqs = len(turns_p)
    w = [torch.full((len(r),), 1.0 / (len(r) * n_seqs)) for r in turns_r]
    return turns_p, turns_r, turns_adv, w, n_groups_kept, n_skipped_long, len(by_ep)


def _turn(seed, n_prompt, n_resp, *, kind="tool", fallback=False, beh=False):
    body = [seed * 100 + i for i in range(max(0, n_resp))]
    if n_resp:
        n_think = max(1, n_resp // 2)
        if kind == "tool":
            body = body[:n_think - 1] + [ET] + [TO] + body[n_think + 1:-1] + [TC]
        elif kind == "final":
            body = body[:n_think - 1] + [ET] + [10, 11, 12] + body[n_think + 2:]
        elif kind == "allthink":
            body = body[:-1] + [ET]

        body = body[:n_resp]
    t = {"prompt_token_ids": list(range(1000, 1000 + n_prompt)),
         "response_token_ids": body, "n_prompt": n_prompt, "n_resp": len(body),
         "fallback": fallback or not body, "n_msgs_before": 2 * seed,
         "tool_ok": (kind == "tool") or None, "n_tool_calls_turn": int(kind == "tool"),
         "is_final": kind == "final"}
    if beh:
        t["behavior_logprobs"] = [-0.5 - 0.001 * i for i in range(len(body))]
    return t


def _units(**kw):
    def mk(ep, s, em, turns):
        return {"episode_id": ep, "sample_idx": s, "em": em, "n_tool_calls": 2,
                "turns": turns}
    beh = kw.get("beh", False)
    u = []
    u.append(mk("A", 0, 1, [_turn(1, 30, 12, beh=beh), _turn(2, 40, 10, beh=beh),
                            _turn(3, 50, 9, kind="final", beh=beh)]))
    u.append(mk("A", 1, 0, [_turn(4, 30, 11, beh=beh),
                            _turn(5, 35, 0, fallback=True, beh=beh),
                            _turn(6, 45, 8, kind="final", beh=beh)]))
    u.append(mk("A", 2, 0, [_turn(7, 30, 14, beh=beh), _turn(8, 60, 13, beh=beh),
                            _turn(9, 55, 7, kind="final", beh=beh)]))
    u.append(mk("B", 0, 1, [_turn(10, 5000, 20, beh=beh),
                            _turn(11, 30, 9, kind="final", beh=beh)]))
    u.append(mk("B", 1, 0, [_turn(12, 30, 6, kind="allthink", beh=beh)]))
    u.append(mk("B", 2, 0, [_turn(13, 30, 10, kind="nothink", beh=beh),
                            _turn(14, 30, 5, kind="final", beh=beh)]))
    for s in range(3):
        u.append(mk("C", s, 0, [_turn(20 + s, 30, 9, beh=beh)]))
    return u


def _cfg(**kw):
    return AgenticConfig(max_train_seq_len=4096, **kw)


def _assert_same(new, old, what):
    tp, tr, ta, tw = new
    otp, otr, ota, otw = old
    assert tp == otp, f"{what}: prompt ids differ"
    assert tr == otr, f"{what}: response ids differ"
    assert ta == ota, f"{what}: advantages differ\n new={ta}\n old={ota}"
    assert len(tw) == len(otw), f"{what}: weight count differs"
    for a, b in zip(tw, otw):
        assert torch.equal(a, b), f"{what}: token weights differ"


def _flat_weights(turns_r):
    n = len(turns_r)
    return [torch.full((len(r),), 1.0 / (len(r) * n)) for r in turns_r]


def test_backcompat_all_flags_off_bit_identical():
    units = _units()
    r_used = {id(u): float(u["em"]) for u in units}
    cfg = _cfg()
    assert (cfg.credit_mode, cfg.action_mask, cfg.hier_norm,
            cfg.use_behavior_ratio, cfg.gamma) == ("terminal", False, False, False, 1.0)

    (otp, otr, ota, otw, okept, olong, ogroups) = _legacy_train_step_block(
        units, r_used, cfg)

    cfg_flat = _cfg()
    cfg_flat.flat_turn_weight = True
    for tok in (None, FakeTok()):
        tp, tr, ta, tw, tbeh, meta = build_training_turns(units, r_used, cfg_flat,
                                                          tokenizer=tok)
        assert tw is None, ("with flat_turn_weight=True the legacy path must still "
                            "leave token weights to the micro loop")
        _assert_same((tp, tr, ta, _flat_weights(tr)), (otp, otr, ota, otw),
                     f"flags-off (tokenizer={type(tok).__name__})")
        assert meta["n_groups_kept"] == okept == 2
        assert meta["n_skipped_long"] == olong == 1
        assert meta["n_groups"] == ogroups == 3
        assert len(tbeh) == len(tp) and all(b is None for b in tbeh)
    assert len(otp) == 12 and okept == 2 and olong == 1
    print(f"  turns={len(otp)} kept_groups={okept} skipped_long={olong} "
          f"adv={[round(a, 4) for a in ota]}")


def test_backcompat_stats_do_not_change_numerics():
    units = _units()
    r_used = {id(u): float(u["em"]) for u in units}
    cfg = _cfg()
    a = build_training_turns(units, r_used, cfg, tokenizer=None)
    b = build_training_turns(units, r_used, cfg, tokenizer=FakeTok())
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
    assert len(a[3]) == len(b[3])
    for wa, wb in zip(a[3], b[3]):
        assert torch.allclose(wa, wb)
    assert b[5]["act_frac_n"] == len(b[0]) and 0.0 < b[5]["act_frac_sum"]
    assert b[5]["zero_action_turns"] == 1
    assert a[5]["act_frac_n"] == 0
    print(f"  action_tok_frac={b[5]['act_frac_sum'] / b[5]['act_frac_n']:.3f} "
          f"zero_action_turns={b[5]['zero_action_turns']}")


def test_synthetic_reward_path_also_identical():
    import random
    rng = random.Random(0)
    units = _units()
    r_used = {id(u): (1.0 if rng.random() < 0.5 else 0.0) for u in units}
    cfg = _cfg()
    cfg.flat_turn_weight = True
    otp, otr, ota, otw, *_ = _legacy_train_step_block(units, r_used, cfg)
    tp, tr, ta, tw, _b, _m = build_training_turns(units, r_used, cfg, tokenizer=FakeTok())
    assert tw is None
    _assert_same((tp, tr, ta, _flat_weights(tr)), (otp, otr, ota, otw), "synthetic")


def test_turn_credit_gamma1_reduces_to_broadcast():
    units = [{"episode_id": "A", "sample_idx": s, "em": em, "n_tool_calls": 1,
              "turns": [_turn(10 * s + 1, 30, 12), _turn(10 * s + 2, 30, 10),
                        _turn(10 * s + 3, 30, 9, kind="final")]}
             for s, em in enumerate([1, 0, 0, 1])]
    r_used = {id(u): float(u["em"]) for u in units}
    base = build_training_turns(units, r_used, _cfg(), tokenizer=FakeTok())
    turn = build_training_turns(units, r_used, _cfg(credit_mode="turn", gamma=1.0),
                                tokenizer=FakeTok())
    assert base[0] == turn[0] and base[1] == turn[1]
    for a, b in zip(base[2], turn[2]):
        assert abs(a - b) < 1e-12, (base[2], turn[2])
    assert turn[5]["adv_fallback_turns"] == 0
    print(f"  adv broadcast == per-turn: {[round(x, 4) for x in turn[2]]}")


def test_turn_credit_discount_and_end_alignment():
    units = [{"episode_id": "A", "sample_idx": 0, "em": 1, "n_tool_calls": 1,
              "turns": [_turn(1, 30, 12), _turn(2, 30, 10), _turn(3, 30, 9, kind="final")]},
             {"episode_id": "A", "sample_idx": 1, "em": 0, "n_tool_calls": 1,
              "turns": [_turn(4, 30, 10), _turn(5, 30, 9, kind="final")]}]
    r_used = {id(u): float(u["em"]) for u in units}
    tp, tr, ta, tw, _b, meta = build_training_turns(
        units, r_used, _cfg(credit_mode="turn", gamma=0.5), tokenizer=FakeTok())
    assert len(ta) == 5
    assert meta["adv_fallback_turns"] == 1
    ep_adv, _ = group_advantages(torch.tensor([1.0, 0.0]))
    assert abs(ta[0] - ep_adv[0].item()) < 1e-6
    assert ta[1] > 0 and ta[3] < 0 and ta[2] > 0 and ta[4] < 0
    print(f"  adv={[round(x, 4) for x in ta]} fallback_turns={meta['adv_fallback_turns']}")


def test_action_mask_drops_zero_action_turns_and_reweights():
    units = _units()
    r_used = {id(u): float(u["em"]) for u in units}
    base = build_training_turns(units, r_used, _cfg(), tokenizer=FakeTok())
    am = build_training_turns(units, r_used, _cfg(action_mask=True), tokenizer=FakeTok())
    assert len(am[0]) == len(base[0]) - 1, "the pure-CoT turn must be dropped"
    assert am[5]["zero_action_turns"] == 1
    n = len(am[0])
    n_masked = 0
    for w, r in zip(am[3], am[1]):
        assert w.shape == (len(r),)
        assert float(w.max()) <= (1.0 / (len(r) * n)) * (1 + 1e-6)
        n_masked += int(float((w > 0).sum()) < len(r))
    assert n_masked == n - 1, (n_masked, n)
    print(f"  turns {len(base[0])} -> {len(am[0])}, "
          f"trainable frac={am[5]['act_frac_sum'] / am[5]['act_frac_n']:.3f}")


def test_hier_norm_mass_is_per_problem_uniform():
    units = _units()
    r_used = {id(u): float(u["em"]) for u in units}
    tp, tr, ta, tw, _b, meta = build_training_turns(
        units, r_used, _cfg(hier_norm=True), tokenizer=FakeTok())
    assert tw is not None and len(tw) == len(tp)
    total = float(sum(float(w.sum()) for w in tw))
    assert abs(total - 1.0) < 1e-6, total
    tw2 = build_training_turns(units, r_used, _cfg(hier_norm=True, action_mask=True),
                               tokenizer=FakeTok())[3]
    t2 = float(sum(float(w.sum()) for w in tw2))
    assert abs(t2 - 1.0) < 1e-6, t2
    print(f"  Σw hier={total:.6f}  hier+mask={t2:.6f}")


def test_behavior_logprobs_are_passed_through():
    units = _units(beh=True)
    r_used = {id(u): float(u["em"]) for u in units}
    tp, tr, ta, tw, tbeh, _m = build_training_turns(units, r_used, _cfg(),
                                                    tokenizer=FakeTok())
    assert len(tbeh) == len(tp) and all(b is not None for b in tbeh)
    for b, r in zip(tbeh, tr):
        assert len(b) == len(r)
    print(f"  behavior_logprobs present on {len(tbeh)}/{len(tp)} turns")


class _StubTrainer:
    def __init__(self, **kw):
        self.cfg = _cfg(use_behavior_ratio=True, **kw)


def _call_behavior_olds(stub, olds, turns_beh, mb_r, mb_ix, beh):
    from kvskill.agentic.grpo_officeqa import OfficeqaAgenticTrainer
    return OfficeqaAgenticTrainer._behavior_olds(stub, olds, turns_beh, mb_r, mb_ix, beh)


def test_behavior_olds_replaces_old_logp_and_audits():
    stub = _StubTrainer(beh_ratio_cmax=2.0)
    mb_r, mb_ix = [[1, 2, 3], [4, 5]], [0, 1]
    olds = torch.full((5,), -1.0)
    turns_beh = [[-1.0, -1.0, -1.0], [-3.0, -3.0]]
    beh = {"n": 0, "sum": 0.0, "sq": 0.0, "max": 0.0, "clip": 0, "turns": 0}
    out = _call_behavior_olds(stub, olds, turns_beh, mb_r, mb_ix, beh)
    torch.testing.assert_close(out, torch.tensor([-1., -1., -1., -3., -3.]))
    assert beh["n"] == 5 and beh["clip"] == 2
    assert abs(beh["sum"] - (3 * 1.0 + 2 * 2.0)) < 1e-5
    assert abs(beh["max"] - torch.tensor(2.0).exp().item()) < 1e-4
    ess = (beh["sum"] ** 2) / beh["sq"] / beh["n"]
    assert 0.0 < ess <= 1.0 + 1e-6
    print(f"  w_beh mean={beh['sum'] / beh['n']:.3f} max={beh['max']:.2f} "
          f"clip_frac={beh['clip'] / beh['n']:.2f} ESS={ess:.3f}")


def test_behavior_olds_falls_back_when_absent_or_broken():
    stub = _StubTrainer()
    mb_r, mb_ix = [[1, 2, 3], [4, 5]], [0, 1]
    olds = torch.full((5,), -1.0)
    beh = {"n": 0, "sum": 0.0, "sq": 0.0, "max": 0.0, "clip": 0, "turns": 0}
    for turns_beh in ([None, None],
                      [[-1.0, -1.0], [-1.0, -1.0]],
                      [[-1.0, -1.0, float("nan")], [-1.0, -1.0]]):
        out = _call_behavior_olds(stub, olds, turns_beh, mb_r, mb_ix, beh)
        assert out is olds and beh["n"] == 0, turns_beh
    print("  fallback to single-step REINFORCE on missing/broken μ: OK")


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"PASS {f.__name__}")
    print(f"[test_agentic_credit_backcompat] {len(fns)} tests passed")


def test_default_now_gives_uniform_mass_per_rollout():
    units = _units()
    r_used = {id(u): float(u["em"]) for u in units}
    cfg = _cfg()
    tp, tr, ta, tw, tbeh, meta = build_training_turns(units, r_used, cfg,
                                                      tokenizer=FakeTok())
    assert tw is not None, "default must now emit explicit per-token weights"

    masses, seen = [], 0
    per_roll = meta.get("per_roll_T") or []
    if per_roll:
        for T in per_roll:
            masses.append(sum(float(tw[seen + t].sum()) for t in range(T)))
            seen += T
        assert max(masses) - min(masses) < 1e-6, (
            f"rollout masses are not uniform: {masses}")
    assert abs(sum(float(x.sum()) for x in tw) - 1.0) < 1e-5, "weights must sum to 1"


if __name__ == "__main__":
    main()
