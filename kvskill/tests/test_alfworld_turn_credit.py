"""Contract for ALFWorld position-aligned turn credit (`credit_mode=turn`)."""

import torch

from kvskill.agentic.grpo_alfworld import _turn_position_advantages
from kvskill.rl.losses import group_advantages


def _group(spec):
    group, r_used = [], {}
    for won, rews in spec:
        u = {"turns": [{"fallback": False, "response_token_ids": [1, 2],
                        "env_reward": r} for r in rews]}
        group.append(u)
        r_used[id(u)] = float(won)
    ep, _ = group_advantages(torch.tensor([float(w) for w, _ in spec]))
    return group, r_used, [float(x) for x in ep]


def test_terminal_only_reduces_to_episode_advantage():
    spec = [(1.0, [0.0] * 5), (0.0, [0.0] * 7), (1.0, [0.0] * 6),
            (0.0, [0.0] * 5), (0.0, [0.0] * 8), (1.0, [0.0] * 6)]
    group, r_used, ep = _group(spec)
    meta = {"adv_fallback_turns": 0}
    out = _turn_position_advantages(group, r_used, 0.95, ep, meta)
    for j, (_, rews) in enumerate(spec):
        for ti in range(len(rews)):
            assert abs(out[(j, ti)] - ep[j]) < 1e-4, (
                f"rollout {j} turn {ti}: turn credit {out[(j, ti)]} != episode "
                f"{ep[j]} -- the gamma factor should cancel under standardisation")


def test_real_env_rewards_break_the_equivalence():
    spec = [(1.0, [0, 0, 0, 0, 0]), (1.0, [0, 1, 0, 0, 0]), (1.0, [1, 1, 0, 0, 0]),
            (0.0, [0, 0, 0, 0, 0]), (0.0, [0, 1, 0, 0, 0]), (0.0, [1, 1, 0, 0, 0])]
    group, r_used, ep = _group(spec)
    meta = {"adv_fallback_turns": 0}
    out = _turn_position_advantages(group, r_used, 0.95, ep, meta)
    early = [round(out[(j, 1)], 4) for j in range(6)]
    assert early != [round(e, 4) for e in ep], (
        "per-step env rewards did not change the advantage; turn credit is still "
        "a no-op and the arm would measure nothing")

    assert out[(2, 1)] > out[(0, 1)]
    assert out[(5, 1)] > out[(3, 1)]


def test_terminal_reward_still_lands_on_the_last_turn():
    spec = [(1.0, [0, 0, 0]), (0.0, [0, 0, 0])]
    group, r_used, ep = _group(spec)
    out = _turn_position_advantages(group, r_used, 0.95, ep,
                                    {"adv_fallback_turns": 0})
    assert out[(0, 2)] > out[(1, 2)], "winner must beat loser at the final turn"


def test_fallback_turns_are_counted():
    spec = [(1.0, [0, 0, 0, 0, 0, 0]), (0.0, [0, 0])]
    group, r_used, ep = _group(spec)
    meta = {"adv_fallback_turns": 0}
    out = _turn_position_advantages(group, r_used, 0.95, ep, meta)
    assert meta["adv_fallback_turns"] > 0
    assert abs(out[(0, 0)] - ep[0]) < 1e-4


def test_skips_fallback_turns_without_shifting_indices():
    u = {"turns": [{"fallback": True, "response_token_ids": [], "env_reward": 0.0},
                   {"fallback": False, "response_token_ids": [1], "env_reward": 1.0},
                   {"fallback": False, "response_token_ids": [1], "env_reward": 0.0}]}
    v = {"turns": [{"fallback": False, "response_token_ids": [1], "env_reward": 0.0},
                   {"fallback": False, "response_token_ids": [1], "env_reward": 0.0}]}
    r_used = {id(u): 1.0, id(v): 0.0}
    ep, _ = group_advantages(torch.tensor([1.0, 0.0]))
    out = _turn_position_advantages([u, v], r_used, 0.95,
                                    [float(ep[0]), float(ep[1])],
                                    {"adv_fallback_turns": 0})
    assert (0, 0) not in out, "the fallback turn must not receive an advantage"
    assert (0, 1) in out and (0, 2) in out, "real turns keep their original indices"


if __name__ == "__main__":
    import sys

    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS  {name}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL  {name}: {e}")
    print(f"\n[test_alfworld_turn_credit] "
          f"{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    sys.exit(1 if fails else 0)
