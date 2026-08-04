"""Regression test for the per-turn weight bias that made agentic RL diverge:."""

import torch


def _mass(turn_counts, advs, weights_per_turn):
    out, k = 0.0, 0
    for i, T in enumerate(turn_counts):
        m = sum(weights_per_turn[k + t] for t in range(T))
        out += advs[i] * m
        k += T
    return out


def _old_weights(turn_counts):
    n_seqs = sum(turn_counts)
    return [1.0 / n_seqs] * n_seqs


def _new_weights(turn_counts):
    n_roll = len(turn_counts)
    return [1.0 / (T * n_roll) for T in turn_counts for _ in range(T)]


ADV = [1.2, 0.4, -0.3, -1.3]


def test_old_weighting_has_nonzero_mass_when_turn_counts_correlate_with_reward():
    turns = [2, 2, 5, 5]
    bias = _mass(turns, ADV, _old_weights(turns))
    assert abs(bias) > 0.1, (
        f"expected a large negative bias, got {bias}; the test data no longer "
        f"reproduces the anti-correlation the bug feeds on")
    assert bias < 0, "with winners short and losers long the drift must push DOWN"


def test_new_weighting_cancels_exactly_for_any_turn_counts():
    for turns in ([2, 2, 5, 5], [1, 9, 3, 4], [7, 7, 7, 7], [1, 1, 1, 20]):
        bias = _mass(turns, ADV, _new_weights(turns))
        assert abs(bias) < 1e-12, f"turn counts {turns} left residual mass {bias}"


def test_equal_turn_counts_make_the_two_agree():
    turns = [3, 3, 3, 3]
    assert abs(_mass(turns, ADV, _old_weights(turns))) < 1e-12
    assert abs(_mass(turns, ADV, _new_weights(turns))) < 1e-12


def test_total_mass_is_normalised_the_same_way():
    for turns in ([2, 2, 5, 5], [1, 9, 3, 4]):
        assert abs(sum(_old_weights(turns)) - 1.0) < 1e-12
        assert abs(sum(_new_weights(turns)) - 1.0) < 1e-12


def test_matches_hierarchical_token_weights_for_one_group():
    from kvskill.agentic.credit import hierarchical_token_weights

    turns = [2, 3, 1]
    per_turn_counts = [[4] * T for T in turns]
    got = hierarchical_token_weights(1, [len(turns)], turns, per_turn_counts)
    for i, T in enumerate(turns):
        rollout_mass = sum(got[i][t] * per_turn_counts[i][t] for t in range(T))
        assert abs(rollout_mass - 1.0 / len(turns)) < 1e-12, (
            f"rollout {i} mass {rollout_mass} != 1/{len(turns)}")


def test_torch_path_shapes():
    turn_counts, tok = [2, 3], [[5, 7], [3, 4, 6]]
    n_roll = len(turn_counts)
    flat = [1.0 / (T * n_roll) for T in turn_counts for _ in range(T)]
    k, total = 0, 0.0
    for i, T in enumerate(turn_counts):
        share = 0.0
        for t in range(T):
            w = torch.full((tok[i][t],), flat[k] / tok[i][t])
            share += float(w.sum())
            k += 1
        assert abs(share - 1.0 / n_roll) < 1e-6, f"rollout {i} share {share}"
        total += share
    assert abs(total - 1.0) < 1e-6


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
    print(f"\n[test_rollout_weight_bias] "
          f"{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    sys.exit(1 if fails else 0)
