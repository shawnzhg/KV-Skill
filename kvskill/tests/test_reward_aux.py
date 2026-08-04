"""Contract for the SearchQA F1 tie-breaker (`reward_aux_w`)."""

import itertools

from kvskill.rl.rewards.searchqa import reward


def _item(*golds):
    return {"answers": list(golds)}


def _wrap(a):
    return f"reasoning here.\n\n<answer>{a}</answer>"


CASES = [
    ("Einstein", _item("Einstein")),
    ("Albert Einstein", _item("Einstein")),
    ("Einstein", _item("Albert Einstein")),
    ("Newton", _item("Einstein")),
    ("", _item("Einstein")),
    ("Risky Business", _item("Risky Business")),
]


def test_default_is_pure_em():
    for a, it in CASES:
        assert reward(_wrap(a), it) == reward(_wrap(a), it, aux_w=0.0)
        assert reward(_wrap(a), it) in (0.0, 1.0), "default reward must be 0/1 EM"


def test_metric_never_shaped():
    from kvskill.rl.tasks import SearchQATask

    for w in (0.0, 0.2, 0.5, 1.0):
        task = SearchQATask.__new__(SearchQATask)
        task.reward_aux_w = w
        for a, it in CASES:
            m = task.metric(_wrap(a), it)
            assert m in (0.0, 1.0), f"metric got shaped at aux_w={w}: {m}"
            assert m == reward(_wrap(a), it, aux_w=0.0)


def test_exact_match_always_strictly_best():
    it = _item("Einstein")
    for w in (0.01, 0.2, 0.5, 1.0):
        best = reward(_wrap("Einstein"), it, aux_w=w)
        for a, _ in CASES:
            if a == "Einstein":
                continue
            assert reward(_wrap(a), it, aux_w=w) < best, (
                f"aux_w={w}: wrong answer {a!r} scored >= the exact match")


def test_separates_on_entity_from_off_entity():
    it = _item("Einstein")
    w = 0.2
    on = reward(_wrap("Albert Einstein"), it, aux_w=w)
    off = reward(_wrap("Newton"), it, aux_w=w)
    assert on > off > -1e-9
    assert abs(off) < 1e-9, "an unrelated answer should stay at ~0"


def test_symmetric_between_over_and_under_answering():
    w = 0.2
    over = reward(_wrap("Albert Einstein"), _item("Einstein"), aux_w=w)
    under = reward(_wrap("Einstein"), _item("Albert Einstein"), aux_w=w)
    assert abs(over - under) < 1e-9, (
        "token-F1 is symmetric by construction; if this ever fails the "
        "docstring's 'cannot teach granularity' claim must be revisited")


def test_bounded():
    for w, (a, it) in itertools.product((0.0, 0.2, 1.0), CASES):
        r = reward(_wrap(a), it, aux_w=w)
        assert -1e-9 <= r <= 1.0 + 1e-9, f"reward {r} out of [0,1] at aux_w={w}"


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
    print(f"\n[test_reward_aux] {'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    sys.exit(1 if fails else 0)
