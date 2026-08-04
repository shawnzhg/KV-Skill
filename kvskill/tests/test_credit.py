"""CPU unit tests for kvskill.agentic.credit (E1/E2 credit assignment)."""

import torch

from kvskill.agentic.credit import (
    ACTION_W_DEFAULT,
    action_spans,
    action_weights,
    hierarchical_token_weights,
    turn_returns,
)


class FakeTok:
    MAP = {"</think>": [900], "<tool_call>": [901], "</tool_call>": [902],
           "<answer>": [10, 11, 12], "</answer>": [13, 11, 12],
           "<plan>": [800], "</plan>": [801]}

    def encode(self, s, add_special_tokens=False):
        return list(self.MAP[s])


class FakeTokMulti(FakeTok):
    MAP = dict(FakeTok.MAP, **{"</think>": [7, 8], "<tool_call>": [5, 6],
                               "</tool_call>": [5, 9]})


ET, TO, TC = 900, 901, 902


def test_think_plus_tool():
    tok = FakeTok()
    ids = [1, 2, 3, ET, TO, 40, 41, 42, TC]
    assert action_spans(ids, tok) == [(0, 4, "think"), (4, 9, "tool")]


def test_think_plus_answer():
    tok = FakeTok()
    ids = [1, 2, ET, 10, 11, 12, 55, 13, 11, 12]
    assert action_spans(ids, tok) == [(0, 3, "think"), (3, 10, "final")]


def test_no_end_think_is_all_final():
    tok = FakeTok()
    ids = [1, 2, 3, 4]
    assert action_spans(ids, tok) == [(0, 4, "final")]
    w = action_weights(ids, tok)
    assert w.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_truncated_tool_call_runs_to_end():
    tok = FakeTok()
    ids = [1, ET, TO, 40, 41]
    assert action_spans(ids, tok) == [(0, 2, "think"), (2, 5, "tool")]


def test_text_between_and_after_tool_calls():
    tok = FakeTok()
    ids = [ET, 30, TO, 40, TC, 50, TO, 41, TC, 60]
    assert action_spans(ids, tok) == [
        (0, 1, "think"), (1, 2, "final"), (2, 5, "tool"),
        (5, 6, "final"), (6, 9, "tool"), (9, 10, "final")]


def test_spans_are_contiguous_and_cover_everything():
    tok = FakeTok()
    for ids in ([1, 2, ET, TO, 3, TC, 4], [ET], [1, 2, 3], [ET, TO, 1]):
        sp = action_spans(ids, tok)
        assert sp[0][0] == 0 and sp[-1][1] == len(ids)
        for (a, b), (c, _d) in zip([(s, e) for s, e, _ in sp[:-1]],
                                   [(s, e) for s, e, _ in sp[1:]]):
            assert b == c and a < b


def test_empty_response():
    assert action_spans([], FakeTok()) == []
    assert action_weights([], FakeTok()).numel() == 0


def test_multi_token_boundaries():
    tok = FakeTokMulti()
    ids = [1, 7, 8, 5, 6, 40, 5, 9, 99]
    assert action_spans(ids, tok) == [(0, 3, "think"), (3, 8, "tool"), (8, 9, "final")]


def test_optional_plan_markers():
    tok = FakeTok()
    ids = [1, ET, 800, 20, 801, TO, 40, TC]
    sp = action_spans(ids, tok, plan_markers=("<plan>", "</plan>"))
    assert sp == [(0, 2, "think"), (2, 5, "plan"), (5, 8, "tool")]


def test_weights_default_zero_thinking():
    tok = FakeTok()
    ids = [1, 2, 3, ET, TO, 40, 41, TC]
    w = action_weights(ids, tok)
    WT = ACTION_W_DEFAULT["think"]
    import pytest
    assert w.tolist() == pytest.approx([WT] * 4 + [1.0] * 4)
    assert int((w >= 1.0).sum()) == 4


def test_weights_think_ablation_and_plan():
    tok = FakeTok()
    ids = [1, ET, 800, 20, 801, TO, 40, TC]
    wm = dict(ACTION_W_DEFAULT, think=0.1)
    w = action_weights(ids, tok, wm, plan_markers=("<plan>", "</plan>"))
    torch.testing.assert_close(
        w, torch.tensor([0.1, 0.1, 0.3, 0.3, 0.3, 1.0, 1.0, 1.0]))


def test_weights_all_zero_when_only_thinking():
    tok = FakeTok()
    w = action_weights([1, 2, ET], tok)
    assert float(w.max()) <= ACTION_W_DEFAULT["think"] + 1e-6
    assert int((w >= 1.0).sum()) == 0


def test_turn_returns_terminal_gamma1():
    assert turn_returns([0.0, 0.0, 1.0], 1.0) == [1.0, 1.0, 1.0]
    assert turn_returns([0.0, 0.0, 0.0], 1.0) == [0.0, 0.0, 0.0]


def test_turn_returns_discounted():
    g = turn_returns([0.0, 0.0, 1.0], 0.5)
    assert [round(x, 6) for x in g] == [0.25, 0.5, 1.0]
    g = turn_returns([1.0, 0.0, 1.0], 0.5)
    assert [round(x, 6) for x in g] == [1.25, 0.5, 1.0]
    assert turn_returns([], 1.0) == []


def test_hier_weights_formula_and_total_mass():
    counts = [[4, 6], [10], [2, 2, 2], [5]]
    T = [len(c) for c in counts]
    hw = hierarchical_token_weights(2, 2, T, counts)
    assert hw[0][0] == 1.0 / (2 * 2 * 2 * 4)
    assert hw[1][0] == 1.0 / (2 * 2 * 1 * 10)
    assert hw[2][2] == 1.0 / (2 * 2 * 3 * 2)
    total = sum(c * w for cs, ws in zip(counts, hw) for c, w in zip(cs, ws))
    assert abs(total - 1.0) < 1e-9
    for cs, ws, ti in zip(counts, hw, T):
        for c, w in zip(cs, ws):
            assert abs(c * w - 1.0 / (2 * 2 * ti)) < 1e-9


def test_hier_weights_variable_group_size_and_zero_actions():
    counts = [[3], [4], [5]]
    hw = hierarchical_token_weights(2, [2, 1], [1, 1, 1], counts)
    assert hw[0][0] == 1.0 / (2 * 2 * 1 * 3)
    assert hw[2][0] == 1.0 / (2 * 1 * 1 * 5)
    assert hierarchical_token_weights(1, 1, [1], [[0]])[0][0] == 0.0


def test_hier_weights_rejects_misaligned_input():
    try:
        hierarchical_token_weights(2, 2, [1, 1, 1], [[1], [1], [1]])
    except AssertionError:
        return
    raise AssertionError("misaligned rollout count must be rejected")


def test_real_qwen_boundaries_if_available():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B")
    except Exception as exc:
        print(f"  [skip] real tokenizer unavailable: {type(exc).__name__}")
        return
    et = tok.encode("</think>", add_special_tokens=False)
    to = tok.encode("<tool_call>", add_special_tokens=False)
    tc = tok.encode("</tool_call>", add_special_tokens=False)
    ids = tok.encode("I should look at the file.", add_special_tokens=False) + et \
        + to + tok.encode("\n<function=glob>\n", add_special_tokens=False) + tc
    sp = action_spans(ids, tok)
    assert [t for _, _, t in sp] == ["think", "tool"], sp
    assert sp[0][1] == len(tok.encode("I should look at the file.",
                                      add_special_tokens=False)) + len(et)
    w = action_weights(ids, tok)
    assert float(w[:sp[0][1]].max()) <= ACTION_W_DEFAULT["think"] + 1e-6 \
        and float(w[sp[0][1]:].min()) == 1.0
    ids2 = tok.encode("done", add_special_tokens=False) + et + \
        tok.encode("<answer>42</answer>", add_special_tokens=False)
    assert [t for _, _, t in action_spans(ids2, tok)] == ["think", "final"]
    print("  [ok] real Qwen3.6-35B-A3B tokenizer: "
          f"</think>={et} <tool_call>={to} </tool_call>={tc}")


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"  PASS {f.__name__}")
    print(f"[test_credit] {len(fns)} tests passed (torch {torch.__version__})")


if __name__ == "__main__":
    main()
