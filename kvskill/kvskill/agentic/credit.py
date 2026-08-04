"""Credit assignment for agentic GRPO: turn-boundary action masks, per-type."""
from __future__ import annotations

import weakref

import torch


ACTION_W_DEFAULT = {"tool": 1.0, "final": 1.0, "plan": 0.3, "think": 0.1, "other": 0.0}


_END_THINK = "</think>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"

try:
    _BOUNDARY_CACHE: "weakref.WeakKeyDictionary[object, dict]" = weakref.WeakKeyDictionary()
except TypeError:
    _BOUNDARY_CACHE = {}
_BOUNDARY_CACHE_BYID: dict[int, dict] = {}


def _encode(tok, s: str) -> tuple[int, ...]:
    ids = tok.encode(s, add_special_tokens=False)
    return tuple(int(i) for i in ids)


def boundary_ids(tok) -> dict:
    try:
        hit = _BOUNDARY_CACHE.get(tok)
    except TypeError:
        hit = _BOUNDARY_CACHE_BYID.get(id(tok))
    if hit is not None:
        return hit
    b = {
        "end_think": _encode(tok, _END_THINK),
        "tool_open": _encode(tok, _TOOL_OPEN),
        "tool_close": _encode(tok, _TOOL_CLOSE),
    }
    try:
        _BOUNDARY_CACHE[tok] = b
    except TypeError:
        _BOUNDARY_CACHE_BYID[id(tok)] = b
    return b


def _find(seq, pat, start: int = 0) -> int:
    n, m = len(seq), len(pat)
    if m == 0 or m > n:
        return -1
    first = pat[0]
    for i in range(start, n - m + 1):
        if seq[i] == first and tuple(seq[i:i + m]) == pat:
            return i
    return -1


def action_spans(resp_ids, tok, *, plan_markers: tuple[str, str] | None = None):
    seq = list(resp_ids)
    T = len(seq)
    if T == 0:
        return []
    b = boundary_ids(tok)
    et, to, tc = b["end_think"], b["tool_open"], b["tool_close"]

    spans: list[tuple[int, int, str]] = []
    i = _find(seq, et) if et else -1
    if i < 0:

        cursor = 0
    else:
        cursor = i + len(et)
        spans.append((0, cursor, "think"))

    blocks = [(to, tc, "tool")]
    if plan_markers is not None:
        blocks.append((_encode(tok, plan_markers[0]), _encode(tok, plan_markers[1]), "plan"))

    while cursor < T:
        best = None
        for (op, cl, typ) in blocks:
            if not op:
                continue
            s = _find(seq, op, cursor)
            if s >= 0 and (best is None or s < best[0]):
                best = (s, op, cl, typ)
        if best is None:
            spans.append((cursor, T, "final"))
            break
        s, op, cl, typ = best
        if s > cursor:
            spans.append((cursor, s, "final"))
        e = _find(seq, cl, s + len(op)) if cl else -1
        if e < 0:
            spans.append((s, T, typ))
            break
        spans.append((s, e + len(cl), typ))
        cursor = e + len(cl)
    return spans


def action_weights(resp_ids, tok, w_map=None, *, plan_markers=None) -> torch.Tensor:
    w_map = ACTION_W_DEFAULT if w_map is None else w_map
    T = len(resp_ids)
    w = torch.zeros(T, dtype=torch.float32)
    for (a, b, typ) in action_spans(resp_ids, tok, plan_markers=plan_markers):
        v = float(w_map.get(typ, 0.0))
        if v:
            w[a:b] = v
    return w


def turn_returns(turn_rewards, gamma: float) -> list[float]:
    g = 0.0
    out = [0.0] * len(turn_rewards)
    for t in range(len(turn_rewards) - 1, -1, -1):
        g = float(turn_rewards[t]) + gamma * g
        out[t] = g
    return out


def hierarchical_token_weights(n_problems, group_size, turn_counts,
                               per_turn_action_counts) -> list[list[float]]:
    gs = ([int(group_size)] * int(n_problems) if isinstance(group_size, int)
          else [int(x) for x in group_size])
    assert len(gs) == int(n_problems), "group_size must be an int or one entry per problem"
    n_roll = sum(gs)
    assert len(turn_counts) == n_roll == len(per_turn_action_counts), (
        f"turn_counts/per_turn_action_counts must cover all {n_roll} rollouts "
        f"(got {len(turn_counts)}/{len(per_turn_action_counts)})")

    prob_of_roll: list[int] = []
    for x, g in enumerate(gs):
        prob_of_roll += [x] * g

    out: list[list[float]] = []
    X = max(1, int(n_problems))
    for i, counts in enumerate(per_turn_action_counts):
        Gx = max(1, gs[prob_of_roll[i]])
        Ti = max(1, int(turn_counts[i]))
        out.append([(1.0 / (X * Gx * Ti * a) if a else 0.0) for a in counts])
    return out


if __name__ == "__main__":
    import importlib.util as _ilu
    import pathlib as _pl
    _p = _pl.Path(__file__).resolve().parents[2] / "tests" / "test_credit.py"
    _spec = _ilu.spec_from_file_location("_kvskill_test_credit", _p)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.main()
