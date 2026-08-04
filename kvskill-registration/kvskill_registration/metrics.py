"""Native-generation metrics."""

from __future__ import annotations

import re


def _toks(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def token_f1(pred: str, gold: str) -> float:
    p, g = _toks(pred), _toks(gold)
    if not p or not g:
        return 0.0
    n = 0
    for w in set(p):
        n += min(p.count(w), g.count(w))
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def rep_rate(text: str) -> float:
    t = _toks(text)
    if len(t) < 2:
        return 0.0
    return sum(t[i] == t[i - 1] for i in range(1, len(t))) / (len(t) - 1)
