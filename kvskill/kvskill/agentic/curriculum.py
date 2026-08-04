"""Learnable-frontier curriculum for the agentic GRPO trainers: a Beta-Binomial."""
from __future__ import annotations

import json
import os
from pathlib import Path

SCHEMA_VERSION = 1
STATE_NAME = "curriculum.json"

FRONTIER = "frontier"
HARD = "hard"
MASTERED = "mastered"
QUEUES = (FRONTIER, HARD, MASTERED)


def p_nondeg(p: float, G: int) -> float:
    if G < 2:
        return 0.0
    p = min(max(float(p), 0.0), 1.0)
    return 1.0 - p ** G - (1.0 - p) ** G


def _beta_pow_moment(a: float, b: float, G: int) -> float:
    out = 1.0
    for k in range(G):
        out *= (a + k) / (a + b + k)
    return out


def p_nondeg_predictive(alpha: float, beta: float, G: int) -> float:
    if G < 2:
        return 0.0
    return 1.0 - _beta_pow_moment(alpha, beta, G) - _beta_pow_moment(beta, alpha, G)


def parse_mix(spec, *, default=(0.8, 0.1, 0.1)) -> tuple:
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        parts = list(default)
    elif isinstance(spec, str):
        parts = [float(x) for x in spec.replace(" ", "").split(",") if x != ""]
    else:
        parts = [float(x) for x in spec]
    if len(parts) != 3:
        raise ValueError(f"curr_mix needs 3 comma-separated weights "
                         f"(frontier,hard,mastered), got {spec!r}")
    if any(w < 0 for w in parts):
        raise ValueError(f"curr_mix weights must be >= 0, got {spec!r}")
    s = sum(parts)
    if s <= 0:
        raise ValueError(f"curr_mix weights must not all be 0, got {spec!r}")
    return tuple(w / s for w in parts)


class LearnableFrontier:

    def __init__(self, item_ids, group_size, *, frontier_thresh=0.5, low=0.05,
                 high=0.95, mix=(0.8, 0.1, 0.1), a0=1.0, b0=1.0, rng=None,
                 predictive=False, state_path=None):
        import random
        self.ids = [str(x) for x in item_ids]
        self.G = int(group_size)
        self.thresh = float(frontier_thresh)
        self.low = float(low)
        self.high = float(high)
        self.mix = parse_mix(mix)
        self.a0 = float(a0)
        self.b0 = float(b0)
        self.predictive = bool(predictive)
        self.rng = rng if rng is not None else random.Random(0)
        self.state_path = Path(state_path) if state_path else None

        self.counts = {i: [0, 0] for i in self.ids}
        self.n_unknown = 0
        self.n_obs = 0
        self.saved_step = -1
        self._last = {}


    def alpha_beta(self, item_id) -> tuple:
        s, f = self.counts.get(str(item_id), (0, 0))
        return self.a0 + s, self.b0 + f

    def p_hat(self, item_id) -> float:
        a, b = self.alpha_beta(item_id)
        if a + b <= 0:
            return 0.5
        return a / (a + b)

    def raw_rate(self, item_id):
        s, f = self.counts.get(str(item_id), (0, 0))
        return (s / (s + f)) if (s + f) else None

    def n_seen(self, item_id) -> int:
        s, f = self.counts.get(str(item_id), (0, 0))
        return s + f

    def p_nondeg_of(self, item_id) -> float:
        a, b = self.alpha_beta(item_id)
        if self.predictive:
            return p_nondeg_predictive(a, b, self.G)
        return p_nondeg(a / (a + b), self.G)


    def queue_of(self, item_id) -> str:
        p = self.p_hat(item_id)
        if p <= self.low:
            return HARD
        if p >= self.high:
            return MASTERED
        if self.p_nondeg_of(item_id) >= self.thresh:
            return FRONTIER
        return HARD if p < 0.5 else MASTERED

    def queue_indices(self) -> dict:
        out = {q: [] for q in QUEUES}
        for i, iid in enumerate(self.ids):
            out[self.queue_of(iid)].append(i)
        return out


    def observe(self, item_id, success) -> None:
        iid = str(item_id)
        c = self.counts.get(iid)
        if c is None:
            self.n_unknown += 1
            return
        if float(success) >= 0.5:
            c[0] += 1
        else:
            c[1] += 1
        self.n_obs += 1

    def observe_many(self, item_id, outcomes) -> None:
        for o in outcomes:
            self.observe(item_id, o)

    def observe_units(self, units, *, id_key="episode_id", outcome_key="em") -> int:
        n = 0
        for u in units:
            iid = u.get(id_key)
            val = u.get(outcome_key)
            if iid is None or val is None:
                continue
            before = self.n_obs
            self.observe(iid, val)
            n += self.n_obs - before
        return n


    def sample_indices(self, n: int) -> list:
        N = len(self.ids)
        n = max(0, min(int(n), N))
        qidx = self.queue_indices()
        if n == 0:
            self._last = self._draw_stats([], qidx, None)
            return []
        if not qidx[FRONTIER]:
            picked = self.rng.sample(range(N), n)
            self._last = self._draw_stats(picked, qidx, None)
            return picked

        weights = self._effective_weights(qidx)
        pools = {q: list(v) for q, v in qidx.items()}
        picked = []
        for _ in range(n):
            avail = [(q, weights[q]) for q in QUEUES if pools[q]]
            if not avail:
                break
            tot = sum(w for _, w in avail)
            if tot <= 0:
                flat = [i for q, _ in avail for i in pools[q]]
                j = self.rng.randrange(len(flat))
                choice = flat[j]
                for q, _ in avail:
                    if choice in pools[q]:
                        pools[q].remove(choice)
                        break
                picked.append(choice)
                continue
            r = self.rng.random() * tot
            acc, q_sel = 0.0, avail[-1][0]
            for q, w in avail:
                acc += w
                if r < acc:
                    q_sel = q
                    break
            picked.append(pools[q_sel].pop(self.rng.randrange(len(pools[q_sel]))))
        self._last = self._draw_stats(picked, qidx, weights)
        return picked

    def _effective_weights(self, qidx) -> dict:
        raw = dict(zip(QUEUES, self.mix))
        live = {q: (raw[q] if qidx[q] else 0.0) for q in QUEUES}
        s = sum(live.values())
        if s <= 0:
            live = {q: (1.0 if qidx[q] else 0.0) for q in QUEUES}
            s = sum(live.values()) or 1.0
        return {q: live[q] / s for q in QUEUES}

    def composition(self, idxs) -> dict:
        out = {q: 0 for q in QUEUES}
        for i in idxs:
            out[self.queue_of(self.ids[i])] += 1
        return out

    def _draw_stats(self, picked, qidx, weights) -> dict:
        comp = self.composition(picked)
        w = weights if weights is not None else {q: 0.0 for q in QUEUES}
        return {"n_frontier": comp[FRONTIER], "n_hard": comp[HARD],
                "n_mastered": comp[MASTERED],
                "w_frontier": round(w[FRONTIER], 4), "w_hard": round(w[HARD], 4),
                "w_mastered": round(w[MASTERED], 4),
                "curr_fallback_uniform": int(weights is None and bool(picked))}


    def queue_report(self) -> dict:
        qidx = self.queue_indices()
        N = max(1, len(self.ids))
        out = {}
        for q in QUEUES:
            idxs = qidx[q]
            rates = [self.raw_rate(self.ids[i]) for i in idxs]
            rates = [r for r in rates if r is not None]
            out[f"{q}_size"] = len(idxs)
            out[f"{q}_share"] = round(len(idxs) / N, 4)
            out[f"sr_{q}"] = round(sum(rates) / len(rates), 4) if rates else -1.0
        return out

    def step_stats(self) -> dict:
        seen = [i for i in self.ids if self.n_seen(i) > 0]
        out = dict(self._last)
        out.update(self.queue_report())
        out["mean_p_hat"] = round(
            sum(self.p_hat(i) for i in self.ids) / max(1, len(self.ids)), 4)
        out["curr_items_seen"] = len(seen)
        out["curr_obs"] = self.n_obs
        return out


    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA_VERSION,
            "group_size": self.G,
            "priors": {"a0": self.a0, "b0": self.b0},
            "params": {"frontier_thresh": self.thresh, "low": self.low,
                       "high": self.high, "mix": list(self.mix),
                       "predictive": self.predictive},
            "n_obs": self.n_obs,
            "n_unknown": self.n_unknown,
            "step": self.saved_step,

            "items": {i: {"s": c[0], "f": c[1]}
                      for i, c in self.counts.items() if c[0] or c[1]},
        }

    def save(self, path=None, *, step=None) -> None:
        p = Path(path) if path else self.state_path
        if p is None:
            return
        if step is not None:
            self.saved_step = int(step)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1))
        os.replace(tmp, p)

    def load(self, path=None, *, strict=False) -> bool:
        p = Path(path) if path else self.state_path
        if p is None or not p.exists():
            return False
        try:
            d = json.loads(p.read_text())
        except Exception as e:
            if strict:
                raise
            print(f"[curriculum] unreadable state {p} ({e}); starting cold", flush=True)
            return False
        if int(d.get("schema", -1)) != SCHEMA_VERSION:
            msg = (f"[curriculum] schema {d.get('schema')} != {SCHEMA_VERSION} "
                   f"in {p}; starting cold")
            if strict:
                raise ValueError(msg)
            print(msg, flush=True)
            return False
        if int(d.get("group_size", self.G)) != self.G:
            print(f"[curriculum] group_size changed "
                  f"{d.get('group_size')} -> {self.G}; keeping the counts "
                  f"(P_nondeg is recomputed at the new G)", flush=True)
        n = 0
        for iid, c in (d.get("items") or {}).items():
            if iid in self.counts:
                self.counts[iid] = [int(c.get("s", 0)), int(c.get("f", 0))]
                n += 1
        self.n_obs = int(d.get("n_obs", sum(s + f for s, f in self.counts.values())))
        self.n_unknown = int(d.get("n_unknown", 0))
        self.saved_step = int(d.get("step", -1))
        print(f"[curriculum] loaded {p}: {n} items, {self.n_obs} outcomes "
              f"(saved after step {self.saved_step})", flush=True)
        return True


    @classmethod
    def from_cfg(cls, cfg, item_ids, *, rng=None, out_dir=None):
        if not getattr(cfg, "curriculum", False):
            return None
        path = getattr(cfg, "curr_state", "") or None
        if path is None and out_dir is not None:
            path = Path(out_dir) / STATE_NAME
        return cls(item_ids, int(getattr(cfg, "group_size", 1)),
                   frontier_thresh=float(getattr(cfg, "curr_frontier_thresh", 0.5)),
                   low=float(getattr(cfg, "curr_low", 0.05)),
                   high=float(getattr(cfg, "curr_high", 0.95)),
                   mix=parse_mix(getattr(cfg, "curr_mix", "0.8,0.1,0.1")),
                   rng=rng, state_path=path)


def degenerate_kind(rewards) -> str:
    vals = [float(r) for r in rewards]
    if not vals:
        return "zero"
    m = sum(vals) / len(vals)
    if m <= 0.0:
        return "zero"
    if m >= 1.0:
        return "one"
    return "tie"
