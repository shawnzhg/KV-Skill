"""Action-only verified replay for the agentic inner loop: builds per-turn."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

import torch

from kvskill.agentic.chat_protocol import _normalize_history_tool_calls, thinking_kwargs
from kvskill.agentic.credit import action_spans, boundary_ids


SERIALIZATIONS = ("action_only", "full_response", "masked_cot_prefix", "with_observation")


W_REPLAY_DEFAULT = {"tool": 1.0, "final": 1.0, "plan": 0.3, "think": 0.0,
                    "obs": 0.0, "response": 1.0, "other": 0.0}

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def template_ids(tokenizer, messages, tools, *, add_generation_prompt: bool = True):
    norm = _normalize_history_tool_calls(messages)
    ids = tokenizer.apply_chat_template(
        norm, tools=tools, tokenize=True,
        add_generation_prompt=add_generation_prompt, **thinking_kwargs())
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return list(ids)


def strip_cot(content: str) -> tuple[str, bool]:
    if _THINK_CLOSE in content:
        return content.split(_THINK_CLOSE)[-1].lstrip("\n"), True
    return content, False


def strip_history_cot(messages) -> tuple[list, int]:
    out, bad = [], 0
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant":
            c = m.get("content") or ""
            if c.strip():
                txt, ok = strip_cot(c)
                if not ok:
                    bad += 1
                m = dict(m, content=txt)
        out.append(m)
    return out, bad


def cot_tokens_in_prefix(prefix_ids, tokenizer) -> int:
    b = boundary_ids(tokenizer)
    close = b["end_think"]
    open_ = tuple(int(i) for i in tokenizer.encode(_THINK_OPEN, add_special_tokens=False))
    seq = list(prefix_ids)
    n, total = len(seq), 0
    i = 0
    while i < n:
        s = _find_sub(seq, open_, i)
        if s < 0:
            break
        e = _find_sub(seq, close, s + len(open_))
        if e < 0:
            e = n
        body = seq[s + len(open_):e]
        if body and tokenizer.decode(body).strip():
            total += len(body)
        i = e + len(close)
    return total


def merge_actions(spans, w) -> list:
    out: list[ReplayAction] = []
    cur = None
    for (a, b, ty) in spans:
        wt = float(w.get(ty, 0.0))
        if wt <= 0:
            if cur is not None:
                out.append(_close(cur))
                cur = None
            continue
        if cur is not None and cur[1] == a and abs(cur[2] - wt) < 1e-12:
            cur[1] = b
            cur[3][ty] = cur[3].get(ty, 0) + (b - a)
        else:
            if cur is not None:
                out.append(_close(cur))
            cur = [a, b, wt, {ty: b - a}]
    if cur is not None:
        out.append(_close(cur))
    return out


def _close(cur) -> ReplayAction:
    a, b, wt, kinds = cur
    kind = max(kinds.items(), key=lambda kv: kv[1])[0]
    return ReplayAction(kind, a, b, wt)


def _find_sub(seq, pat, start: int = 0) -> int:
    n, m = len(seq), len(pat)
    if m == 0 or m > n:
        return -1
    first = pat[0]
    for i in range(start, n - m + 1):
        if seq[i] == first and tuple(seq[i:i + m]) == pat:
            return i
    return -1


@dataclass(frozen=True)
class ReplayAction:
    kind: str
    start: int
    end: int
    weight: float

    @property
    def n_tokens(self) -> int:
        return self.end - self.start


@dataclass
class ReplayTurn:
    episode_id: str
    sample_idx: int
    turn: int
    prompt_ids: list
    target_ids: list
    actions: list
    em: float = 0.0
    f1: float = 0.0
    n_cot_removed: int = 0
    prefix_cot_tokens: int = 0

    @property
    def key(self):
        return (self.episode_id, self.sample_idx)

    @property
    def n_action_tokens(self) -> int:
        return sum(a.n_tokens for a in self.actions)

    def token_weights(self, scale: float = 1.0) -> torch.Tensor:
        w = torch.zeros(len(self.target_ids), dtype=torch.float32)
        for a in self.actions:
            if a.n_tokens > 0 and a.weight:
                w[a.start:a.end] = scale * a.weight / a.n_tokens
        return w


@dataclass
class ReplayCorpus:
    turns: list
    serialization: str
    w_map: dict
    stats: dict = field(default_factory=dict)
    source: str = ""


    @classmethod
    def from_jsonl(cls, path, *, min_em: float = 1.0, serialization: str = "action_only",
                   tokenizer=None, w_map: dict | None = None, min_f1: float | None = None,
                   max_seq_len: int = 0, plan_markers: tuple[str, str] | None = None,
                   use_system_noskill: bool = True, keep_think_close: bool = True,
                   max_turns: int = 0, selfcheck_pairs: int = 4):
        assert serialization in SERIALIZATIONS, \
            f"serialization must be one of {SERIALIZATIONS}, got {serialization!r}"
        assert tokenizer is not None, "ReplayCorpus needs the backbone tokenizer"
        paths = [path] if isinstance(path, str) else list(path)
        units = []
        for p in paths:
            with open(p) as f:
                for line in f:
                    if line.strip():
                        units.append(json.loads(line))

        w = dict(W_REPLAY_DEFAULT)
        if serialization == "with_observation" and (w_map or {}).get("obs") is None:
            w["obs"] = 1.0
        w.update({k: float(v) for k, v in (w_map or {}).items() if v is not None})

        kept = []
        for u in units:
            ok = float(u.get("em", 0)) >= min_em
            if not ok and min_f1 is not None:
                ok = float(u.get("f1", 0.0)) >= min_f1
            if ok:
                kept.append(u)

        st = {"n_units_total": len(units), "n_units_em1": sum(int(u.get("em", 0)) for u in units),
              "n_kept": len(kept), "n_turns_seen": 0, "n_turns": 0,
              "dropped_fallback": 0, "dropped_no_think": 0, "dropped_no_action": 0,
              "dropped_unstrippable": 0, "dropped_long": 0, "dropped_no_obs": 0,
              "n_actions": 0, "actions_by_type": {}, "tokens_by_type": {},
              "target_tokens": 0, "prompt_tokens": 0, "cot_tokens_removed": 0,
              "prefix_cot_tokens": 0, "prefix_cot_tokens_max": 0,
              "selfcheck_pairs": 0}

        turns = cls._build(kept, tokenizer, serialization=serialization, w=w,
                           max_seq_len=max_seq_len, plan_markers=plan_markers,
                           use_system_noskill=use_system_noskill,
                           keep_think_close=keep_think_close, stats=st,
                           selfcheck_pairs=selfcheck_pairs)
        if max_turns and len(turns) > max_turns:
            turns = turns[:max_turns]
        st["n_turns"] = len(turns)
        st["n_episodes"] = len({t.key for t in turns})
        st["mean_actions_per_episode"] = (st["n_actions"] / max(1, st["n_episodes"]))
        return cls(turns=turns, serialization=serialization, w_map=w, stats=st,
                   source=",".join(paths))

    @staticmethod
    def _build(units, tok, *, serialization, w, max_seq_len, plan_markers,
               use_system_noskill, keep_think_close, stats, selfcheck_pairs):
        strip = serialization in ("action_only", "with_observation")
        end_think = boundary_ids(tok)["end_think"]
        out = []
        for u in units:
            msgs = u.get("messages")
            tools = u.get("tool_schemas")
            sys_noskill = u.get("system_noskill")
            if not msgs or tools is None:
                raise ValueError(
                    f"unit {u.get('episode_id')} lacks messages/tool_schemas — the "
                    "teacher collect must run with --record_messages")
            if use_system_noskill and sys_noskill is None:
                raise ValueError(
                    f"unit {u.get('episode_id')} lacks system_noskill — rerun the "
                    "teacher collect with --skill_file … --record_messages")
            base = ([dict(msgs[0], content=sys_noskill)] + list(msgs[1:])
                    if use_system_noskill else list(msgs))

            turn_recs = u.get("turns") or []
            for ti, t in enumerate(turn_recs):
                stats["n_turns_seen"] += 1
                resp = list(t.get("response_token_ids") or [])
                if t.get("fallback") or not resp:
                    stats["dropped_fallback"] += 1
                    continue
                nb = t.get("n_msgs_before")
                if nb is None:
                    raise ValueError("turn lacks n_msgs_before — stale collect format")


                if stats["selfcheck_pairs"] < selfcheck_pairs:
                    rec = list(t.get("prompt_token_ids") or [])
                    if rec:
                        rebuilt = template_ids(tok, msgs[:nb], tools)
                        if rebuilt != rec:
                            k = next((i for i, (a, b) in enumerate(zip(rebuilt, rec))
                                      if a != b), min(len(rebuilt), len(rec)))
                            raise AssertionError(
                                f"TEMPLATE SELF-CHECK FAILED ep={u.get('episode_id')} "
                                f"turn={ti}: offline teacher prompt != server-recorded "
                                f"({len(rebuilt)} vs {len(rec)} toks, first diff @ {k})")
                        stats["selfcheck_pairs"] += 1


                hist = base[:nb]
                if strip:
                    hist, bad = strip_history_cot(hist)
                    if bad:
                        stats["dropped_unstrippable"] += 1
                        continue
                prompt_ids = template_ids(tok, hist, tools)


                spans = action_spans(resp, tok, plan_markers=plan_markers)
                if serialization == "full_response":
                    target = resp
                    acts = [ReplayAction("response", 0, len(resp),
                                         float(w.get("response", 1.0)))]
                    n_cot = 0
                elif serialization == "masked_cot_prefix":
                    target = resp
                    acts = merge_actions(spans, w)
                    n_cot = 0
                else:
                    if not spans or spans[0][2] != "think":

                        stats["dropped_no_think"] += 1
                        continue
                    cut = spans[0][1] - (len(end_think) if keep_think_close else 0)
                    n_cot = cut
                    target = resp[cut:]
                    acts = merge_actions([(a - cut, b - cut, ty)
                                          for (a, b, ty) in spans[1:]], w)
                    if acts and keep_think_close:

                        f = acts[0]
                        acts[0] = ReplayAction(f.kind, 0, f.end, f.weight)
                    if serialization == "with_observation":
                        obs = ReplayCorpus._observation_ids(
                            base, turn_recs, ti, nb, tok, tools, strip=strip,
                            action_tail=target)
                        if obs is None:
                            stats["dropped_no_obs"] += 1
                        else:
                            s = len(target)
                            target = target + obs
                            wt = float(w.get("obs", 0.0))
                            if wt > 0 and obs:
                                acts.append(ReplayAction("obs", s, len(target), wt))
                if not acts:
                    stats["dropped_no_action"] += 1
                    continue
                if max_seq_len and len(prompt_ids) + len(target) > max_seq_len:
                    stats["dropped_long"] += 1
                    continue

                pc = cot_tokens_in_prefix(prompt_ids, tok)
                rt = ReplayTurn(episode_id=str(u.get("episode_id")),
                                sample_idx=int(u.get("sample_idx", 0)), turn=ti,
                                prompt_ids=prompt_ids, target_ids=list(target),
                                actions=acts, em=float(u.get("em", 0.0)),
                                f1=float(u.get("f1", 0.0)), n_cot_removed=n_cot,
                                prefix_cot_tokens=pc)
                out.append(rt)
                stats["n_actions"] += len(acts)
                stats["target_tokens"] += len(target)
                stats["prompt_tokens"] += len(prompt_ids)
                stats["cot_tokens_removed"] += n_cot
                stats["prefix_cot_tokens"] += pc
                stats["prefix_cot_tokens_max"] = max(stats["prefix_cot_tokens_max"], pc)
                for a in acts:
                    stats["actions_by_type"][a.kind] = \
                        stats["actions_by_type"].get(a.kind, 0) + 1
                    stats["tokens_by_type"][a.kind] = \
                        stats["tokens_by_type"].get(a.kind, 0) + a.n_tokens
        return out

    @staticmethod
    def _observation_ids(base_msgs, turn_recs, ti, nb, tok, tools, *, strip, action_tail):
        nxt = (turn_recs[ti + 1].get("n_msgs_before") if ti + 1 < len(turn_recs)
               else len(base_msgs))
        if nxt is None or nxt <= nb + 1:
            return None
        msgs = base_msgs
        if strip:
            msgs, _bad = strip_history_cot(base_msgs[:nxt])
        a_assist = template_ids(tok, msgs[:nb + 1], tools, add_generation_prompt=False)
        a_obs = template_ids(tok, msgs[:nxt], tools, add_generation_prompt=False)
        if a_obs[:len(a_assist)] != a_assist:
            return None
        obs = a_obs[len(a_assist):]
        if not obs:
            return None
        if action_tail and not tok.decode(action_tail[-1:]).endswith("\n"):
            obs = list(tok.encode("\n", add_special_tokens=False)) + obs
        return obs


    def __len__(self):
        return len(self.turns)

    @property
    def n_actions(self) -> int:
        return sum(len(t.actions) for t in self.turns)

    def sample_batch(self, rng: random.Random, n_actions: int) -> list:
        if not self.turns or n_actions <= 0:
            return []
        idx = list(range(len(self.turns)))
        rng.shuffle(idx)
        out, got = [], 0
        for i in idx:
            out.append(self.turns[i])
            got += len(self.turns[i].actions)
            if got >= n_actions:
                break
        return out

    def make_batch(self, turns):
        if not turns:
            return [], [], []
        per_ep = {}
        for t in turns:
            per_ep[t.key] = per_ep.get(t.key, 0) + len(t.actions)
        N = len(per_ep)
        prompts, targets, weights = [], [], []
        for t in turns:
            scale = 1.0 / (N * max(1, per_ep[t.key]))
            prompts.append(t.prompt_ids)
            targets.append(t.target_ids)
            weights.append(t.token_weights(scale))
        return prompts, targets, weights


    def split_anchor(self, frac: float = 0.0, *, seed: int = 42, max_turns: int = 0):
        if frac <= 0 or not self.turns:
            return self, None
        ids = sorted({t.episode_id for t in self.turns})
        rng = random.Random(seed)
        rng.shuffle(ids)
        n = max(1, int(round(len(ids) * float(frac))))
        hold = set(ids[:n])
        tr = [t for t in self.turns if t.episode_id not in hold]
        an = [t for t in self.turns if t.episode_id in hold]
        if max_turns and len(an) > max_turns:
            an = an[:max_turns]
        mk = lambda ts, tag: ReplayCorpus(
            turns=ts, serialization=self.serialization, w_map=self.w_map,
            stats=dict(self.stats, split=tag, n_turns=len(ts),
                       n_episodes=len({x.key for x in ts}),
                       n_actions=sum(len(x.actions) for x in ts)),
            source=self.source)
        return mk(tr, "train"), mk(an, "anchor")


    def summary(self) -> dict:
        s = dict(self.stats)
        s.update(serialization=self.serialization,
                 n_turns=len(self.turns), n_actions=self.n_actions,
                 n_episodes=len({t.key for t in self.turns}),
                 w_map={k: v for k, v in sorted(self.w_map.items())})
        return s

    def report(self) -> str:
        s = self.summary()
        return ("[replay] {ser} units={n_units_total} kept={n_kept} "
                "turns={n_turns} episodes={n_episodes} actions={n_actions} "
                "(" + f"{s['n_actions'] / max(1, s['n_episodes']):.2f}/episode, "
                "{by_type}) target_tok={target_tokens} prompt_tok={prompt_tokens} "
                "cot_removed={cot_tokens_removed} prefix_cot={prefix_cot_tokens} "
                "(max {prefix_cot_tokens_max}) dropped=fallback:{dropped_fallback}/"
                "nothink:{dropped_no_think}/noaction:{dropped_no_action}/"
                "unstrippable:{dropped_unstrippable}/long:{dropped_long}").format(
            ser=s["serialization"], by_type=dict(sorted(s["actions_by_type"].items())),
            **{k: s.get(k, 0) for k in
               ("n_units_total", "n_kept", "n_turns", "n_episodes", "n_actions",
                "target_tokens", "prompt_tokens", "cot_tokens_removed",
                "prefix_cot_tokens", "prefix_cot_tokens_max", "dropped_fallback",
                "dropped_no_think", "dropped_no_action", "dropped_unstrippable",
                "dropped_long")})


def verify_teacher_prompts(units, tokenizer, *, limit: int = 8) -> int:
    n = 0
    for u in units:
        for t in u.get("turns") or []:
            rec = list(t.get("prompt_token_ids") or [])
            if not rec or t.get("fallback"):
                continue
            rebuilt = template_ids(tokenizer, u["messages"][:t["n_msgs_before"]],
                                   u["tool_schemas"])
            assert rebuilt == rec, (
                f"offline prompt != server prompt (ep={u.get('episode_id')}, "
                f"{len(rebuilt)} vs {len(rec)} toks)")
            n += 1
            if n >= limit:
                return n
    return n


def main():
    import argparse
    ap = argparse.ArgumentParser(description="build + report a verified replay corpus")
    ap.add_argument("--traj", required=True, nargs="+")
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--serialization", default="action_only", choices=list(SERIALIZATIONS))
    ap.add_argument("--min_em", type=float, default=1.0)
    ap.add_argument("--max_seq_len", type=int, default=0)
    ap.add_argument("--anchor_frac", type=float, default=0.0)
    ap.add_argument("--json_out", default="")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    c = ReplayCorpus.from_jsonl(a.traj, min_em=a.min_em, serialization=a.serialization,
                                tokenizer=tok, max_seq_len=a.max_seq_len)
    print(c.report(), flush=True)
    if a.anchor_frac > 0:
        tr, an = c.split_anchor(a.anchor_frac, seed=42)
        print(f"[replay] D_anchor: turns={len(an)} actions={an.n_actions} "
              f"| train turns={len(tr)} actions={tr.n_actions}", flush=True)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(c.summary(), f, indent=2)


if __name__ == "__main__":
    main()
