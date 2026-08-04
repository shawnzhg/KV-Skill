"""CPU unit tests for kvskill.agentic.replay (action-only verified replay)."""

import json
import os
import re
import tempfile

import torch

from kvskill.agentic.replay import (
    SERIALIZATIONS,
    ReplayAction,
    ReplayCorpus,
    ReplayTurn,
    cot_tokens_in_prefix,
    strip_cot,
    strip_history_cot,
    template_ids,
    verify_teacher_prompts,
)

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
_REL = "runs/agentic_vllm/officeqa/kvskill-teacher-35b/traj_teacher.jsonl"


REAL_TRAJ = next((p for p in (os.path.join(_REPO, _REL),
                              os.path.join(os.environ.get("KVSKILL_ROOT", _REPO), _REL))
                  if os.path.exists(p)), os.path.join(_REPO, _REL))


_SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
             "</tool_call>", "<function=", "</function>", "<answer>", "</answer>",
             "<tool_response>", "</tool_response>"]
_SPEC_SPLIT = re.compile("(" + "|".join(re.escape(s) for s in _SPECIALS) + ")")
_WORD = re.compile(r"\s+|\S+")


class FakeChatTok:

    def __init__(self):
        self._i2s, self._s2i = [], {}
        for s in _SPECIALS:
            self._id(s)

    def _id(self, piece):
        j = self._s2i.get(piece)
        if j is None:
            j = len(self._i2s)
            self._i2s.append(piece)
            self._s2i[piece] = j
        return j

    def encode(self, s, add_special_tokens=False):
        out = []
        for part in _SPEC_SPLIT.split(s):
            if not part:
                continue
            if part in self._s2i and part in _SPECIALS:
                out.append(self._id(part))
            else:
                out += [self._id(p) for p in _WORD.findall(part)]
        return out

    def decode(self, ids, **kw):
        return "".join(self._i2s[int(i)] for i in ids)


    def _render(self, messages, tools, add_generation_prompt):
        out = []
        if messages and messages[0].get("role") == "system":
            out.append("<|im_start|>system\n# Tools\n" + json.dumps(
                [t["function"]["name"] for t in (tools or [])]) + "\n"
                + (messages[0].get("content") or "") + "<|im_end|>\n")
            messages = messages[1:]
        for m in messages:
            role, content = m.get("role"), (m.get("content") or "")
            if role == "user":
                out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "tool":
                out.append(f"<|im_start|>user\n<tool_response>\n{content}"
                           "\n</tool_response><|im_end|>\n")
            elif role == "assistant":
                reasoning = ""
                if "</think>" in content:
                    reasoning = content.split("</think>")[0].rstrip("\n") \
                        .split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
                out.append("<|im_start|>assistant\n<think>\n" + reasoning.strip()
                           + "\n</think>\n\n" + content)
                for tc in (m.get("tool_calls") or []):
                    fn = tc.get("function") or tc
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args or "{}")
                    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n"
                                   for k, v in args.items())
                    sep = "\n\n" if content.strip() else ""
                    out.append(f"{sep}<tool_call>\n<function={fn['name']}>\n"
                               f"{body}</function>\n</tool_call>")
                out.append("<|im_end|>\n")
            else:
                raise ValueError(role)
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n<think>\n")
        return "".join(out)

    def apply_chat_template(self, messages, tools=None, tokenize=True,
                            add_generation_prompt=True, **kw):
        s = self._render(messages, tools, add_generation_prompt)
        return self.encode(s) if tokenize else s


TOOLS = [{"type": "function",
          "function": {"name": "grep", "description": "d",
                       "parameters": {"type": "object",
                                      "properties": {"pattern": {"type": "string"}},
                                      "required": ["pattern"]}}}]
COT1 = "I must first grep the bulletin for the 1952 table."
COT2 = "The table says 2502 and 1200 so the difference is 1302."
ACT1 = "<tool_call>\n<function=grep>\n<parameter=pattern>\n1952\n</parameter>\n</function>\n</tool_call>"
ACT2 = "<answer>1302</answer>"
OBS = "row 42: | 2502 | 3/18/53 |"


def _unit(tok, *, em=1, episode_id="UID0001", sample_idx=0, with_final=True):
    msgs = [{"role": "system", "content": "SYSTEM WITH SKILL TEXT"},
            {"role": "user", "content": "## Question\nWhat is the difference?"},
            {"role": "assistant", "content": COT1 + "</think>",
             "tool_calls": [{"id": "call_0", "type": "function",
                             "function": {"name": "grep",
                                          "arguments": {"pattern": "1952"}}}]},
            {"role": "tool", "tool_call_id": "call_0", "content": OBS},
            {"role": "assistant", "content": COT2 + "</think>\n\n" + ACT2}]
    if not with_final:
        msgs = msgs[:3]
    turns = []
    for nb, resp_text in ((2, COT1 + "</think>\n\n" + ACT1 + "<|im_end|>"),
                          (4, COT2 + "</think>\n\n" + ACT2 + "<|im_end|>")):
        if nb == 4 and not with_final:
            break
        p = template_ids(tok, msgs[:nb], TOOLS)
        r = tok.encode(resp_text)
        turns.append({"prompt_token_ids": p, "response_token_ids": r,
                      "n_prompt": len(p), "n_resp": len(r), "fallback": False,
                      "n_msgs_before": nb, "tool_ok": nb == 2,
                      "n_tool_calls_turn": int(nb == 2), "is_final": nb == 4})
    return {"em": em, "f1": float(em), "final_answer": "1302", "fail_reason": "",
            "n_tool_calls": 1, "tool_names": ["grep"], "turns": turns,
            "messages": msgs, "system_noskill": "SYSTEM NO SKILL",
            "tool_schemas": TOOLS, "episode_id": episode_id,
            "sample_idx": sample_idx, "n_turns": len(turns),
            "n_train_turns": len(turns)}


def _write(units):
    d = tempfile.mkdtemp(prefix="kvskill_replay_")
    p = os.path.join(d, "traj.jsonl")
    with open(p, "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    return p


def _corpus(tok, mode, units=None, **kw):
    units = units or [_unit(tok)]
    return ReplayCorpus.from_jsonl(_write(units), serialization=mode,
                                   tokenizer=tok, **kw)


def test_fake_template_keeps_history_cot():
    tok = FakeChatTok()
    u = _unit(tok)
    pre = template_ids(tok, u["messages"][:4], TOOLS)
    assert COT1.split()[0] in tok.decode(pre)
    assert cot_tokens_in_prefix(pre, tok) > 0
    assert verify_teacher_prompts([u], tok, limit=4) == 2
    print(f"  teacher prefix carries {cot_tokens_in_prefix(pre, tok)} CoT tokens")


def test_strip_cot_matches_template_split():
    assert strip_cot("reason</think>\n\nact") == ("act", True)
    assert strip_cot("reason</think>") == ("", True)
    assert strip_cot("no marker at all") == ("no marker at all", False)
    msgs = [{"role": "assistant", "content": "r</think>a"},
            {"role": "tool", "content": "obs"},
            {"role": "assistant", "content": "truncated cot"}]
    out, bad = strip_history_cot(msgs)
    assert [m.get("content") for m in out] == ["a", "obs", "truncated cot"]
    assert bad == 1, "an assistant turn with no </think> is UNSTRIPPABLE"


def test_cot_tokens_in_prefix_ignores_empty_shell():
    tok = FakeChatTok()
    empty = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\nhi<|im_end|>\n")
    assert cot_tokens_in_prefix(empty, tok) == 0
    full = tok.encode("<|im_start|>assistant\n<think>\nsecret plan\n</think>\n\nhi")
    assert cot_tokens_in_prefix(full, tok) > 0


def test_b1_full_response_is_todays_behaviour():
    tok = FakeChatTok()
    u = _unit(tok)
    c = _corpus(tok, "full_response", [u])
    assert len(c) == 2
    for t, rec in zip(c.turns, u["turns"]):
        assert t.target_ids == rec["response_token_ids"], "B1 target = whole response"
        assert len(t.actions) == 1 and t.actions[0].kind == "response"
        assert t.actions[0].weight == 1.0
        assert "SYSTEM NO SKILL" in tok.decode(t.prompt_ids)
    assert c.turns[0].prefix_cot_tokens == 0
    assert c.turns[1].prefix_cot_tokens > 0, "B1 keeps the oracle CoT in the prefix"
    assert c.stats["prefix_cot_tokens"] > 0
    print(f"  B1 targets={[len(t.target_ids) for t in c.turns]} "
          f"prefix_cot={[t.prefix_cot_tokens for t in c.turns]}")


def test_b1l_masked_cot_prefix_keeps_cot_but_zero_weight():
    tok = FakeChatTok()
    c = _corpus(tok, "masked_cot_prefix")
    ET = tok.encode("</think>")[0]
    assert c.turns[1].prefix_cot_tokens > 0, "B1L is the LEAKAGE diagnostic: CoT stays"
    assert c.stats["prefix_cot_tokens"] == _corpus(tok, "full_response").stats[
        "prefix_cot_tokens"], "B1L prefixes are identical to B1's"
    for t, rec in zip(c.turns, _unit(tok)["turns"]):
        assert t.target_ids == rec["response_token_ids"], "B1L target = whole response"
        assert ET in t.target_ids
        w = t.token_weights()
        k = t.target_ids.index(ET)
        assert float(w[:k].sum()) == 0.0, "CoT tokens must carry loss weight 0"
        assert float(w[k:].sum()) > 0.0
        assert all(a.kind != "think" for a in t.actions)
    print(f"  B1L masked-CoT tokens={[t.target_ids.index(ET) for t in c.turns]}")


def test_b2_action_only_target_structure():
    tok = FakeChatTok()
    c = _corpus(tok, "action_only")
    ET = tok.encode("</think>")[0]
    assert len(c) == 2
    t0, t1 = c.turns
    assert t0.target_ids[0] == ET and t1.target_ids[0] == ET
    assert tok.decode(t0.target_ids).startswith("</think>\n\n<tool_call>")
    assert "<answer>1302</answer>" in tok.decode(t1.target_ids)
    assert [a.kind for a in t0.actions] == ["tool"]
    assert [a.kind for a in t1.actions] == ["final"]
    for t in c.turns:
        assert all(a.n_tokens >= 1 for a in t.actions)
        assert t.actions[0].start == 0, "the retained </think> joins action #1"
        assert t.n_cot_removed > 0
    print(f"  B2 targets={[len(t.target_ids) for t in c.turns]} "
          f"(B1 was {[t.n_cot_removed + len(t.target_ids) for t in c.turns]}) "
          f"cot_removed={[t.n_cot_removed for t in c.turns]}")


def test_b2_no_cot_leakage_in_any_action_prefix():
    tok = FakeChatTok()
    c = _corpus(tok, "action_only")
    cot1 = tok.encode(COT1)
    for t in c.turns:
        assert t.prefix_cot_tokens == 0, \
            f"oracle CoT survived in the prefix of turn {t.turn}"
        assert cot_tokens_in_prefix(t.prompt_ids, tok) == 0
        txt = tok.decode(t.prompt_ids)
        assert COT1 not in txt and COT2 not in txt
        assert _find(t.prompt_ids, cot1) < 0
        assert cot_tokens_in_prefix(t.target_ids, tok) == 0
        assert COT1 not in tok.decode(t.target_ids)
    assert OBS in tok.decode(c.turns[1].prompt_ids)
    assert c.stats["prefix_cot_tokens"] == 0
    print(f"  B2 prefix oracle-CoT tokens = {c.stats['prefix_cot_tokens']} "
          f"(B1 = {_corpus(tok, 'full_response').stats['prefix_cot_tokens']})")


def test_b5_with_observation_scores_the_observation():
    tok = FakeChatTok()
    c2 = _corpus(tok, "action_only")
    c5 = _corpus(tok, "with_observation")
    a = [t for t in c5.turns if any(x.kind == "obs" for x in t.actions)]
    assert len(a) == 1, "only the tool turn is followed by an observation"
    t5, t2 = a[0], c2.turns[0]
    assert len(t5.target_ids) > len(t2.target_ids)
    assert t5.target_ids[:len(t2.target_ids)] == t2.target_ids
    obs = [x for x in t5.actions if x.kind == "obs"][0]
    assert obs.weight == 1.0 and obs.n_tokens > 0
    txt = tok.decode(t5.target_ids[obs.start:obs.end])
    assert "<tool_response>" in txt and OBS in txt
    w = t5.token_weights()
    assert float(w[obs.start:obs.end].sum()) > 0, "B5 gives observations NLL mass"
    print(f"  B5 obs action={obs.n_tokens} tokens: {txt[:60]!r}…")


def test_all_four_modes_build():
    tok = FakeChatTok()
    got = {}
    for m in SERIALIZATIONS:
        c = _corpus(tok, m)
        got[m] = (len(c), c.n_actions, c.stats["target_tokens"],
                  c.stats["prefix_cot_tokens"])
        for t in c.turns:
            assert t.prompt_ids and t.target_ids
            assert all(0 <= a.start < a.end <= len(t.target_ids) for a in t.actions)
    assert got["action_only"][2] < got["full_response"][2]
    assert got["action_only"][3] == 0 < got["masked_cot_prefix"][3]
    for k, v in got.items():
        print(f"  {k:18s} turns={v[0]} actions={v[1]} target_tok={v[2]} prefix_cot={v[3]}")


def test_min_em_filter():
    tok = FakeChatTok()
    units = [_unit(tok, em=1, episode_id="A"), _unit(tok, em=0, episode_id="B"),
             _unit(tok, em=1, episode_id="C", sample_idx=1)]
    p = _write(units)
    keep1 = ReplayCorpus.from_jsonl(p, min_em=1.0, tokenizer=tok)
    keep_all = ReplayCorpus.from_jsonl(p, min_em=0.0, tokenizer=tok)
    assert keep1.stats["n_units_total"] == 3 and keep1.stats["n_kept"] == 2
    assert keep_all.stats["n_kept"] == 3
    assert {t.episode_id for t in keep1.turns} == {"A", "C"}
    units[1]["f1"] = 0.7
    p2 = _write(units)
    assert ReplayCorpus.from_jsonl(p2, min_em=1.0, min_f1=0.5,
                                   tokenizer=tok).stats["n_kept"] == 3
    print(f"  em>=1 kept {keep1.stats['n_kept']}/3 units, "
          f"{len(keep1)} turns, {keep1.n_actions} actions")


def test_unsegmentable_and_empty_turns_are_dropped():
    tok = FakeChatTok()
    u = _unit(tok)
    u["turns"][0]["response_token_ids"] = tok.encode("thinking forever and ever")
    u["turns"][0]["n_resp"] = len(u["turns"][0]["response_token_ids"])
    u["messages"][2]["content"] = "thinking forever and ever"


    c = _corpus(tok, "action_only", [u], selfcheck_pairs=0)
    assert c.stats["dropped_no_think"] == 1, "cannot separate CoT from action"
    assert c.stats["dropped_unstrippable"] == 1, "turn 1's history is unstrippable"
    assert len(c) == 0
    assert len(_corpus(tok, "full_response", [u], selfcheck_pairs=0)) == 2
    u2 = _unit(tok)
    u2["turns"][0]["fallback"] = True
    for m in SERIALIZATIONS:
        assert _corpus(tok, m, [u2]).stats["dropped_fallback"] == 1
    print("  no-</think> -> dropped, unstrippable history -> dropped, fallback -> dropped")


def test_max_seq_len_drop():
    tok = FakeChatTok()
    c = _corpus(tok, "action_only", max_seq_len=10)
    assert len(c) == 0 and c.stats["dropped_long"] == 2
    print(f"  max_seq_len=10 dropped {c.stats['dropped_long']} turns")


def _mk_turn(ep, sample, sizes_types, *, n_prompt=3):
    acts, pos = [], 0
    for (n, ty, w) in sizes_types:
        acts.append(ReplayAction(ty, pos, pos + n, w))
        pos += n
    return ReplayTurn(episode_id=ep, sample_idx=sample, turn=0,
                      prompt_ids=list(range(n_prompt)), target_ids=list(range(pos)),
                      actions=acts)


def test_hierarchical_normalisation_matches_the_formula():
    tok = FakeChatTok()
    c = _corpus(tok, "action_only")
    tx = _mk_turn("X", 0, [(2, "tool", 1.0), (8, "final", 1.0)])
    ty = _mk_turn("Y", 0, [(4, "final", 1.0)])
    _p, _t, w = c.make_batch([tx, ty])
    N = 2
    exp_x = [1.0 / (N * 2 * 2)] * 2 + [1.0 / (N * 2 * 8)] * 8
    exp_y = [1.0 / (N * 1 * 4)] * 4
    torch.testing.assert_close(w[0], torch.tensor(exp_x))
    torch.testing.assert_close(w[1], torch.tensor(exp_y))
    assert abs(float(w[0].sum()) - 1.0 / N) < 1e-6
    assert abs(float(w[1].sum()) - 1.0 / N) < 1e-6
    assert abs(sum(float(x.sum()) for x in w) - 1.0) < 1e-6
    assert abs(float(w[0][:2].sum()) - float(w[0][2:].sum())) < 1e-6
    flat = torch.tensor([1.0 / 14] * 14)
    assert abs(float(flat[2:10].sum()) - 0.571) < 1e-2
    print(f"  Σw={sum(float(x.sum()) for x in w):.6f}; short action mass "
          f"{float(w[0][:2].sum()):.4f} == long action mass {float(w[0][2:].sum()):.4f}")


def test_omega_scales_action_mass():
    tok = FakeChatTok()
    c = _corpus(tok, "action_only")
    t = _mk_turn("X", 0, [(2, "plan", 0.3), (4, "tool", 1.0)])
    _p, _t, w = c.make_batch([t])
    assert abs(float(w[0][:2].sum()) - 0.3 * 0.5) < 1e-6
    assert abs(float(w[0][2:].sum()) - 1.0 * 0.5) < 1e-6
    print(f"  ω(plan)=0.3 mass={float(w[0][:2].sum()):.4f} vs "
          f"ω(tool)=1.0 mass={float(w[0][2:].sum()):.4f}")


def test_multi_turn_episode_shares_its_mass():
    tok = FakeChatTok()
    c = _corpus(tok, "action_only")
    a = _mk_turn("X", 0, [(3, "tool", 1.0)])
    b = _mk_turn("X", 0, [(5, "final", 1.0)])
    d = _mk_turn("X", 1, [(7, "final", 1.0)])
    _p, _t, w = c.make_batch([a, b, d])
    assert abs(float(w[0].sum() + w[1].sum()) - 0.5) < 1e-6
    assert abs(float(w[2].sum()) - 0.5) < 1e-6
    print(f"  episode(X,0) mass={float(w[0].sum() + w[1].sum()):.4f} "
          f"episode(X,1) mass={float(w[2].sum()):.4f}")


def test_sample_batch_meets_the_action_budget():
    tok = FakeChatTok()
    units = [_unit(tok, episode_id=f"E{i}", sample_idx=i) for i in range(5)]
    c = _corpus(tok, "action_only", units)
    import random
    rng = random.Random(0)
    for budget in (1, 3, 8, 1000):
        turns = c.sample_batch(rng, budget)
        got = sum(len(t.actions) for t in turns)
        assert got >= min(budget, c.n_actions)
        assert len(turns) <= len(c)
    assert c.sample_batch(rng, 0) == []
    print(f"  corpus turns={len(c)} actions={c.n_actions}; budget 3 -> "
          f"{len(c.sample_batch(rng, 3))} turns")


def test_split_anchor_is_disjoint_by_episode():
    tok = FakeChatTok()
    units = [_unit(tok, episode_id=f"E{i}", sample_idx=s)
             for i in range(6) for s in range(2)]
    c = _corpus(tok, "action_only", units)
    tr, an = c.split_anchor(0.25, seed=42)
    assert an is not None and len(an) > 0 and len(tr) > 0
    tr_ids = {t.episode_id for t in tr.turns}
    an_ids = {t.episode_id for t in an.turns}
    assert not (tr_ids & an_ids), "an anchor problem must never be sampled for gradient"
    assert len(tr) + len(an) == len(c)
    assert c.split_anchor(0.0)[1] is None
    assert {t.episode_id for t in c.split_anchor(0.25, seed=42)[1].turns} == an_ids
    print(f"  D_anchor episodes={sorted(an_ids)} ({len(an)} turns) "
          f"| train episodes={len(tr_ids)}")


def test_trainer_config_defaults_are_off():
    from kvskill.agentic.grpo_officeqa import AgenticConfig
    cfg = AgenticConfig()
    assert cfg.replay_path == "" and cfg.lambda_replay == 0.0
    assert cfg.replay_warmup_steps == 0 and cfg.replay_anchor_frac == 0.0
    assert cfg.replay_serialization == "action_only"
    assert cfg.replay_batch_actions == 8
    assert (cfg.w_replay_tool, cfg.w_replay_final, cfg.w_replay_plan,
            cfg.w_replay_think) == (1.0, 1.0, 0.3, 0.0)
    assert (cfg.credit_mode, cfg.action_mask, cfg.hier_norm,
            cfg.use_behavior_ratio) == ("terminal", False, False, False)
    print("  AgenticConfig replay defaults: OFF (arm B0 == today's C1/NT)")


class _GradStub:
    from kvskill.agentic.grpo_officeqa import OfficeqaAgenticTrainer as _T
    _opt_params = _T._opt_params
    _flat_grads = _T._flat_grads
    _set_grads = _T._set_grads
    _replay_term = _T._replay_term
    _replay_active = _T._replay_active
    del _T

    def __init__(self, cfg, g_pg, g_rp):
        self.cfg = cfg
        self.params = [torch.zeros(3, requires_grad=True), torch.zeros(2, requires_grad=True)]
        self.opt = torch.optim.SGD(self.params, lr=0.1)
        self._g_rp = g_rp
        for p, g in zip(self.params, g_pg):
            p.grad = g.clone()
        self.replay = type("C", (), {"sample_batch": lambda *a: ["turn"]})()
        self.replay_rng = None

    def _replay_nll_backward(self, turns, *, scale, grad=True):
        for p, g in zip(self.params, self._g_rp):
            p.grad = (g * scale).clone() if p.grad is None else p.grad + g * scale
        return {"replay_loss": 1.0, "replay_nll_tok": 2.0, "replay_turns": 1,
                "replay_actions": 1, "replay_target_tokens": 5}


def test_replay_term_grad_combination_and_diagnostics():
    from kvskill.agentic.grpo_officeqa import AgenticConfig
    g_pg = [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0])]
    g_rp = [torch.tensor([0.0, 2.0, 0.0]), torch.tensor([0.0, 0.0])]
    cfg = AgenticConfig(replay_path="x", lambda_replay=0.5, replay_grad_diag_every=1)
    s = _GradStub(cfg, g_pg, g_rp)
    out = s._replay_term(step=1)
    assert abs(out["g_cos"]) < 1e-6, "orthogonal gradients -> cos 0"
    assert abs(out["g_norm_ratio"] - 2.0) < 1e-6
    torch.testing.assert_close(s.params[0].grad, torch.tensor([1.0, 1.0, 0.0]))
    torch.testing.assert_close(s.params[1].grad, torch.tensor([0.0, 0.0]))
    s2 = _GradStub(cfg, g_pg, [torch.tensor([3.0, 0.0, 0.0]), torch.tensor([0.0, 0.0])])
    o2 = s2._replay_term(step=1)
    assert abs(o2["g_cos"] - 1.0) < 1e-6 and abs(o2["g_norm_ratio"] - 3.0) < 1e-6
    torch.testing.assert_close(s2.params[0].grad, torch.tensor([2.5, 0.0, 0.0]))
    cfg0 = AgenticConfig(replay_path="x", lambda_replay=0.5, replay_grad_diag_every=0)
    s3 = _GradStub(cfg0, g_pg, g_rp)
    o3 = s3._replay_term(step=1)
    assert "g_cos" not in o3
    torch.testing.assert_close(s3.params[0].grad, torch.tensor([1.0, 1.0, 0.0]))
    print(f"  cos={out['g_cos']:.3f} ratio={out['g_norm_ratio']:.3f}; "
          f"g = g_PG + λ·g_replay verified for diag on/off")


def test_trainer_backcompat_replay_off():
    import random

    from kvskill.agentic.grpo_officeqa import AgenticConfig, OfficeqaAgenticTrainer

    class _S:
        pass
    s = _S()
    s.cfg = AgenticConfig()
    s.out = __import__("pathlib").Path(tempfile.mkdtemp(prefix="kvskill_bc_"))
    s.tokenizer = FakeChatTok()
    s.rng = random.Random(42)
    before = s.rng.getstate()
    got = OfficeqaAgenticTrainer._build_replay(s)
    assert got == (None, None), "no --replay_path must build no corpus"
    assert s.rng.getstate() == before, "the item-sampling RNG must not be touched"
    assert isinstance(s.replay_rng, random.Random), "replay uses its OWN stream"
    assert not os.path.exists(s.out / "replay_corpus.json")
    s.replay, s.replay_anchor = got
    assert OfficeqaAgenticTrainer._replay_active(s) is False
    assert OfficeqaAgenticTrainer._anchor_stats(s) == {}
    assert OfficeqaAgenticTrainer.replay_warmup(s) is None
    s.replay = _corpus(FakeChatTok(), "action_only")
    assert OfficeqaAgenticTrainer.replay_warmup(s) is None
    print("  flags off: no corpus, no replay rng draw, no anchor, no warmup")


def test_replay_inactive_when_flags_off():
    from kvskill.agentic.grpo_officeqa import AgenticConfig
    s = _GradStub(AgenticConfig(), [torch.zeros(3), torch.zeros(2)],
                  [torch.zeros(3), torch.zeros(2)])
    s.replay = None
    assert s._replay_active() is False
    s.replay = type("C", (), {"__len__": lambda self: 3,
                              "sample_batch": lambda *a: []})()
    assert s._replay_active() is False, "λ=0 must keep the term out of the graph"
    print("  _replay_active() False with replay_path='' and with λ=0")


def test_argparse_exposes_the_new_flags():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c",
                        "import sys; sys.argv=['x','--help'];"
                        "from kvskill.agentic.grpo_officeqa import main; main()"],
                       capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = r.stdout + r.stderr
    for f in ("--replay_path", "--replay_serialization", "--lambda_replay",
              "--replay_batch_actions", "--replay_warmup_steps", "--w_replay_tool",
              "--w_replay_final", "--w_replay_plan", "--w_replay_think",
              "--replay_anchor_frac", "--replay_grad_diag_every"):
        assert f in out, f"{f} missing from --help"
    print("  argparse exposes all 13 replay flags")


def test_real_teacher_corpus_action_only():
    if not os.path.exists(REAL_TRAJ):
        print(f"  [skip] {REAL_TRAJ} not found")
        return
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B")
    except Exception as exc:
        print(f"  [skip] real tokenizer unavailable: {type(exc).__name__}")
        return
    c = ReplayCorpus.from_jsonl(REAL_TRAJ, min_em=1.0, serialization="action_only",
                                tokenizer=tok, selfcheck_pairs=8)
    print("  " + c.report())
    s = c.stats
    assert s["n_units_total"] == 400, s["n_units_total"]
    assert s["n_kept"] == 179, f"expected the known em==1 count 179, got {s['n_kept']}"
    assert s["selfcheck_pairs"] == 8, "offline templating != serving templating"
    assert len(c) > 0 and c.n_actions >= len(c)
    for t in c.turns:
        assert len(t.target_ids) >= 1 and t.actions
        for a in t.actions:
            assert a.n_tokens >= 1, f"empty action in {t.episode_id}/{t.turn}"
        assert t.prefix_cot_tokens == 0, \
            f"ORACLE CoT LEAK: {t.prefix_cot_tokens} tokens in {t.episode_id}/{t.turn}"
    assert s["prefix_cot_tokens"] == 0
    b1 = ReplayCorpus.from_jsonl(REAL_TRAJ, min_em=1.0, serialization="full_response",
                                 tokenizer=tok, selfcheck_pairs=2)
    print("  " + b1.report())
    print(f"  B1 prefix oracle-CoT tokens = {b1.stats['prefix_cot_tokens']} "
          f"(mean {b1.stats['prefix_cot_tokens'] / max(1, len(b1)):.0f}/turn)  "
          f"-> B2 = {s['prefix_cot_tokens']}")
    print(f"  B2 target tokens {s['target_tokens']} vs B1 {b1.stats['target_tokens']} "
          f"({100 * s['target_tokens'] / max(1, b1.stats['target_tokens']):.1f}%)")
    tr, an = c.split_anchor(0.1, seed=42, max_turns=16)
    print(f"  D_anchor: {len(an)} turns / {an.n_actions} actions held out; "
          f"train {len(tr)} turns / {tr.n_actions} actions")
    assert b1.stats["prefix_cot_tokens"] > 0 and s["prefix_cot_tokens"] == 0


def _find(seq, pat, start=0):
    n, m = len(seq), len(pat)
    if m == 0 or m > n:
        return -1
    for i in range(start, n - m + 1):
        if list(seq[i:i + m]) == list(pat):
            return i
    return -1


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"PASS {f.__name__}")
    print(f"[test_replay] {len(fns)} tests passed (torch {torch.__version__})")


if __name__ == "__main__":
    main()
