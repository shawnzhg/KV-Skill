"""CPU test for the per-turn credit metadata added to officeqa_collect."""

import json

try:
    from kvskill.agentic import officeqa_collect as oc
    HAVE = True
except Exception as exc:
    print(f"[skip] officeqa_collect unimportable: {type(exc).__name__}: {exc}")
    HAVE = False

ITEM = {"id": "x1", "question": "q?", "ground_truth": "42", "source_files": [],
        "source_docs": []}


def _xml_tool(name="read", path="a.txt"):
    return (f"thinking...</think><tool_call>\n<function={name}>\n"
            f"<parameter=path>\n{path}\n</parameter>\n</function>\n</tool_call>")


def _fake_server(script):
    it = iter(script)

    def _post(base_url, messages, **kw):
        content, tool_calls, lps = next(it)
        n = len(content.split())
        kv = {"prompt_token_ids": list(range(10)),
              "response_token_ids": list(range(100, 100 + max(1, n)))}
        if kw.get("return_logprobs") and lps is not None:
            kv["response_logprobs"] = [lps] * len(kv["response_token_ids"])
        msg = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return {"choices": [{"message": msg, "kvskill": kv,
                             "finish_reason": "tool_calls" if tool_calls else "stop"}]}
    return _post


def _tc(name, args):
    return {"id": "call_0", "type": "function",
            "function": {"name": name, "arguments": args}}


def _run(script, *, run_tool=None, return_logprobs=False):
    import tempfile
    old_post, old_tool, old_eval = oc._post_chat, oc.run_tool, oc.evaluate
    oc._post_chat = _fake_server(script)
    oc.run_tool = run_tool or (lambda name, args, **kw: (name, "[obs]"))
    oc.evaluate = lambda a, g: {"em": 1.0 if a.strip() == g else 0.0, "f1": 1.0}
    try:
        with tempfile.TemporaryDirectory() as docs:
            return oc._collect_one_rollout("http://x/v1", ITEM, docs, max_tool_turns=4,
                                           max_new_tokens=64, temperature=1.0,
                                           return_logprobs=return_logprobs)
    finally:
        oc._post_chat, oc.run_tool, oc.evaluate = old_post, old_tool, old_eval


def test_tool_ok_true_then_final():
    out = _run([(_xml_tool(), [_tc("read", json.dumps({"path": "a.txt"}))], None),
                ("done</think><answer>42</answer>", [], None)])
    t0, t1 = out["turns"]
    assert t0["tool_ok"] is True and t0["n_tool_calls_turn"] == 1 and not t0["is_final"]
    assert t1["tool_ok"] is None and t1["n_tool_calls_turn"] == 0 and t1["is_final"]
    assert out["em"] == 1 and out["n_tool_calls"] == 1
    assert "behavior_logprobs" not in t0


def test_tool_ok_false_on_bad_json():
    out = _run([(_xml_tool(), [_tc("read", "{not json")], None),
                ("done</think><answer>42</answer>", [], None)])
    assert out["turns"][0]["tool_ok"] is False
    assert out["turns"][1]["is_final"] is True


def test_tool_ok_false_on_unknown_tool():
    out = _run([(_xml_tool("frobnicate"), [_tc("frobnicate", "{}")], None),
                ("done</think><answer>42</answer>", [], None)])
    assert out["turns"][0]["tool_ok"] is False


def test_tool_ok_false_when_run_tool_raises():
    def boom(name, args, **kw):
        raise IsADirectoryError("nope")
    out = _run([(_xml_tool(), [_tc("read", json.dumps({"path": "a"}))], None)],
               run_tool=boom)
    assert out["turns"][0]["tool_ok"] is False
    assert out["fail_reason"].startswith("tool error:") and out["em"] == 0


def test_multi_call_turn_counts_and_partial_failure():
    calls = [_tc("read", json.dumps({"path": "a"})), _tc("glob", "{bad"),
             _tc("grep", json.dumps({"pattern": "x", "path": "a"}))]
    out = _run([(_xml_tool(), calls, None), ("done</think><answer>7</answer>", [], None)])
    assert out["turns"][0]["n_tool_calls_turn"] == 3
    assert out["turns"][0]["tool_ok"] is False
    assert out["n_tool_calls"] == 3 and out["em"] == 0


def test_behavior_logprobs_recorded_when_requested():
    out = _run([(_xml_tool(), [_tc("read", json.dumps({"path": "a"}))], -0.25),
                ("done</think><answer>42</answer>", [], -0.5)],
               return_logprobs=True)
    for t in out["turns"]:
        assert len(t["behavior_logprobs"]) == t["n_resp"]
    assert out["turns"][0]["behavior_logprobs"][0] == -0.25


def test_legacy_fields_unchanged():
    out = _run([("no tools, no answer</think>plain text", [], None)])
    t = out["turns"][0]
    for k in ("prompt_token_ids", "response_token_ids", "n_prompt", "n_resp",
              "fallback", "n_msgs_before"):
        assert k in t
    assert out["fail_reason"] == "no tool call and no <answer>"
    assert t["is_final"] is False and t["tool_ok"] is None


def main():
    if not HAVE:
        return
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"PASS {f.__name__}")
    print(f"[test_officeqa_turn_meta] {len(fns)} tests passed")


if __name__ == "__main__":
    main()
