"""OfficeQA client for the agentic pipeline."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


from skillopt.envs.officeqa.evaluator import evaluate
from skillopt.envs.officeqa.rollout import (
    _TOOL_SCHEMAS,
    _build_system,
    _build_user,
    _extract_answer,
)
from skillopt.envs.officeqa.tool_runtime import (
    build_oracle_parsed_pages_context,
    resolve_candidate_files,
    resolve_docs_roots,
    run_tool,
)

_MAX_QUERIES_PER_TURN = 4


_KNOWN_TOOLS = {s["function"]["name"] for s in _TOOL_SCHEMAS}


import itertools as _it
_url_rr = _it.count()

def _pick_url(base_url: str) -> str:
    urls = [u.strip() for u in base_url.split(",") if u.strip()]
    return urls[next(_url_rr) % len(urls)] if len(urls) > 1 else urls[0]

def _post_chat(base_url: str, messages, *, max_new_tokens, temperature,
               return_token_ids, tools=None, tool_choice=None, timeout=1200.0,
               return_logprobs: bool = False) -> dict:
    url = _pick_url(base_url).rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    payload = {"messages": messages, "max_tokens": max_new_tokens,
               "temperature": temperature,
               "kvskill_return_token_ids": return_token_ids}
    if return_logprobs:
        payload["kvskill_return_logprobs"] = True
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 30))


def load_split_items(split_dir: str, split: str) -> list[dict]:
    p = os.path.join(split_dir, split, "items.json")
    with open(p) as f:
        return json.load(f)


def _build_officeqa_context(item: dict, docs_dir: str, *, max_tool_turns: int,
                            skill_content: str = ""):
    docs_roots = resolve_docs_roots([docs_dir] if docs_dir else None)
    candidate_files = resolve_candidate_files(item.get("source_files", []), docs_roots)
    oracle_context = build_oracle_parsed_pages_context(
        item.get("source_files", []),
        item.get("source_docs", []),
        docs_roots,
        evidence_note=(
            "Treat it as primary document evidence and combine it with local document "
            "tool evidence when useful."
        ),
    )
    system = _build_system(
        skill_content, search_mode="offline", use_local_tools=True,
        max_tool_turns=max_tool_turns, max_queries_per_turn=_MAX_QUERIES_PER_TURN)


    from skillopt.envs.officeqa.tool_runtime import _as_list
    item = dict(item)
    for _k in ("source_docs", "source_files"):
        if _k in item:
            item[_k] = _as_list(item[_k])
    user = _build_user(
        item, candidate_files, search_mode="offline",
        max_tool_turns=max_tool_turns, max_queries_per_turn=_MAX_QUERIES_PER_TURN,
        oracle_context=oracle_context)
    allowed_files = [os.path.basename(p) for p in candidate_files]
    return system, user, docs_roots, candidate_files, allowed_files


def _collect_one_rollout(base_url, item, docs_dir, *, max_tool_turns, max_new_tokens,
                         temperature, skill_content="", record_messages=False,
                         return_logprobs=False):
    system, user, docs_roots, candidate_files, allowed_files = _build_officeqa_context(
        item, docs_dir, max_tool_turns=max_tool_turns, skill_content=skill_content)
    system_noskill = system if not skill_content else _build_system(
        "", search_mode="offline", use_local_tools=True,
        max_tool_turns=max_tool_turns, max_queries_per_turn=_MAX_QUERIES_PER_TURN)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    turns: list[dict] = []
    final_answer = ""
    fail_reason = ""
    n_tool_calls = 0
    tool_names: list[str] = []
    for turn in range(1, max_tool_turns + 1):
        n_msgs_before = len(messages)
        try:
            resp = _post_chat(base_url, messages, max_new_tokens=max_new_tokens,
                              temperature=temperature, return_token_ids=True,
                              tools=_TOOL_SCHEMAS, tool_choice="auto",
                              return_logprobs=return_logprobs)
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            kv = choice.get("kvskill", {})
            p_ids = kv.get("prompt_token_ids", [])
            r_ids = kv.get("response_token_ids", [])
            beh_lp = kv.get("response_logprobs")
        except Exception as exc:
            fail_reason = f"server error: {exc}"
            print(f"[collect] {fail_reason} (item={item.get('id')})", flush=True)
            break


        turn_rec = {
            "prompt_token_ids": p_ids, "response_token_ids": r_ids,
            "n_prompt": len(p_ids), "n_resp": len(r_ids),
            "fallback": len(r_ids) == 0,
            "n_msgs_before": n_msgs_before,


            "tool_ok": None,
            "n_tool_calls_turn": len(tool_calls),
            "is_final": False,
        }
        if beh_lp is not None:
            turn_rec["behavior_logprobs"] = beh_lp
        turns.append(turn_rec)

        assistant_message = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_message["tool_calls"] = tool_calls
        messages.append(assistant_message)

        if tool_calls:

            turn_ok = True
            try:
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    name = fn.get("name") or ""
                    raw_args = fn.get("arguments")
                    try:
                        args = (json.loads(raw_args) if isinstance(raw_args, str)
                                else dict(raw_args or {}))
                    except (json.JSONDecodeError, TypeError, ValueError):
                        args = {}
                        turn_ok = False
                    if name not in _KNOWN_TOOLS:
                        turn_ok = False
                    _cmd, obs = run_tool(name, args, allowed_roots=docs_roots,
                                         allowed_files=allowed_files)
                    n_tool_calls += 1
                    tool_names.append(name)
                    messages.append({"role": "tool",
                                     "tool_call_id": tc.get("id", f"call_{n_tool_calls}"),
                                     "content": obs})
            except Exception as exc:
                turn_rec["tool_ok"] = False
                fail_reason = f"tool error: {type(exc).__name__}: {exc}"
                print(f"[collect] {fail_reason} (item={item.get('id')})", flush=True)
                break
            turn_rec["tool_ok"] = turn_ok
            continue

        if "<answer>" in content.lower():
            turn_rec["is_final"] = True
            final_answer = _extract_answer(content)
            break
        fail_reason = "no tool call and no <answer>"
        break

    ev = (evaluate(final_answer, item.get("ground_truth", ""))
          if final_answer else {"em": 0.0, "f1": 0.0})
    out = {
        "em": int(ev["em"]), "f1": float(ev["f1"]),
        "final_answer": final_answer, "fail_reason": fail_reason,
        "n_tool_calls": n_tool_calls, "tool_names": tool_names,
        "turns": turns,
    }
    if record_messages:
        out["messages"] = messages
        out["system_noskill"] = system_noskill
        out["tool_schemas"] = _TOOL_SCHEMAS
    return out


def run_collect(base_url, items, *, docs_dir, group_size, max_tool_turns,
                max_new_tokens, temperature, max_parallel, out_path,
                skill_content="", record_messages=False, return_logprobs=False):
    units = [{"item": it, "id": str(it["id"]), "sample_idx": g}
             for it in items for g in range(group_size)]

    def _work(u):
        r = _collect_one_rollout(base_url, u["item"], docs_dir,
                                 max_tool_turns=max_tool_turns,
                                 max_new_tokens=max_new_tokens, temperature=temperature,
                                 skill_content=skill_content,
                                 record_messages=record_messages,
                                 return_logprobs=return_logprobs)
        r["episode_id"] = u["id"]
        r["sample_idx"] = u["sample_idx"]
        r["n_turns"] = len(r["turns"])
        r["n_train_turns"] = sum(1 for t in r["turns"]
                                 if not t["fallback"] and t["n_resp"] > 0)
        return r

    results = []
    with open(out_path, "w") as fout, ThreadPoolExecutor(max_workers=max(1, max_parallel)) as ex:
        futs = {ex.submit(_work, u): u for u in units}
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception as exc:

                u = futs[fut]
                print(f"[collect] rollout failed (item={u['id']} sample={u['sample_idx']}): "
                      f"{type(exc).__name__}: {exc}", flush=True)
                continue
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            results.append(r)
    em = sum(r["em"] for r in results)
    tc = sum(r["n_tool_calls"] for r in results)
    print(f"[collect] units={len(results)} em={em} ({em/max(1,len(results)):.3f}) "
          f"tool_calls={tc} avg_turns={sum(r['n_turns'] for r in results)/max(1,len(results)):.1f}",
          flush=True)
    return results


def run_eval(base_url, items, *, docs_dir, max_tool_turns, max_new_tokens,
             temperature, workers, out_root, model, skill_content="",
             use_local_tools=True):
    from skillopt import model as sk_model
    from skillopt.envs.officeqa.rollout import run_batch

    sk_model.set_target_backend("qwen_chat")
    sk_model.set_target_deployment(model)

    base_url = base_url.split(",")[-1].strip()
    sk_model.configure_qwen_chat(base_url=base_url, target_base_url=base_url,
                                 target_temperature=temperature,
                                 target_max_tokens=max_new_tokens,
                                 target_timeout_seconds=1200)
    results = run_batch(
        items, out_root, skill_content=skill_content, workers=max(1, workers),
        max_tool_turns=max_tool_turns, max_completion_tokens=max_new_tokens,
        search_mode="offline", use_local_tools=use_local_tools, data_dirs=[docs_dir])
    return results


ROOT = os.environ.get("KVSKILL_ROOT", str(Path(__file__).resolve().parent.parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "collect"], required=True)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--items_json", default="", help="JSON list of items (overrides split)")
    ap.add_argument("--split_dir", default=f"{ROOT}/data/officeqa_split")
    ap.add_argument("--split", default="test")
    ap.add_argument("--docs_dir", default=f"{ROOT}/data/officeqa_docs_official")
    ap.add_argument("--limit", type=int, default=0, help="0 = all items")
    ap.add_argument("--group_size", type=int, default=1)
    ap.add_argument("--max_tool_turns", type=int, default=24)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_parallel", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skill_file", default="", help="path to a text skill injected "
                    "into the SkillOpt system prompt (eval: text-skill baseline; "
                    "collect: teacher rollouts for context distillation)")
    ap.add_argument("--record_messages", action="store_true",
                    help="collect mode only: store the full message list, per-turn "
                    "prefix lengths, the skill-free system prompt and tool schemas "
                    "(enough to rebuild the student-side prompt offline)")
    ap.add_argument("--return_logprobs", action="store_true",
                    help="collect mode only: also store the sampling-time logprob "
                    "of every response token as behavior_logprobs, for the learner's "
                    "importance ratio. Default off keeps the request/record unchanged.")
    ap.add_argument("--no_local_tools", action="store_true",
                    help="eval mode oracle-only arm: disable the tool loop so the "
                    "model must answer from the injected oracle pages only")
    a = ap.parse_args()

    if a.items_json:
        with open(a.items_json) as f:
            items = json.load(f)
    else:
        items = load_split_items(a.split_dir, a.split)
    if a.limit > 0:
        items = items[:a.limit]
    print(f"[officeqa_collect] mode={a.mode} items={len(items)} G={a.group_size} "
          f"base_url={a.base_url} docs_dir={a.docs_dir}", flush=True)

    if a.mode == "collect" and a.temperature == 0.0:
        print("[officeqa_collect] WARNING: --mode collect with --temperature 0.0 gives G "
              "identical greedy rollouts -> zero group variance -> no GRPO gradient. "
              "Pass --temperature > 0 for RL collection (the in-process learner passes 1.0).",
              flush=True)

    if a.mode == "collect":
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        skill_content = ""
        if a.skill_file:
            with open(a.skill_file) as f:
                skill_content = f.read()
            print(f"[officeqa_collect] TEACHER collect: text skill in context: "
                  f"{a.skill_file} ({len(skill_content)} chars)", flush=True)
        run_collect(
            a.base_url, items, docs_dir=a.docs_dir, group_size=a.group_size,
            max_tool_turns=a.max_tool_turns, max_new_tokens=a.max_new_tokens,
            temperature=a.temperature, max_parallel=a.max_parallel, out_path=a.out,
            skill_content=skill_content, record_messages=a.record_messages,
            return_logprobs=a.return_logprobs)
    else:
        os.makedirs(a.out, exist_ok=True)
        skill_content = ""
        if a.skill_file:
            with open(a.skill_file) as f:
                skill_content = f.read()
            print(f"[officeqa_collect] text skill injected: {a.skill_file} "
                  f"({len(skill_content)} chars)", flush=True)
        if a.no_local_tools:
            print("[officeqa_collect] A8 oracle-only arm: local tools DISABLED "
                  "(answer from injected oracle pages only)", flush=True)
        results = run_eval(
            a.base_url, items, docs_dir=a.docs_dir, max_tool_turns=a.max_tool_turns,
            max_new_tokens=a.max_new_tokens, temperature=a.temperature,
            workers=a.max_parallel, out_root=a.out, model=a.model,
            skill_content=skill_content, use_local_tools=not a.no_local_tools)
        n = len(results)
        em = sum(int(r.get("hard", 0)) for r in results)
        soft = sum(float(r.get("soft", 0.0)) for r in results)
        n_with_tools = sum(1 for r in results
                           if any(ev.get("type") == "tool_call"
                                  for ev in _load_conv(a.out, r.get("id"))))
        summary = {
            "benchmark": "OfficeQA", "mode": "kvskill-theta", "model": a.model,
            "n": n, "em_count": em, "em": em / max(1, n), "f1": soft / max(1, n),
            "items_with_tool_calls": n_with_tools,
            "per_item": [{"id": r.get("id"), "hard": r.get("hard"),
                          "soft": r.get("soft"), "n_turns": r.get("n_turns"),
                          "fail_reason": r.get("fail_reason", "")} for r in results],
        }
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("=== OFFICEQA θ-EVAL SUMMARY ===", flush=True)
        print(json.dumps({k: summary[k] for k in
                          ("n", "em_count", "em", "f1", "items_with_tool_calls")}, indent=2),
              flush=True)


def _load_conv(out_root: str, item_id) -> list[dict]:
    if item_id is None:
        return []
    p = os.path.join(out_root, "predictions", str(item_id), "conversation.json")
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return []


if __name__ == "__main__":
    main()
