"""SpreadsheetBench codegen client for the KV-skill agentic pipeline: --mode eval."""
from __future__ import annotations

import argparse
import json
import os
import time
import shutil
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

_SSB_CALL_CAP = float(os.environ.get("KVSKILL_SSB_CALL_TIMEOUT", "120"))
_SSB_TASK_TIMEOUT = int(os.environ.get("KVSKILL_SSB_TASK_TIMEOUT", "600"))


import itertools as _it
_url_rr = _it.count()

def _pick_url(base_url: str) -> str:
    urls = [u.strip() for u in base_url.split(",") if u.strip()]
    return urls[next(_url_rr) % len(urls)] if len(urls) > 1 else urls[0]

def _post_chat(base_url: str, messages, *, max_new_tokens, temperature,
               return_token_ids, timeout=1800.0, budget_left=None):
    url = _pick_url(base_url).rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    payload = {"messages": messages, "max_tokens": max_new_tokens,
               "temperature": temperature,
               "kvskill_return_token_ids": return_token_ids}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    t_end = (time.time() + budget_left) if budget_left is not None else None
    for attempt in range(5):
        per_call = timeout
        if t_end is not None:
            left = t_end - time.time()
            if left <= 1.0:
                raise TimeoutError("task budget exhausted before the request")
            per_call = max(5.0, min(timeout, left / max(1, 5 - attempt)))
        try:
            with urllib.request.urlopen(req, timeout=per_call) as r:
                resp = json.loads(r.read().decode("utf-8"))
            break
        except Exception:
            if attempt == 4:
                raise
            back = min(2 ** attempt, 30)
            if t_end is not None:
                back = min(back, max(0.0, t_end - time.time() - 1.0))
            time.sleep(back)
    choice = resp["choices"][0]
    content = (choice["message"].get("content") or "")
    kv = choice.get("kvskill", {})
    return content, kv.get("prompt_token_ids", []), kv.get("response_token_ids", [])


def load_split_items(split_dir: str, split: str) -> list[dict]:
    with open(os.path.join(split_dir, split, "items.json")) as f:
        return json.load(f)


def _combine_answer_position(item: dict) -> str:
    ap = item.get("answer_position", "") or ""
    sheet = item.get("answer_sheet", "") or ""
    if ap and sheet and "!" not in ap:
        return f"{sheet}!{ap}"
    return ap


def _solve_task(base_url, item, *, data_root, work_dir, skill_content, mode,
                max_turns, max_new_tokens, temperature, capture_ids, exec_timeout,
                task_timeout: int = _SSB_TASK_TIMEOUT, gold_feedback: bool = False,
                record_messages: bool = False):
    import time as _time

    from skillopt.envs.spreadsheetbench.codegen_agent import (
        _build_system, _build_user, extract_code, _build_eval_feedback)
    from skillopt.envs.spreadsheetbench.executor import run_generated_code
    from skillopt.envs.spreadsheetbench.evaluator import evaluate
    from skillopt.envs.spreadsheetbench.rollout import _find_test_cases

    task_id = str(item["id"])
    instruction = item["instruction"]
    instruction_type = item.get("instruction_type", "") or ""
    answer_position_eval = _combine_answer_position(item)
    sp = item.get("spreadsheet_path", f"spreadsheet/{task_id}")
    task_dir = sp if os.path.isabs(sp) else os.path.join(data_root, sp)

    res = {"episode_id": task_id, "hard": 0, "soft": 0.0, "n_cases": 0,
           "n_pass": 0, "n_exec_pass": 0, "n_turns": 0, "n_train_turns": 0,
           "code_ok": False, "fail_reason": "", "turns": []}

    cases = _find_test_cases(task_dir)
    res["n_cases"] = len(cases)
    if not cases:
        res["fail_reason"] = "no-test-cases"
        return res

    os.makedirs(work_dir, exist_ok=True)


    def _isolate(src, tag):
        dst = os.path.join(work_dir, f"in_{tag}_{os.path.basename(src)}")
        shutil.copy2(src, dst)
        return dst

    cases = [(cid, _isolate(ip, f"c{k}"), gold) for k, (cid, ip, gold) in enumerate(cases)]
    first_input = cases[0][1]
    system = _build_system(skill_content)
    user = _build_user(instruction, first_input, instruction_type, answer_position_eval)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    system_noskill = _build_system("") if record_messages else None
    if record_messages:

        res["teacher_skill"] = bool(skill_content.strip())

    code = ""
    n_iters = max_turns if mode == "multi" else 1
    deadline = _time.time() + task_timeout if task_timeout > 0 else None
    for _turn in range(n_iters):
        if deadline is not None and deadline - _time.time() <= 10:
            break

        msgs_snapshot = [dict(m) for m in messages] if record_messages else None
        try:

            content, p_ids, r_ids = _post_chat(
                base_url, messages, max_new_tokens=max_new_tokens,
                temperature=temperature, return_token_ids=capture_ids,
                timeout=(min(_SSB_CALL_CAP, max(10.0, deadline - _time.time()))
                         if deadline is not None else _SSB_CALL_CAP),
                budget_left=(deadline - _time.time()) if deadline is not None else None)
        except Exception as exc:
            if not res["fail_reason"]:
                res["fail_reason"] = f"server-error: {type(exc).__name__}: {exc}"
            print(f"[ssb] server error id={task_id}: {exc}", flush=True)
            break
        res["n_turns"] += 1
        fallback = not bool(content and content.strip())
        if capture_ids:

            turn_rec = {
                "prompt_token_ids": p_ids if not fallback else [],
                "response_token_ids": r_ids if not fallback else [],
                "n_prompt": len(p_ids), "n_resp": len(r_ids),
                "fallback": fallback,
            }
            if record_messages:
                turn_rec["messages"] = msgs_snapshot
                turn_rec["messages_noskill"] = (
                    [{"role": "system", "content": system_noskill}]
                    + msgs_snapshot[1:])
                turn_rec["n_msgs_before"] = len(msgs_snapshot)
            res["turns"].append(turn_rec)
        messages.append({"role": "assistant", "content": content or ""})

        new_code = extract_code(content or "")
        if new_code.strip():
            code = new_code
        if mode != "multi":
            break


        if not new_code.strip():
            messages.append({"role": "user", "content":
                "No Python code block was found in your response. "
                "Please return a complete Python script inside a ```python``` block."})
            continue
        pred0 = os.path.join(work_dir, f"{cases[0][0]}_pred_turn.xlsx")
        ok_exec, err = run_generated_code(code, first_input, pred0, timeout=exec_timeout)
        if ok_exec:


            if gold_feedback and answer_position_eval:
                gold0 = cases[0][2]
                try:
                    ev0 = evaluate(pred0, gold0, instruction_type, answer_position_eval)
                except Exception:
                    ev0 = {"ok": False}
                if ev0.get("ok"):
                    break
                from skillopt.envs.spreadsheetbench.rollout import _auto_verify_output
                try:
                    verify = _auto_verify_output(pred0, gold0, answer_position_eval)
                    messages.append({"role": "user",
                                     "content": _build_eval_feedback(verify)})
                    continue
                except Exception:
                    break
            break
        messages.append({"role": "user", "content":
            "The code raised an error during execution:\n\n"
            f"```\n{err[:3000]}\n```\n\n"
            "Please fix the code and return a complete corrected Python script "
            "inside a ```python``` block."})

    if deadline is not None and _time.time() > deadline:

        res["fail_reason"] = "TIMEOUT: task exceeded wall-clock budget"

        res["n_train_turns"] = sum(1 for t in res["turns"]
                                   if not t["fallback"] and t["n_resp"] > 0)
        return res

    if not code.strip():
        if not res["fail_reason"]:
            res["fail_reason"] = "empty-code-block"
        return res
    res["code_ok"] = True


    n_pass, n_exec_pass = 0, 0
    for no, ip, ap in cases:
        pred_path = os.path.join(work_dir, f"{no}_pred_final.xlsx")
        ok_exec, err = run_generated_code(code, ip, pred_path, timeout=exec_timeout)
        if not ok_exec:
            if not res["fail_reason"]:
                tail = err.strip().splitlines()[-1][:160] if err.strip() else "unknown"
                res["fail_reason"] = f"exec-error: {tail}"
            continue
        n_exec_pass += 1
        try:
            ev = evaluate(pred_path, ap, instruction_type, answer_position_eval)
        except Exception as e:
            ev = {"ok": False, "reason": f"eval-exception: {type(e).__name__}: {e}"}
        if ev.get("ok"):
            n_pass += 1
        elif not res["fail_reason"]:
            res["fail_reason"] = f"eval-mismatch: {str(ev.get('reason', ''))[:160]}"

    res["n_exec_pass"] = n_exec_pass
    res["n_pass"] = n_pass
    if deadline is not None and _time.time() > deadline:

        res["fail_reason"] = "TIMEOUT: task exceeded wall-clock budget (final scoring)"
        res["soft"] = 0.0
        res["hard"] = 0
        res["n_train_turns"] = sum(1 for t in res["turns"]
                                   if not t["fallback"] and t["n_resp"] > 0)
        return res
    res["soft"] = n_pass / len(cases) if cases else 0.0
    res["hard"] = 1 if (len(cases) > 0 and n_pass == len(cases)) else 0
    res["n_train_turns"] = sum(1 for t in res["turns"]
                               if not t["fallback"] and t["n_resp"] > 0)
    return res


def run_collect(base_url, items, *, data_root, skill_content, mode, group_size,
                max_turns, max_new_tokens, temperature, exec_timeout,
                max_parallel, out_path, gold_feedback=False,
                record_messages=False):
    units = [(it, g) for it in items for g in range(group_size)]


    work_root = os.environ.get("KVSKILL_SSB_WORKROOT") or os.path.join(
        tempfile.gettempdir(),
        "kvskill_ssb_" + os.path.basename(os.path.abspath(out_path)) + ".work")
    os.makedirs(work_root, exist_ok=True)
    print(f"[collect] work_root={work_root}", flush=True)

    def _work(idx, it, g):
        wd = tempfile.mkdtemp(prefix=f"{it['id']}_s{g}_", dir=work_root)
        try:
            r = _solve_task(
                base_url, it, data_root=data_root, work_dir=wd,
                skill_content=skill_content, mode=mode, max_turns=max_turns,
                max_new_tokens=max_new_tokens, temperature=temperature,
                capture_ids=True, exec_timeout=exec_timeout,
                gold_feedback=gold_feedback, record_messages=record_messages)
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        r["sample_idx"] = g
        return idx, r

    results = []
    with open(out_path, "w") as fout, ThreadPoolExecutor(max_workers=max_parallel) as ex:
        futs = {ex.submit(_work, i, it, g): (it, g)
                for i, (it, g) in enumerate(units)}
        done = 0
        for f in as_completed(futs):
            try:
                _, r = f.result()
            except Exception as exc:

                it, g = futs[f]
                print(f"[collect] unit crashed id={it.get('id')} s{g}: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                r = {"episode_id": it.get("id"), "sample_idx": g, "hard": 0,
                     "soft": 0.0, "n_pass": 0, "n_exec_pass": 0,
                     "n_cases": 0, "n_turns": 0, "n_train_turns": 0,
                     "turns": [], "code_ok": False,
                     "fail_reason": f"unit-crash: {type(exc).__name__}: {exc}"}
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            results.append(r)
            done += 1
            if done % max(1, len(units) // 5) == 0 or done == len(units):
                hard = sum(x["hard"] for x in results)
                print(f"[collect] {done}/{len(units)} units, hard={hard}, "
                      f"avg_turns={sum(x['n_turns'] for x in results)/max(1,len(results)):.1f}",
                      flush=True)
    shutil.rmtree(work_root, ignore_errors=True)
    return results


def run_eval(base_url, items, *, data_root, skill_content, mode, max_turns,
             max_new_tokens, temperature, exec_timeout, max_parallel, out_root, model):
    os.makedirs(out_root, exist_ok=True)
    results: list = [None] * len(items)

    base_url = base_url.split(",")[-1].strip()


    from skillopt import model as sk_model
    from skillopt.envs.spreadsheetbench.rollout import run_spreadsheet_batch_codegen

    sk_model.set_target_backend("qwen_chat")
    sk_model.set_target_deployment(model)


    sk_model.configure_qwen_chat(base_url=base_url, target_base_url=base_url,
                                 target_temperature=temperature,
                                 target_max_tokens=max_new_tokens,
                                 target_timeout_seconds=1200)
    os.makedirs(out_root, exist_ok=True)
    results = run_spreadsheet_batch_codegen(
        items, data_root=data_root, out_root=out_root,
        skill_content=skill_content, mode=mode, max_turns=max_turns,
        max_completion_tokens=max_new_tokens, max_api_workers=max_parallel,
        task_timeout=_SSB_TASK_TIMEOUT, use_eval_feedback=False)

    n = len(results)
    hard_sum = sum(int(r.get("hard", 0)) for r in results)
    soft_sum = sum(float(r.get("soft", 0.0)) for r in results)
    summary = {
        "benchmark": "SpreadsheetBench", "mode": f"skillopt-harness/{mode}",
        "model": model,
        "n": n, "hard_sum": hard_sum,
        "hard_rate": hard_sum / max(1, n), "soft_mean": soft_sum / max(1, n),
        "per_item": [{"id": r.get("id"), "hard": r.get("hard"),
                      "soft": r.get("soft"), "n_pass": r.get("n_pass"),
                      "n_cases": r.get("n_cases"),
                      "n_turns": r.get("n_turns"),
                      "fail_reason": r.get("fail_reason")} for r in results],
    }
    with open(os.path.join(out_root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "collect"], required=True)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")

    ap.add_argument("--items_json", default="", help="JSON list of task items")
    ap.add_argument("--split_dir", default="")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data_root", required=True,
                    help="dir containing spreadsheet/<id>/ workbooks")
    ap.add_argument("--skill_file", default="",
                    help="text skill to inject in the PROMPT (θ-only condition: leave empty)")
    ap.add_argument("--codegen_mode", choices=["single", "multi"], default="single")
    ap.add_argument("--max_turns", type=int, default=3, help="multi-mode turn cap")
    ap.add_argument("--limit", type=int, default=0, help="0 = all items")
    ap.add_argument("--group_size", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--exec_timeout", type=int, default=120)
    ap.add_argument("--gold_feedback", action="store_true",
                    help="train collect only: cell-level eval feedback without "
                    "golden values, extra turns until correct. Ignored in eval "
                    "mode (no leakage).")
    ap.add_argument("--record_messages", action="store_true",
                    help="collect mode only: store per-turn messages and a "
                    "skill-free variant for teacher-face -> deploy-face "
                    "conversion. Default off leaves RL collects unchanged.")
    ap.add_argument("--max_parallel", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.items_json:
        with open(a.items_json) as f:
            items = json.load(f)
    else:
        items = load_split_items(a.split_dir, a.split)
    if a.limit > 0:
        items = items[:a.limit]

    skill_content = ""
    if a.skill_file:
        with open(a.skill_file) as f:
            skill_content = f.read()

    print(f"[ssb_collect] mode={a.mode} codegen={a.codegen_mode} items={len(items)} "
          f"G={a.group_size} skill={'yes' if skill_content.strip() else 'EMPTY(theta-only)'} "
          f"base_url={a.base_url}", flush=True)

    if a.mode == "collect" and a.temperature == 0.0:
        print("[ssb_collect] WARNING: --mode collect with --temperature 0.0 gives G "
              "identical greedy rollouts -> zero group variance -> no GRPO gradient. "
              "Pass --temperature > 0 for RL collection (the in-process learner passes 1.0).",
              flush=True)

    if a.mode == "collect":
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        results = run_collect(
            a.base_url, items, data_root=a.data_root, skill_content=skill_content,
            mode=a.codegen_mode, group_size=a.group_size, max_turns=a.max_turns,
            max_new_tokens=a.max_new_tokens, temperature=a.temperature,
            exec_timeout=a.exec_timeout, max_parallel=a.max_parallel, out_path=a.out,
            gold_feedback=a.gold_feedback, record_messages=a.record_messages)
        hard = sum(r["hard"] for r in results)
        soft = sum(r["soft"] for r in results)
        print(f"[collect] DONE units={len(results)} hard={hard} "
              f"({hard/max(1,len(results)):.3f}) soft_mean={soft/max(1,len(results)):.3f}",
              flush=True)
    else:
        summary = run_eval(
            a.base_url, items, data_root=a.data_root, skill_content=skill_content,
            mode=a.codegen_mode, max_turns=a.max_turns, max_new_tokens=a.max_new_tokens,
            temperature=a.temperature, exec_timeout=a.exec_timeout,
            max_parallel=a.max_parallel, out_root=a.out, model=a.model)
        print("=== SPREADSHEETBENCH θ-EVAL SUMMARY ===", flush=True)
        print(json.dumps({k: summary[k] for k in
                          ("n", "hard_sum", "hard_rate", "soft_mean")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
