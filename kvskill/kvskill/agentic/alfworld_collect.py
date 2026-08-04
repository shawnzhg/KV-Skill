"""ALFWorld simulator client (--mode eval / --mode collect) for the KV-skill."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import time
import re
import urllib.request

SYSTEM = "You are an expert agent operating in the ALFRED Embodied Environment."
_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)

TRAIN_UNPARSEABLE = True
FALLBACK_EMPTY = "<think>empty model response</think><action>look</action>"
FALLBACK_NOACT = "<think>missing action tag</think><action>look</action>"


def _extract_action(resp: str):
    m = _ACTION_RE.search(resp or "")
    return m.group(1).strip() if m else None


def _build_skill_prompt(skill_content: str) -> str:
    if not skill_content or not skill_content.strip():
        return ""
    from skillopt.envs.alfworld.rollout import _build_skill_prompt as _sk
    return _sk(skill_content)


import itertools as _it
_url_rr = _it.count()

def _pick_url(base_url: str) -> str:
    urls = [u.strip() for u in base_url.split(",") if u.strip()]
    return urls[next(_url_rr) % len(urls)] if len(urls) > 1 else urls[0]

def _post_chat(base_url: str, messages, *, max_new_tokens, temperature,
               return_token_ids, timeout=600.0) -> dict:
    url = _pick_url(base_url).rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    payload = {"messages": messages, "max_tokens": max_new_tokens,
               "temperature": temperature,
               "kvskill_return_token_ids": return_token_ids}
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


def _build_env(gamefiles: list[str], seed: int):
    from skillopt.envs.alfworld.rollout import build_alfworld_env
    return build_alfworld_env(
        env_num=len(gamefiles), eval_dataset="eval_out_of_distribution",
        seed=seed, is_train=False, specific_gamefiles=gamefiles)


@contextlib.contextmanager
def _deferred_env_ready():
    from skillopt.envs.alfworld.vendor import alfworld_envs as _ae
    PW = getattr(_ae, "_ProcessWorker", None)
    if PW is None or not hasattr(_ae, "_worker_loop"):
        yield None
        return
    orig_init = PW.__init__
    pending: list = []

    def _patched(self, ctx, config, seed, is_train, eval_dataset, gamefile=None):
        self.cmd_q = ctx.Queue(maxsize=1)
        self.result_q = ctx.Queue(maxsize=1)
        self.process = ctx.Process(
            target=_ae._worker_loop,
            args=(self.cmd_q, self.result_q, config, seed, is_train,
                  eval_dataset, gamefile))
        self.process.start()
        pending.append(self)

    PW.__init__ = _patched
    try:
        yield pending
    finally:
        PW.__init__ = orig_init


def _drain_env_ready(pending) -> None:
    err = None
    for w in pending or []:
        try:
            ok, payload = w.result_q.get()
        except Exception as exc:
            ok, payload = False, f"{type(exc).__name__}: {exc}"
        if not ok and err is None:
            err = payload
    if err is not None:
        for w in pending or []:
            try:
                w.close(kill=True)
            except Exception:
                pass
        raise RuntimeError(f"Failed to start ALFWorld worker:\n{err}")


class _Timing:

    def __init__(self):
        import threading as _th
        self.lock = _th.Lock()
        self.t_env_build = 0.0
        self.t_reset = 0.0
        self.t_http = 0.0
        self.t_env_step = 0.0
        self.t_wall = 0.0
        self.n_turns = 0
        self.n_resp_tok = 0
        self.n_prompt_tok = 0
        self.http_max = 0.0
        self.unit_wall: list[float] = []
        self.unit_http: list[float] = []

    def add_turn(self, t_http, t_env, n_p, n_r):
        with self.lock:
            self.t_http += t_http
            self.t_env_step += t_env
            self.n_turns += 1
            self.n_resp_tok += n_r
            self.n_prompt_tok += n_p
            self.http_max = max(self.http_max, t_http)

    def as_dict(self):
        w = self.t_wall or 1e-9
        return {
            "t_wall": round(self.t_wall, 2),
            "t_env_build": round(self.t_env_build, 2),
            "t_reset": round(self.t_reset, 2),
            "sum_t_http": round(self.t_http, 2),
            "sum_t_env_step": round(self.t_env_step, 2),
            "http_max_single": round(self.http_max, 2),
            "unit_wall_max": round(max(self.unit_wall or [0]), 2),
            "unit_wall_mean": round(sum(self.unit_wall) / max(1, len(self.unit_wall)), 2),
            "unit_http_max": round(max(self.unit_http or [0]), 2),
            "n_turns": self.n_turns,
            "n_resp_tok": self.n_resp_tok,
            "n_prompt_tok": self.n_prompt_tok,

            "mean_inflight": round(self.t_http / w, 2),
            "gen_tok_per_s": round(self.n_resp_tok / w, 1),
            "env_share": round(self.t_env_step / max(1e-9, self.t_http + self.t_env_step), 4),
        }


def _turn(base_url, obs_text, *, skill_prompt, max_new_tokens, temperature,
          record_messages):
    user = (skill_prompt + "\n" + obs_text) if skill_prompt else obs_text
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
    msgs_noskill = ([{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": obs_text}]
                    if record_messages else None)
    t0 = time.time()
    try:
        resp = _post_chat(base_url, messages, max_new_tokens=max_new_tokens,
                          temperature=temperature, return_token_ids=True)
        choice = resp["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        kv = choice.get("kvskill", {})
        p_ids = kv.get("prompt_token_ids", [])
        r_ids = kv.get("response_token_ids", [])
    except Exception as exc:
        print(f"[collect] server error: {exc}", flush=True)
        content, p_ids, r_ids = "", [], []
    t_http = time.time() - t0


    empty = not content
    unparseable = (not empty) and _extract_action(content) is None
    if empty:
        content = FALLBACK_EMPTY
    elif unparseable:
        content = FALLBACK_NOACT
    fallback = empty if TRAIN_UNPARSEABLE else (empty or unparseable)
    rec = {
        "prompt_token_ids": p_ids if not fallback else [],
        "response_token_ids": r_ids if not fallback else [],
        "n_prompt": len(p_ids), "n_resp": len(r_ids),
        "fallback": fallback,
        "action_valid": not (empty or unparseable),
        "env_reward": None,

        "anchor": hashlib.md5(obs_text.encode()).hexdigest()[:16],
    }
    if record_messages:
        rec["messages"] = messages
        rec["messages_noskill"] = msgs_noskill
        rec["n_msgs_before"] = len(messages)
    return content, rec, t_http


def _run_collect_wave_indep(base_url, unit_meta, gamefiles, *, seed, max_steps,
                            max_new_tokens, temperature, skill_prompt="",
                            record_messages=False, timing=None,
                            serial_env_build=False):
    from concurrent.futures import ThreadPoolExecutor
    n = len(gamefiles)
    t_wave0 = time.time()


    t0 = time.time()
    mgrs = []
    if serial_env_build:
        for i in range(n):

            mgrs.append(_build_env([gamefiles[i]], seed + i))
    else:
        with _deferred_env_ready() as pending:
            for i in range(n):
                mgrs.append(_build_env([gamefiles[i]], seed + i))
            _drain_env_ready(pending)
    if timing is not None:
        timing.t_env_build = time.time() - t0

    turns: list[list[dict]] = [[] for _ in range(n)]
    won = [False] * n

    def _episode(i: int):
        t_u0 = time.time()
        u_http = 0.0
        mgr = mgrs[i]
        obs, infos = mgr.reset({})
        for _step in range(max_steps):
            content, rec, t_http = _turn(
                base_url, obs["text"][0], skill_prompt=skill_prompt,
                max_new_tokens=max_new_tokens, temperature=temperature,
                record_messages=record_messages)
            u_http += t_http
            turns[i].append(rec)
            t_e0 = time.time()
            obs, rewards, ep_dones, infos = mgr.step([content])
            t_env = time.time() - t_e0
            if timing is not None:
                timing.add_turn(t_http, t_env, rec["n_prompt"], rec["n_resp"])
            try:
                rec["env_reward"] = float(rewards[0])
            except (TypeError, ValueError, IndexError):
                pass
            if bool(ep_dones[0]):
                won[i] = bool(infos[0].get("won", False))
                break
        if timing is not None:
            with timing.lock:
                timing.unit_wall.append(time.time() - t_u0)
                timing.unit_http.append(u_http)


    crashed = []
    with ThreadPoolExecutor(max_workers=max(1, n)) as pool:
        futs = [pool.submit(_episode, i) for i in range(n)]
        for i, f in enumerate(futs):
            try:
                f.result()
            except Exception as exc:
                print(f"[collect] episode {i} crashed: {type(exc).__name__}: {exc}",
                      flush=True)
                crashed.append((i, exc))

    for mgr in mgrs:
        try:
            mgr.envs.close()
        except Exception:
            pass
    if crashed:


        raise RuntimeError(
            f"{len(crashed)} of {n} ALFWorld episodes crashed in the env "
            f"(first: {type(crashed[0][1]).__name__}: {crashed[0][1]})")
    if timing is not None:
        timing.t_wall = time.time() - t_wave0

    out = []
    for i in range(n):
        m = unit_meta[i]
        rec = {"episode_id": m["episode_id"], "sample_idx": m["sample_idx"],
               "gamefile": m["gamefile"], "won": 1 if won[i] else 0,
               "n_turns": len(turns[i]),
               "n_train_turns": sum(1 for t in turns[i]
                                    if not t["fallback"] and t["n_resp"] > 0),
               "turns": turns[i]}
        if record_messages:
            rec["teacher_skill"] = bool(skill_prompt)
        out.append(rec)
    return out


def _run_collect_wave(base_url, unit_meta, gamefiles, *, seed, max_steps,
                      max_new_tokens, temperature, skill_prompt="",
                      record_messages=False, timing=None,
                      serial_env_build=False):
    from skillopt.envs.alfworld.vendor.env_manager import AlfWorldEnvironmentManager
    _t_wave0 = time.time()
    _t0 = time.time()
    if serial_env_build:
        env_manager = _build_env(gamefiles, seed)
    else:
        with _deferred_env_ready() as pending:
            env_manager = _build_env(gamefiles, seed)
            _drain_env_ready(pending)
    if timing is not None:
        timing.t_env_build = time.time() - _t0
    _t0 = time.time()
    obs, infos = env_manager.reset({})
    if timing is not None:
        timing.t_reset = time.time() - _t0
    n = len(obs["text"])
    dones = [False] * n
    won = [False] * n
    turns: list[list[dict]] = [[] for _ in range(n)]

    def _one_turn(i: int, obs_text: str):


        user = (skill_prompt + "\n" + obs_text) if skill_prompt else obs_text
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user}]
        msgs_noskill = ([{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": obs_text}]
                        if record_messages else None)
        _th0 = time.time()
        try:
            resp = _post_chat(base_url, messages, max_new_tokens=max_new_tokens,
                              temperature=temperature, return_token_ids=True)
            choice = resp["choices"][0]
            content = (choice["message"].get("content") or "").strip()
            kv = choice.get("kvskill", {})
            out = (content, kv.get("prompt_token_ids", []),
                   kv.get("response_token_ids", []), messages, msgs_noskill)
        except Exception as exc:
            print(f"[collect] server error unit={i}: {exc}", flush=True)
            out = ("", [], [], messages, msgs_noskill)
        if timing is not None:
            timing.add_turn(time.time() - _th0, 0.0, len(out[1]), len(out[2]))
        return out


    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, n)) as pool:
        for _step in range(max_steps):
            if all(dones):
                break
            actions = ["None"] * n
            active = [i for i in range(n) if not dones[i]]
            futs = {i: pool.submit(_one_turn, i, obs["text"][i]) for i in active}
            for i in active:
                content, p_ids, r_ids, msgs, msgs_noskill = futs[i].result()


                empty = not content
                unparseable = (not empty) and _extract_action(content) is None
                if empty:
                    content = FALLBACK_EMPTY
                elif unparseable:
                    content = FALLBACK_NOACT
                fallback = empty if TRAIN_UNPARSEABLE else (empty or unparseable)
                actions[i] = content
                turn_rec = {
                    "prompt_token_ids": p_ids if not fallback else [],
                    "response_token_ids": r_ids if not fallback else [],
                    "n_prompt": len(p_ids), "n_resp": len(r_ids),
                    "fallback": fallback,


                    "action_valid": not (empty or unparseable),
                    "env_reward": None,
                }
                if record_messages:


                    turn_rec["messages"] = msgs
                    turn_rec["messages_noskill"] = msgs_noskill
                    turn_rec["n_msgs_before"] = len(msgs)
                turns[i].append(turn_rec)

            _te0 = time.time()
            obs, rewards, ep_dones, infos = env_manager.step(actions)
            if timing is not None:
                with timing.lock:
                    timing.t_env_step += time.time() - _te0
            for i in range(n):
                if dones[i]:
                    continue


                if turns[i]:
                    try:
                        turns[i][-1]["env_reward"] = float(rewards[i])
                    except (TypeError, ValueError, IndexError):
                        pass
                if bool(ep_dones[i]):
                    dones[i] = True
                    won[i] = bool(infos[i].get("won", False))

    try:
        env_manager.envs.close()
    except Exception:
        pass
    if timing is not None:
        timing.t_wall = time.time() - _t_wave0

    out = []
    for i in range(n):
        m = unit_meta[i]
        rec = {"episode_id": m["episode_id"], "sample_idx": m["sample_idx"],
               "gamefile": m["gamefile"], "won": 1 if won[i] else 0,
               "n_turns": len(turns[i]),
               "n_train_turns": sum(1 for t in turns[i] if not t["fallback"] and t["n_resp"] > 0),
               "turns": turns[i]}
        if record_messages:

            rec["teacher_skill"] = bool(skill_prompt)
        out.append(rec)
    return out


def run_collect(base_url, episodes, *, group_size, seed, max_steps, max_new_tokens,
                temperature, max_parallel, out_path, skill_content="",
                record_messages=False, lockstep=False, serial_env_build=False):
    skill_prompt = _build_skill_prompt(skill_content)

    units = []
    for ep in episodes:
        for g in range(group_size):
            units.append({"episode_id": ep["id"], "sample_idx": g, "gamefile": ep["gamefile"]})

    runner = _run_collect_wave if lockstep else _run_collect_wave_indep
    all_timing = []
    results = []
    with open(out_path, "w") as fout:
        for w in range(0, len(units), max_parallel):
            wave = units[w:w + max_parallel]
            gamefiles = [u["gamefile"] for u in wave]
            timing = _Timing()

            wave_res = runner(
                base_url, wave, gamefiles, seed=seed + w, max_steps=max_steps,
                max_new_tokens=max_new_tokens, temperature=temperature,
                skill_prompt=skill_prompt, record_messages=record_messages,
                timing=timing, serial_env_build=serial_env_build)
            for r in wave_res:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
                results.append(r)
            n_won = sum(r["won"] for r in wave_res)
            td = timing.as_dict()
            all_timing.append(td)
            print(f"[collect] wave {w // max_parallel}: {len(wave_res)} units, "
                  f"won={n_won}, "
                  f"avg_turns={sum(r['n_turns'] for r in wave_res)/max(1,len(wave_res)):.1f}",
                  flush=True)
            print(f"[collect][timing] mode={'lockstep' if lockstep else 'indep'} "
                  f"{json.dumps(td)}", flush=True)
    try:
        with open(out_path + ".timing.json", "w") as f:
            json.dump({"mode": "lockstep" if lockstep else "indep",
                       "waves": all_timing}, f, indent=2)
    except Exception:
        pass
    return results


def run_eval(base_url, episodes, *, seed, max_steps, max_new_tokens, temperature,
             max_parallel, out_root, model, skill_content="", wave_parallel=1):
    from skillopt import model as sk_model
    from skillopt.envs.alfworld.rollout import run_alfworld_batch

    sk_model.set_target_backend("qwen_chat")
    sk_model.set_target_deployment(model)

    base_url = base_url.split(",")[-1].strip()
    sk_model.configure_qwen_chat(base_url=base_url, target_base_url=base_url,
                                 target_temperature=temperature,
                                 target_max_tokens=max_new_tokens,
                                 target_timeout_seconds=600)


    starts = list(range(0, len(episodes), max_parallel))
    waves = [episodes[w:w + max_parallel] for w in starts]


    t0 = time.time()
    with _deferred_env_ready() as pending:
        mgrs = [_build_env([e["gamefile"] for e in wv], seed + w)
                for w, wv in zip(starts, waves)]
        _drain_env_ready(pending)
    print(f"[eval] {len(waves)} wave(s) x <= {max_parallel} episodes; "
          f"env build {time.time() - t0:.1f}s; wave_parallel={wave_parallel}",
          flush=True)

    def _one_wave(k):
        wave, mgr = waves[k], mgrs[k]
        res = run_alfworld_batch(
            env_manager=mgr, skill_content=skill_content, max_steps=max_steps,
            out_root=os.path.join(out_root, f"wave{k}"),
            max_api_workers=len(wave), max_completion_tokens=max_new_tokens,
            result_ids=[e["id"] for e in wave])
        try:
            mgr.envs.close()
        except Exception:
            pass
        for e, r in zip(wave, res):
            r["episode_id"] = e["id"]
        print(f"[eval] wave {k}: won {sum(int(r['hard']) for r in res)}/{len(res)}",
              flush=True)
        return res

    if wave_parallel <= 1 or len(waves) == 1:
        out = [_one_wave(k) for k in range(len(waves))]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(wave_parallel, len(waves))) as pool:
            out = list(pool.map(_one_wave, range(len(waves))))
    all_results = [r for res in out for r in res]
    return all_results


def _resolve(gf: str) -> str:
    root = os.environ.get("ALFWORLD_DATA", "")
    return gf if os.path.isabs(gf) else os.path.abspath(os.path.join(root, gf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "collect"], required=True)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")

    ap.add_argument("--episodes_json", default="", help="JSON list of {id,gamefile}")
    ap.add_argument("--split_dir", default="")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = all episodes")
    ap.add_argument("--group_size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--max_new_tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_parallel", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skill_file", default="",
                    help="path to a text skill injected via the SkillOpt user "
                         "prompt. eval mode: the unified-protocol text-skill "
                         "baseline. collect mode: TEACHER rollouts for context "
                         "distillation (skill in context, per-turn token ids "
                         "logged). Empty = no skill text.")
    ap.add_argument("--eval_wave_parallel", type=int,
                    default=int(os.environ.get("KVSKILL_ALF_EVAL_WAVES", "1")),
                    help="eval mode only: how many SkillOpt run_alfworld_batch "
                         "waves to run at once. 1 = serial (server fed by a "
                         "single barriered wave at a time). Also settable via "
                         "KVSKILL_ALF_EVAL_WAVES so other callers need no change.")
    ap.add_argument("--serial_env_build", action="store_true",
                    help="build the wave's env processes one at a time and wait "
                         "for each to finish initialising, instead of overlapping "
                         "the initialisations (the default).")
    ap.add_argument("--lockstep", action="store_true",
                    help="collect mode only: use the shared-vector-env runner "
                         "(one env, every unit blocked on the slowest generation "
                         "of each env step) instead of the independent runner. "
                         "Kept for A/B measurement; see _run_collect_wave_indep.")
    ap.add_argument("--record_messages", action="store_true",
                    help="collect mode only: store, per turn, the message list "
                         "actually sent, its skill-free twin and n_msgs_before "
                         "(enough to rebuild the exact student-side prompt "
                         "offline). Same flag name/meaning as officeqa_collect.")
    a = ap.parse_args()

    if a.episodes_json:
        with open(a.episodes_json) as f:
            episodes = json.load(f)
    else:
        episodes = load_split_items(a.split_dir, a.split)
    if a.limit > 0:
        episodes = episodes[:a.limit]
    episodes = [{"id": e["id"], "gamefile": _resolve(e["gamefile"]),
                 "task_type": e.get("task_type", "")} for e in episodes]
    print(f"[alfworld_collect] mode={a.mode} episodes={len(episodes)} "
          f"G={a.group_size} base_url={a.base_url}", flush=True)

    if a.mode == "collect":
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        skill_content = ""
        if a.skill_file:
            with open(a.skill_file) as f:
                skill_content = f.read()
            print(f"[alfworld_collect] TEACHER collect: text skill in the user "
                  f"prompt: {a.skill_file} ({len(skill_content)} chars)", flush=True)
        if a.group_size > 1 and a.temperature == 0.0:
            print("[alfworld_collect] WARNING: --mode collect with --temperature 0.0 "
                  "gives G near-identical rollouts -> ~zero group variance. Pass "
                  "--temperature > 0 for RL collection.", flush=True)
        results = run_collect(
            a.base_url, episodes, group_size=a.group_size, seed=a.seed,
            max_steps=a.max_steps, max_new_tokens=a.max_new_tokens,
            temperature=a.temperature, max_parallel=a.max_parallel, out_path=a.out,
            skill_content=skill_content, record_messages=a.record_messages,
            lockstep=a.lockstep, serial_env_build=a.serial_env_build)
        won = sum(r["won"] for r in results)
        print(f"[collect] DONE units={len(results)} won={won} "
              f"({won/max(1,len(results)):.3f})", flush=True)
    else:
        os.makedirs(a.out, exist_ok=True)
        skill_content = ""
        if a.skill_file:
            with open(a.skill_file) as f:
                skill_content = f.read()
        results = run_eval(
            a.base_url, episodes, seed=a.seed, max_steps=a.max_steps,
            max_new_tokens=a.max_new_tokens, temperature=a.temperature,
            max_parallel=a.max_parallel, out_root=a.out, model=a.model,
            skill_content=skill_content, wave_parallel=a.eval_wave_parallel)
        n = len(results)
        won = sum(int(r["hard"]) for r in results)
        mode = "text-skill" if a.skill_file else "kvskill-theta"
        summary = {"benchmark": "ALFWorld", "mode": mode, "model": a.model,
                   "skill_file": a.skill_file,
                   "n": n, "won": won, "success_rate": won / max(1, n),
                   "per_episode": [{"id": r.get("episode_id", r.get("id")),
                                    "hard": r.get("hard"), "n_turns": r.get("n_turns"),
                                    "task_type": r.get("task_type")} for r in results]}
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("=== ALFWORLD θ-EVAL SUMMARY ===", flush=True)
        print(json.dumps({k: summary[k] for k in ("n", "won", "success_rate")}, indent=2),
              flush=True)


if __name__ == "__main__":
    main()
