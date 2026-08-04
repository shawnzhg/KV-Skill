
"""vLLM operator server — θ-server-compatible OpenAI endpoint on AsyncLLM."""
from __future__ import annotations

import argparse
import asyncio
import json as _json
import os
import threading
import time
import uuid

from kvskill.agentic.chat_protocol import (
    _normalize_history_tool_calls, parse_qwen_tool_calls, thinking_kwargs)


class _Trace:

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "a", buffering=1)
        self._lock = threading.Lock()
        self.inflight = 0
        self.t0 = time.time()

    def enter(self) -> int:
        with self._lock:
            self.inflight += 1
            return self.inflight

    def leave(self) -> None:
        with self._lock:
            self.inflight -= 1

    def write(self, rec: dict) -> None:
        with self._lock:
            self._f.write(_json.dumps(rec) + "\n")

    async def sampler(self, period: float = 1.0):
        while True:
            await asyncio.sleep(period)
            self.write({"k": "gauge", "t": round(time.time() - self.t0, 3),
                        "inflight": self.inflight})


_TRACE: _Trace | None = None
_TEMPLATE_POOL = None


def read_payload_meta(path) -> dict:
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.metadata() or {}


def publish_kvskill_env(pmeta: dict, theta_payload) -> None:
    os.environ["KVSKILL_CN_PATH"] = str(theta_payload)
    os.environ["KVSKILL_CN_SHAPE"] = ",".join(
        (pmeta["cn_ds"], pmeta["cn_dm"], pmeta["cn_r"], pmeta["cn_nlayers"]))
    root = os.environ.get("VLLM_CACHE_ROOT") or os.path.expanduser("~/.cache/vllm")
    pd = "_pd" if pmeta.get("cn_per_depth") == "1" else ""
    tag = f"cn_ds{pmeta['cn_ds']}_r{pmeta['cn_r']}{pd}"
    if not root.rstrip("/").endswith(tag):
        os.environ["VLLM_CACHE_ROOT"] = os.path.join(root, tag)
    print(f"[op_server] KV-SKILL payload: depths={pmeta.get('cn_depths')} "
          f"d_s={pmeta['cn_ds']} r={pmeta['cn_r']} L={pmeta['cn_nlayers']} "
          f"stage={pmeta.get('stage')} VLLM_CACHE_ROOT="
          f"{os.environ['VLLM_CACHE_ROOT']}", flush=True)


def build_engine(args, *, is_kvskill: bool = False):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    kw = dict(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=False,
        seed=args.seed,
        enable_prefix_caching=bool(args.prefix_caching),


        limit_mm_per_prompt={"image": 0, "video": 0},
    )

    if getattr(args, "enable_lora", False):
        kw.update(enable_lora=True, max_loras=int(args.max_loras),
                  max_lora_rank=int(args.max_lora_rank))
    if is_kvskill:


        kw["worker_extension_cls"] = (
            "kvskill.vllm_patch.SkillWorkerExtension")
    else:
        from vllm.config import KVTransferConfig
        kw["kv_transfer_config"] = KVTransferConfig(
            kv_connector="SkillConnector",
            kv_role="kv_both",
            kv_connector_module_path="kvskill.vllm_inject.skill_connector",
        )


        kw["worker_extension_cls"] = (
            "kvskill.vllm_inject.worker_ext.KvskillWorkerExtension")
    return AsyncLLM.from_engine_args(AsyncEngineArgs(**kw))


def build_app(args):


    _pmeta = read_payload_meta(args.theta_payload)
    is_kvskill = _pmeta.get("cn") == "1"
    if is_kvskill:
        publish_kvskill_env(_pmeta, args.theta_payload)
    else:
        os.environ["KVSKILL_THETA_PATH"] = str(args.theta_payload)

        from kvskill.vllm_inject import publish_op_payload_env
        publish_op_payload_env(_pmeta)
        if int(_pmeta.get("op_slot_r", "0") or 0) > 0:
            print(f"[op_server] operator v2 payload: slot r={_pmeta['op_slot_r']}", flush=True)

        if _pmeta.get("op_gdn") == "1":
            os.environ["KVSKILL_GDN_PATCH"] = "1"
            print(f"[op_server] v3-B GDN operator payload "
                  f"(hook={_pmeta.get('op_gdn_hook')})", flush=True)

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    engine = build_engine(args, is_kvskill=is_kvskill)
    app = FastAPI()
    state = {"version": 0, "lora": None, "lora_version": 0}

    global _TRACE
    trace_path = os.environ.get("KVSKILL_OP_TRACE", "").strip()
    if trace_path:
        _TRACE = _Trace(trace_path)
        print(f"[op_server] request trace -> {trace_path}", flush=True)


    gate = {"open": asyncio.Event(), "inflight": 0, "idle": asyncio.Event()}
    gate["open"].set()
    gate["idle"].set()

    def _template_ids(messages, tools):
        norm = _normalize_history_tool_calls(messages)
        ids = tokenizer.apply_chat_template(
            norm, tools=tools, tokenize=True, add_generation_prompt=True,
            **thinking_kwargs())
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return list(ids)

    @app.on_event("startup")
    async def _startup():
        if _TRACE is not None:
            asyncio.create_task(_TRACE.sampler())

    @app.get("/health")
    async def health():
        return {"ok": True, "version": state["version"],
                "prefix_caching": bool(args.prefix_caching)}

    @app.post("/reload")
    async def reload(body: dict):
        path = str(body["path"])

        gate["open"].clear()
        try:

            await asyncio.wait_for(gate["idle"].wait(), timeout=300)
        except asyncio.TimeoutError:
            gate["open"].set()
            return JSONResponse({"ok": False, "error": "reload timed out waiting "
                                 f"for {gate['inflight']} in-flight requests"},
                                status_code=503)
        try:

            if is_kvskill:
                kind = read_payload_meta(path)
                assert kind.get("cn") == "1", \
                    f"/reload on a KV-Skill engine requires a KV-Skill payload: {path}"
                os.environ["KVSKILL_CN_PATH"] = path
                await engine.collective_rpc("kvskill_cn_reload", args=(path,))
            else:
                os.environ["KVSKILL_THETA_PATH"] = path

                from kvskill.vllm_inject.skill_connector import reload_theta
                reload_theta(path)

                await engine.collective_rpc("kvskill_reload_theta", args=(path,))


            if getattr(args, "prefix_caching", False):
                ok = await engine.reset_prefix_cache(reset_running_requests=True)
                if not ok:
                    return JSONResponse(
                        {"ok": False, "error": "reset_prefix_cache failed after a "
                         "θ swap — refusing to serve possibly-stale KV"},
                        status_code=500)
            state["version"] += 1
        finally:
            gate["open"].set()
        return {"ok": True, "version": state["version"]}

    @app.post("/load_lora")
    async def load_lora(body: dict):
        if not getattr(args, "enable_lora", False):
            return JSONResponse({"ok": False, "error": "server started without "
                                 "--enable_lora"}, status_code=400)
        path = str(body["path"])
        from vllm.lora.request import LoRARequest
        gate["open"].clear()
        try:
            await asyncio.wait_for(gate["idle"].wait(), timeout=300)
        except asyncio.TimeoutError:
            gate["open"].set()
            return JSONResponse({"ok": False, "error": "load_lora timed out "
                                 f"waiting for {gate['inflight']} in-flight "
                                 "requests"}, status_code=503)
        try:
            state["lora_version"] += 1
            new = LoRARequest(f"adapter_v{state['lora_version']}",
                              state["lora_version"], path)
            ok = await engine.add_lora(new)
            if not ok:
                return JSONResponse({"ok": False, "error": f"add_lora({path}) "
                                     "failed"}, status_code=500)
            old = state["lora"]
            state["lora"] = new
            if old is not None:
                try:
                    await engine.remove_lora(old.lora_int_id)
                except Exception as exc:
                    print(f"[op_server] remove_lora({old.lora_int_id}) failed: "
                          f"{exc}", flush=True)
            if getattr(args, "prefix_caching", False):
                ok = await engine.reset_prefix_cache(reset_running_requests=True)
                if not ok:
                    return JSONResponse(
                        {"ok": False, "error": "reset_prefix_cache failed after "
                         "a LoRA swap — refusing to serve possibly-stale KV"},
                        status_code=500)
        finally:
            gate["open"].set()
        return {"ok": True, "lora_version": state["lora_version"]}

    @app.post("/v1/chat/completions")
    async def chat(body: dict):


        if not gate["open"].is_set():
            await gate["open"].wait()
        gate["inflight"] += 1
        gate["idle"].clear()
        tinfo: dict = {}
        if _TRACE is not None:
            tinfo["inflight"] = _TRACE.enter()
            tinfo["t0"] = time.time()
        try:
            return await _chat(body, tinfo)
        finally:
            gate["inflight"] -= 1
            if gate["inflight"] == 0:
                gate["idle"].set()
            if _TRACE is not None:
                _TRACE.leave()
                tinfo["k"] = "req"
                tinfo["t_end"] = round(time.time() - _TRACE.t0, 4)
                tinfo["t0"] = round(tinfo["t0"] - _TRACE.t0, 4)
                _TRACE.write(tinfo)

    async def _chat(body: dict, tinfo: dict):
        messages = body["messages"]
        tools = body.get("tools")
        max_new = int(body.get("max_tokens", 1024))

        temperature = float(body.get("temperature", 1.0))
        want_ids = bool(body.get("kvskill_return_token_ids", False))


        want_lp = bool(body.get("kvskill_return_logprobs", False))

        _t_arrive = time.time()


        if _TEMPLATE_POOL is not None:
            prompt_ids = await asyncio.get_running_loop().run_in_executor(
                _TEMPLATE_POOL, _template_ids, messages, tools)
        else:
            prompt_ids = _template_ids(messages, tools)
        tinfo["t_templ"] = round(time.time() - _t_arrive, 4)
        tinfo["n_prompt"] = len(prompt_ids)
        if len(prompt_ids) >= args.max_model_len:

            msg = {"role": "assistant", "content": ""}
            choice = {"index": 0, "message": msg, "finish_reason": "length"}
            if want_ids:
                choice["kvskill"] = {"prompt_token_ids": [],
                                     "response_token_ids": []}
            return JSONResponse({"id": "cmpl-too-long", "object":
                                 "chat.completion", "choices": [choice]})

        max_new = min(max_new, args.max_model_len - len(prompt_ids))


        sp = (SamplingParams(temperature=temperature, max_tokens=max_new,
                             top_p=1.0, top_k=-1, logprobs=0) if want_lp else
              SamplingParams(temperature=temperature, max_tokens=max_new,
                             top_p=1.0, top_k=-1))
        req_id = f"op-{uuid.uuid4().hex}"
        final = None
        _t_sub = time.time()
        _t_first = None

        _lora_kw = {"lora_request": state["lora"]} if state["lora"] else {}
        async for out in engine.generate(
                prompt={"prompt_token_ids": prompt_ids},
                sampling_params=sp, request_id=req_id, **_lora_kw):
            if _t_first is None:
                _t_first = time.time()
            final = out

        tinfo["t_ttft"] = round((_t_first or time.time()) - _t_sub, 4)
        tinfo["t_dec"] = round(time.time() - (_t_first or _t_sub), 4)
        comp = final.outputs[0]
        resp_ids = list(comp.token_ids)
        tinfo["n_resp"] = len(resp_ids)
        raw_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
        finish = "stop" if comp.finish_reason == "stop" else "length"

        msg = {"role": "assistant", "content": raw_text}
        if tools is not None:
            content, tool_calls = parse_qwen_tool_calls(raw_text)
            msg["content"] = content
            if tool_calls:
                msg["tool_calls"] = tool_calls
                finish = "tool_calls"
        choice = {"index": 0, "message": msg, "finish_reason": finish}
        if want_ids:
            choice["kvskill"] = {"prompt_token_ids": prompt_ids,
                                 "response_token_ids": resp_ids}
            if want_lp:


                lps = comp.logprobs or []
                out_lp = []
                for i, tid in enumerate(resp_ids):
                    v = float("nan")
                    try:
                        e = lps[i].get(tid) if i < len(lps) else None
                        if e is not None:
                            v = float(e.logprob)
                    except Exception:
                        v = float("nan")
                    out_lp.append(v)
                choice["kvskill"]["response_logprobs"] = out_lp
        return JSONResponse({"id": req_id, "object": "chat.completion",
                             "choices": [choice]})

    return app


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta_payload", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--port", type=int, default=8400)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max_model_len", type=int, default=49152)
    ap.add_argument("--max_num_seqs", type=int, default=64)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--prefix_caching", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="vLLM automatic prefix caching (default on; "
                         "--no-prefix_caching to disable)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enable_lora", action="store_true",
                    help="ablation LoRA face (opt-in, default off = byte-"
                         "identical engine): arms enable_lora on the engine and "
                         "the /load_lora hot-swap endpoint; chat requests then "
                         "carry the current adapter")
    ap.add_argument("--max_lora_rank", type=int, default=16)
    ap.add_argument("--max_loras", type=int, default=2)
    ap.add_argument("--template_threads", type=int, default=0,
                    help="run chat templating + tokenization in a thread pool of "
                         "this size instead of inline on the event loop "
                         "(0 = inline, the default). Output ids are identical "
                         "either way; this only stops one long prompt from "
                         "stalling every other stream.")
    a = ap.parse_args()

    global _TEMPLATE_POOL
    if a.template_threads > 0:
        from concurrent.futures import ThreadPoolExecutor
        _TEMPLATE_POOL = ThreadPoolExecutor(max_workers=a.template_threads,
                                            thread_name_prefix="tmpl")

    app = build_app(a)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
