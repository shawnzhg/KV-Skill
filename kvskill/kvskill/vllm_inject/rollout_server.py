"""vLLM rollout server for KV-skill RL."""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _model_type(model: str) -> str:
    from transformers import AutoConfig
    return str(getattr(AutoConfig.from_pretrained(model), "model_type", ""))


def build_llm(args, p_meta):
    import os

    from vllm import LLM
    from vllm.config import KVTransferConfig

    mt = _model_type(args.model)
    gptoss = mt == "gpt_oss"
    glm = mt == "glm4_moe_lite"
    if gptoss:

        os.environ["KVSKILL_GPTOSS_PATCH"] = "1"
        print("[rollout-server] gpt_oss model: OAIAttention operator patch "
              "enabled (compile mode, no GDN config)", flush=True)
    if glm:
        os.environ["KVSKILL_GLM_PATCH"] = "1"
        print("[rollout-server] glm4_moe_lite model: MLA operator patch "
              "enabled (compile mode, no GDN config)", flush=True)

    kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,


        max_num_seqs=args.max_num_seqs,
        trust_remote_code=False,
        seed=args.seed,

        enable_prefix_caching=bool(getattr(args, "prefix_caching", False)),
        kv_transfer_config=KVTransferConfig(
            kv_connector="SkillConnector",
            kv_role="kv_both",
            kv_connector_module_path="kvskill.vllm_inject.skill_connector",
        ),

        worker_extension_cls="kvskill.vllm_inject.worker_ext.KvskillWorkerExtension",
    )
    if not (gptoss or glm):
        kwargs["additional_config"] = {"gdn_prefill_backend": "triton"}


    if getattr(args, "sleep_mode", False):
        kwargs["enable_sleep_mode"] = True

    try:
        return LLM(**kwargs, logprobs_mode="processed_logprobs")
    except TypeError:
        print("[rollout-server] logprobs_mode arg unsupported; raw logprobs "
              "(ok: temperature 1.0, no top-k/p)", flush=True)
        return LLM(**kwargs)


class RolloutService:
    def __init__(self, args):
        import os

        from safetensors import safe_open

        os.environ["KVSKILL_THETA_PATH"] = str(args.theta_payload)
        with safe_open(args.theta_payload, framework="pt", device="cpu") as f:
            meta = f.metadata()
        self.p = int(meta["p"])
        self.placeholder = int(meta["placeholder_token_id"])


        from kvskill.vllm_inject import publish_op_payload_env
        publish_op_payload_env(meta)

        if meta.get("op_gdn") == "1":
            os.environ["KVSKILL_GDN_PATCH"] = "1"
            print(f"[rollout-server] v3-B GDN operator payload "
                  f"(hook={meta.get('op_gdn_hook')}): GDN static-W patch enabled",
                  flush=True)
        self.theta_version = 0
        self.sleep_enabled = bool(getattr(args, "sleep_mode", False))
        self.sleeping = False
        self.llm = build_llm(args, meta)
        self.lock = threading.Lock()
        print(f"[rollout-server] engine up (p={self.p}, "
              f"placeholder={self.placeholder}, "
              f"sleep_mode={self.sleep_enabled})", flush=True)

    def _assert_awake(self, ep: str):
        if self.sleeping:
            raise RuntimeError(
                f"{ep} while server is asleep (weights off-GPU): POST /wake first")

    def sleep(self, level: int = 1) -> dict:
        if not self.sleep_enabled:
            raise RuntimeError("/sleep requires the server to run with --sleep_mode")
        import time
        with self.lock:
            if self.sleeping:
                return {"ok": True, "sleeping": True, "noop": True}
            t0 = time.time()
            self.llm.sleep(level=level)
            self.sleeping = True
            dt = time.time() - t0
        print(f"[rollout-server] asleep (level={level}) in {dt:.1f}s", flush=True)
        return {"ok": True, "sleeping": True, "t_sleep": dt}

    def wake(self) -> dict:
        if not self.sleep_enabled:
            raise RuntimeError("/wake requires the server to run with --sleep_mode")
        import time
        with self.lock:
            if not self.sleeping:
                return {"ok": True, "sleeping": False, "noop": True}
            t0 = time.time()
            self.llm.wake_up()
            self.sleeping = False
            dt = time.time() - t0
        print(f"[rollout-server] awake in {dt:.1f}s", flush=True)
        return {"ok": True, "sleeping": False, "t_wake": dt}

    def reload(self, path: str) -> int:
        from kvskill.vllm_inject.skill_connector import reload_theta_rpc
        with self.lock:
            self._assert_awake("/reload")
            versions = self.llm.collective_rpc(reload_theta_rpc, args=(path,))
        self.theta_version = int(versions[0]) if versions else self.theta_version + 1
        return self.theta_version

    def generate(self, prompts, *, max_new_tokens: int, temperature: float,
                 stop_token_ids: list[int]) -> list[dict]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        ph = [self.placeholder] * self.p
        reqs = [TokensPrompt(prompt_token_ids=ph + list(ids)) for ids in prompts]
        sp = SamplingParams(
            temperature=temperature, top_p=1.0, top_k=-1,
            max_tokens=max_new_tokens, logprobs=0,
            stop_token_ids=list(stop_token_ids), detokenize=False,
        )
        with self.lock:
            self._assert_awake("/generate")
            outs = self.llm.generate(reqs, sp)

        stop_set = set(stop_token_ids)
        results = []
        for o in outs:
            seq = o.outputs[0]
            tids = list(seq.token_ids)
            lps = seq.logprobs or []
            row_lp = []
            for t, entry in zip(tids, lps):
                assert entry is not None and t in entry, (
                    f"sampled-token logprob missing for token {t}")
                row_lp.append(float(entry[t].logprob))


            while tids and tids[-1] in stop_set:
                tids.pop()
                if row_lp:
                    row_lp.pop()
            assert len(row_lp) == len(tids), (len(row_lp), len(tids))
            results.append({
                "token_ids": tids,
                "logprobs": row_lp,
                "finish_reason": seq.finish_reason,
            })
        return results


def _make_handler(svc: RolloutService):
    class _Handler(BaseHTTPRequestHandler):
        def _json(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"ok": True, "version": svc.theta_version,
                                 "p": svc.p, "sleeping": svc.sleeping})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0") or 0)
                data = json.loads(self.rfile.read(n).decode() or "{}")
                if self.path == "/reload":
                    v = svc.reload(data["path"])
                    self._json(200, {"ok": True, "version": v})
                elif self.path == "/sleep":
                    self._json(200, svc.sleep(level=int(data.get("level", 1))))
                elif self.path == "/wake":
                    self._json(200, svc.wake())
                elif self.path == "/generate":
                    res = svc.generate(
                        data["prompts"],
                        max_new_tokens=int(data["max_new_tokens"]),
                        temperature=float(data.get("temperature", 1.0)),
                        stop_token_ids=list(data.get("stop_token_ids", [])),
                    )
                    self._json(200, {"results": res})
                else:
                    self._json(404, {"error": "not found"})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._json(500, {"error": f"{type(exc).__name__}: {exc}",
                                 "traceback": traceback.format_exc()})

        def log_message(self, *a):
            return

    return _Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta_payload", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--prefix_caching", action="store_true")
    ap.add_argument("--sleep_mode", action="store_true",
                    help="enable engine sleep mode (single-GPU colocate: "
                         "/sleep offloads weights to CPU during the learner "
                         "phase, /wake restores them). Off = audited two-GPU "
                         "behavior, byte-identical.")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_num_seqs", type=int, default=128,
                    help="cap concurrent seqs (<= Mamba blocks at low gpu util)")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    svc = RolloutService(a)
    httpd = ThreadingHTTPServer((a.host, a.port), _make_handler(svc))
    print(f"[rollout-server] READY on http://{a.host}:{a.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
