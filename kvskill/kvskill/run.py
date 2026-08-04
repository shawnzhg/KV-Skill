"""Single-command driver for one KV-Skill cell: backbone, benchmark, starting point."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


BACKBONES = ("35b", "4b", "glm", "gptoss")
TASKS = ("searchqa", "livemath", "docvqa", "csqa", "openbookqa", "arc",
         "stark_prime", "stark_mag", "stark_prime_type")


MODEL_ID = {
    "35b": "Qwen/Qwen3.6-35B-A3B",
    "glm": "zai-org/GLM-4.7-Flash",
    "gptoss": "openai/gpt-oss-20b",
    "4b": "Qwen/Qwen3.5-4B",
}


VISION_BACKBONES = {"35b", "4b"}

MCQ_TASKS = {"csqa", "openbookqa", "arc"}
STARK_TASKS = {"stark_prime", "stark_mag", "stark_prime_type"}


BACKBONE_UTIL = {"35b": 0.75, "glm": 0.75, "gptoss": 0.45, "4b": 0.55}
BACKBONE_SLEEP = {"35b": True, "glm": True, "gptoss": False, "4b": False}
GRAD_CHECKPOINT = {"35b": True, "glm": True, "gptoss": True, "4b": True}


DCHUNK = {"35b": 32, "glm": 8, "gptoss": 8, "4b": 32}
PCHUNK = {"35b": 8, "glm": 8, "gptoss": 4, "4b": 8}


DOCVQA_GATES_GEN_CHUNK = 16


_DEFAULT_FACE = dict(train_maxnew=4096, val_maxnew=8000, test_maxnew=8000, maxlen=12288)
TASK_FACE = {
    "searchqa": dict(train_maxnew=1024, val_maxnew=0, test_maxnew=2048, maxlen=8192),
    "docvqa": dict(train_maxnew=512, val_maxnew=2048, test_maxnew=2048, maxlen=20480),
}
for _t in MCQ_TASKS:
    TASK_FACE[_t] = dict(train_maxnew=1024, val_maxnew=2048, test_maxnew=2048, maxlen=4096)
for _t in STARK_TASKS:
    TASK_FACE[_t] = dict(train_maxnew=2048, val_maxnew=4096, test_maxnew=4096, maxlen=8192)


def task_face(task: str) -> dict:
    return TASK_FACE.get(task, _DEFAULT_FACE)


def resolve_maxlen(task: str, backbone: str) -> int:
    maxlen = task_face(task)["maxlen"]
    if backbone == "gptoss" and task in MCQ_TASKS:
        maxlen = 8192
    return maxlen


_MCQ_STARK_UTIL = {"35b": 0.88, "glm": 0.88, "4b": 0.70, "gptoss": 0.45}
UTIL_OVERRIDE = {

    "docvqa": {"35b": 0.90, "4b": 0.72},
}
for _t in MCQ_TASKS | STARK_TASKS:
    UTIL_OVERRIDE[_t] = dict(_MCQ_STARK_UTIL)

MAXSEQS_OVERRIDE = {"docvqa": 256}
for _t in MCQ_TASKS:
    MAXSEQS_OVERRIDE[_t] = 256
for _t in STARK_TASKS:
    MAXSEQS_OVERRIDE[_t] = 128
DEFAULT_MAX_NUM_SEQS = 128


def gpu_mem_util(task: str, backbone: str) -> float:
    return UTIL_OVERRIDE.get(task, {}).get(backbone, BACKBONE_UTIL[backbone])


def max_num_seqs(task: str) -> int:
    return MAXSEQS_OVERRIDE.get(task, DEFAULT_MAX_NUM_SEQS)


def parity_abs_tol(task: str, backbone: str) -> float:
    if backbone == "4b" or task in MCQ_TASKS or task in STARK_TASKS:
        return 0.25
    return 0.0


RANDV_PROBE = 3.0


GATES_EVAL_LIMIT = 16
GATES_MAX_NEW = 256
GATES_N_PROBE = 4
GATES_PROBE_LEN = 512


PARITY_N = 24
PARITY_MAX_NEW = 256
PARITY_FACTOR = 2.0


PROMPTS_PER_STEP = 8
GROUP_SIZE = 8


DEFAULT_BETA_KL_BY_TASK = {"docvqa": 0.03}
FALLBACK_BETA_KL = 0.01
DEFAULT_LR = 0.0001
DEFAULT_OP_GB_LR = 0.001
DEFAULT_BETA_ENT = 0.05


DEFAULT_MAX_PROMPT_TOKENS = 3072
DOCVQA_MAX_PROMPT_TOKENS = 20480


DOCVQA_MM_ROLLOUT_CHUNK = 8
DOCVQA_MM_CACHE_ITEMS = 128
DOCVQA_EVAL_MM_CHUNK = 1


SEED_REFINE = 1
SEED_FIT_ITEMS = 64
SEED_INJ_TARGET = 0.05


TRAINABILITY_LO = 0.02
TRAINABILITY_HI = 2.0


SERVER_HEALTH_TIMEOUT_S = 360 * 5
SERVER_HEALTH_POLL_S = 5


def artifact_ds_suffix(d_s: int) -> str:
    return "" if d_s == 256 else f"-ds{d_s}"


def theta0_artifact_dir(root: Path, task: str, backbone: str, r: int, d_s: int) -> Path:

    return root / "runs" / "artifacts" / f"{task}-{backbone}-theta0{artifact_ds_suffix(d_s)}-r{r}"


def seed_artifact_dir(root: Path, task: str, backbone: str, r: int, d_s: int) -> Path:
    return (root / "runs" / "artifacts"
            / f"{task}-{backbone}-kvskill-seed{artifact_ds_suffix(d_s)}-r{r}-fitr{SEED_REFINE}")


def run_out_dir(root: Path, task: str, backbone: str, r: int, d_s: int, seed: int,
                 start: str, out_override: Optional[str]) -> Path:


    if out_override:
        return Path(out_override)
    tag = "-skill" if start == "skill" else ""
    return (root / "runs" / "rl"
            / f"kvskill-{backbone}-{task}{artifact_ds_suffix(d_s)}-r{r}-s{seed}{tag}")


def gates_json_path(root: Path, backbone: str, task: str, r: int, d_s: int) -> Path:
    return (root / "runs" / "kvskill" / "gates"
            / f"{backbone}-{task}{artifact_ds_suffix(d_s)}-r{r}-initgates.json")


def parity_json_path(root: Path, backbone: str, task: str, r: int, d_s: int) -> Path:
    return (root / "runs" / "kvskill" / "gates"
            / f"{backbone}-{task}{artifact_ds_suffix(d_s)}-r{r}-parity.json")


def pick_port(port_off: int = 0) -> int:

    job_id = int(os.environ.get("SLURM_JOB_ID", "0") or 0)
    return 23000 + (job_id % 6000) + port_off * 37


def resolve_root() -> Path:
    kv_root = os.environ.get("KVSKILL_ROOT")
    if kv_root:
        return Path(kv_root)

    return Path(__file__).resolve().parent.parent


def resolve_pythonpath_root() -> Path:
    kv_root = os.environ.get("KVSKILL_ROOT")
    if kv_root:
        return Path(kv_root) / "code" / "kvskill"
    return Path(__file__).resolve().parent.parent


def learner_python(root: Path) -> str:
    return os.environ.get("KVSKILL_LEARNER_PYTHON") or str(root / "envs" / "eval" / "bin" / "python")


def server_python(root: Path) -> str:
    return os.environ.get("KVSKILL_SERVER_PYTHON") or str(root / "envs" / "vllm" / "bin" / "python")


@dataclass
class Cell:
    backbone: str
    task: str
    start: str
    seed: int
    r: int
    d_s: int
    steps: int
    beta_kl: float
    lr: float
    root: Path
    pythonpath_root: Path
    learner_py: str
    server_py: str
    model_id: str
    theta0_dir: Path
    seed_dir: Optional[Path]
    theta_start: Path
    out_dir: Path
    gates_json: Path
    parity_json: Path
    port: int
    gmu: float
    mns: int
    maxlen: int
    sleep: bool
    dchunk: int
    pchunk: int
    abs_tol: float


def resolve_cell(args: argparse.Namespace) -> Cell:
    root = resolve_root()
    pyroot = resolve_pythonpath_root()
    backbone, task = args.backbone, args.task
    r, d_s = args.r, args.d_s
    beta_kl = args.beta_kl if args.beta_kl is not None else \
        DEFAULT_BETA_KL_BY_TASK.get(task, FALLBACK_BETA_KL)

    theta0_dir = theta0_artifact_dir(root, task, backbone, r, d_s)
    seed_dir = seed_artifact_dir(root, task, backbone, r, d_s) if args.start == "skill" else None
    theta_start = seed_dir if args.start == "skill" else theta0_dir

    return Cell(
        backbone=backbone, task=task, start=args.start, seed=args.seed, r=r, d_s=d_s,
        steps=args.steps, beta_kl=beta_kl, lr=args.lr,
        root=root, pythonpath_root=pyroot,
        learner_py=learner_python(root), server_py=server_python(root),
        model_id=MODEL_ID[backbone],
        theta0_dir=theta0_dir, seed_dir=seed_dir, theta_start=theta_start,
        out_dir=run_out_dir(root, task, backbone, r, d_s, args.seed, args.start, args.out),
        gates_json=gates_json_path(root, backbone, task, r, d_s),
        parity_json=parity_json_path(root, backbone, task, r, d_s),
        port=pick_port(), gmu=gpu_mem_util(task, backbone), mns=max_num_seqs(task),
        maxlen=resolve_maxlen(task, backbone), sleep=BACKBONE_SLEEP[backbone],
        dchunk=DCHUNK[backbone], pchunk=PCHUNK[backbone],
        abs_tol=parity_abs_tol(task, backbone),
    )


def build_env(cfg: Cell) -> dict:
    env = dict(os.environ)
    env["KVSKILL_ROOT"] = str(cfg.root)
    env.setdefault("HF_HOME", str(cfg.root / "hf_home"))
    env["HF_HUB_OFFLINE"] = "1"
    env.setdefault("WANDB_MODE", "disabled")
    env["TOKENIZERS_PARALLELISM"] = "false"
    parts = [str(cfg.pythonpath_root), str(cfg.root / "third_party" / "SkillOpt")]
    if cfg.task == "docvqa":


        parts.append(str(cfg.root / "envs" / "site-docvqa"))
    existing = env.get("PYTHONPATH")
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def build_server_env(cfg: Cell, base_env: dict) -> dict:


    env = dict(base_env)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    gcc_root = os.environ.get("GCC_ROOT")
    cuda_root = os.environ.get("CUDA_ROOT")
    if gcc_root and cuda_root:
        env["GCC13"] = gcc_root
        env["CUDA_HOME"] = cuda_root
        env["PATH"] = f"{gcc_root}/bin:{cuda_root}/bin:" + env.get("PATH", "")
        env["LD_LIBRARY_PATH"] = f"{gcc_root}/lib64:" + env.get("LD_LIBRARY_PATH", "")
        env["CC"] = f"{gcc_root}/bin/gcc"
        env["CXX"] = f"{gcc_root}/bin/g++"
        env["CUDAHOSTCXX"] = f"{gcc_root}/bin/g++"
    env["FLASHINFER_WORKSPACE_BASE"] = str(cfg.root / "envs" / "vllm-jit-cache")
    return env


class StageFailure(Exception):
    pass


class Refusal(Exception):
    pass


def _fmt(cmd) -> str:
    return " ".join(shlex.quote(str(c)) for c in cmd)


def run_cmd(cmd, *, env, dry_run, label="", cwd=None, capture=False):
    print(f"+ {label + ': ' if label else ''}{_fmt(cmd)}", flush=True)
    if dry_run:
        return None
    kwargs = dict(env=env, cwd=cwd)
    if capture:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    result = subprocess.run(cmd, **kwargs)
    if result.returncode != 0:
        raise StageFailure(f"{label or 'command'} failed (exit {result.returncode}): {_fmt(cmd)}")
    return result


class ServerHandle:
    def __init__(self, proc: subprocess.Popen, port: int, log_path: Path):
        self.proc = proc
        self.port = port
        self.log_path = log_path

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def terminate(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(self.proc.pid)
        except ProcessLookupError:
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
            self.proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
                self.proc.wait(timeout=12)
            except Exception:
                pass
        except ProcessLookupError:
            pass


def start_server(cmd, env, out_dir: Path, port: int) -> ServerHandle:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "server.log"
    log_f = open(log_path, "wb")


    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT,
                             start_new_session=True)
    (out_dir / "server.pid").write_text(str(proc.pid))
    return ServerHandle(proc, port, log_path)


def _tail(path: Path, n_lines: int = 80) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n_lines:])


def wait_for_health(handle: ServerHandle, timeout_s: int = SERVER_HEALTH_TIMEOUT_S,
                     poll_s: int = SERVER_HEALTH_POLL_S) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if handle.proc.poll() is not None:
            raise StageFailure(
                f"server process exited (code {handle.proc.returncode}) before "
                f"becoming healthy; last log lines:\n{_tail(handle.log_path)}")
        try:
            with urllib.request.urlopen(f"{handle.url}/health", timeout=5) as r:
                if r.status == 200:
                    return json.loads(r.read().decode())
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(poll_s)
    raise StageFailure(
        f"server did not become healthy within {timeout_s}s; last log lines:\n"
        f"{_tail(handle.log_path)}")


def post_json(base_url: str, path: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(base_url.rstrip("/") + path,
                                  data=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"},
                                  method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ensure_server(cfg: Cell, env: dict, dry_run: bool, state: dict) -> Optional[ServerHandle]:
    if cfg.task == "docvqa":
        return None
    if state.get("started"):
        return state.get("handle")
    state["started"] = True

    payload = cfg.out_dir / "init-payload.safetensors"
    run_cmd([cfg.learner_py, "-m", "kvskill.export", "--artifact_path", str(cfg.theta_start),
              "--out", str(payload)], env=env, dry_run=dry_run,
             label="export (theta -> vLLM safetensors payload)")

    server_cmd = [cfg.server_py, "-m", "kvskill.vllm_server", "--model", cfg.model_id,
                  "--theta_payload", str(payload), "--port", str(cfg.port),
                  "--max_model_len", str(cfg.maxlen),
                  "--gpu_memory_utilization", str(cfg.gmu),
                  "--max_num_seqs", str(cfg.mns)]
    if cfg.sleep:
        server_cmd.append("--sleep_mode")
    print(f"+ server: {_fmt(server_cmd)}", flush=True)

    if dry_run:
        note = f"[serve] (dry run) would poll {cfg.port}/health up to {SERVER_HEALTH_TIMEOUT_S}s"
        if cfg.sleep:
            note += ", then POST /sleep {'level': 1} (sleep-colocate backbone)"
        print(note, flush=True)
        return None

    server_env = build_server_env(cfg, env)
    handle = start_server(server_cmd, server_env, cfg.out_dir, cfg.port)
    wait_for_health(handle)
    if cfg.sleep:
        post_json(handle.url, "/sleep", {"level": 1})
    state["handle"] = handle
    return handle


def resolve_seed_md(cfg: Cell, env: dict, dry_run: bool) -> str:
    cmd = [cfg.learner_py, "-m", "kvskill.seed_init", "--print_seed", cfg.task]
    if dry_run:
        run_cmd(cmd, env=env, dry_run=True, label="resolve seed text path")
        return "$SEED_MD"
    result = run_cmd(cmd, env=env, dry_run=False, capture=True, label="resolve seed text path")
    kind, path = result.stdout.strip().split("\t", 1)
    print(f"[init] seed source for {cfg.task!r}: kind={kind} path={path}", flush=True)
    return path


def trainability_preflight(seed_dir: Path, steps: int, lr: float, d_s: int, r: int,
                            dry_run: bool) -> None:

    budget = steps * lr * (d_s * r) ** 0.5
    if dry_run:
        print(f"[init] (dry run) would check ||V0||/R against "
              f"[{TRAINABILITY_LO}, {TRAINABILITY_HI}] (R={budget:.6g})", flush=True)
        return
    from kvskill.artifact import KVSkillArtifact
    art = KVSkillArtifact.load(str(seed_dir))
    v_norm = float(art.cn_v.norm())
    ratio = v_norm / budget if budget else float("inf")
    print(f"[init] trainability pre-flight: ||V0||={v_norm:.6f} R={budget:.6f} "
          f"||V0||/R={ratio:.6f}", flush=True)
    if not (TRAINABILITY_LO <= ratio <= TRAINABILITY_HI):
        raise StageFailure(
            f"trainability pre-flight FAILED: ||V0||/R={ratio:.4f} outside "
            f"[{TRAINABILITY_LO}, {TRAINABILITY_HI}]. Rerun kvskill.seed_init "
            f"with a rescaled --v_target/--v_cap (EXTRACTED_COMMANDS.md sec 7 "
            f"/ sec 8 'gpt-oss seed-loading incident').")


def stage_init(cfg: Cell, env: dict, dry_run: bool) -> None:
    if dry_run or not (cfg.theta0_dir / "meta.json").exists():
        run_cmd([cfg.learner_py, "-m", "kvskill.init_theta", "--out", str(cfg.theta0_dir),
                  "--model", cfg.model_id, "--d_s", str(cfg.d_s), "--r", str(cfg.r),
                  "--seed", "0"], env=env, dry_run=dry_run,
                 label="init_theta (build the V=0 identity carrier)")
    else:
        print(f"[init] {cfg.theta0_dir}/meta.json already exists -- skipping "
              f"kvskill.init_theta (SA-VZERO build-if-missing convention)", flush=True)

    if cfg.start != "skill":
        return

    assert cfg.seed_dir is not None
    if dry_run or not (cfg.seed_dir / "meta.json").exists():
        seed_md = resolve_seed_md(cfg, env, dry_run)
        run_cmd([cfg.learner_py, "-m", "kvskill.seed_init",
                  "--base_init", str(cfg.theta0_dir), "--model", cfg.model_id,
                  "--skill", seed_md, "--out", str(cfg.seed_dir),
                  "--mode", "fit", "--calib_task", cfg.task, "--fit_task", cfg.task,
                  "--refine", str(SEED_REFINE), "--fit_items", str(SEED_FIT_ITEMS),
                  "--inj_target", str(SEED_INJ_TARGET), "--solve", "v",
                  "--v_cap", "0", "--v_target", "0"],
                 env=env, dry_run=dry_run,
                 label="seed_init (solve V to reproduce the seed skill's residual shift)")
    else:
        print(f"[init] {cfg.seed_dir}/meta.json already exists -- skipping "
              f"kvskill.seed_init", flush=True)

    trainability_preflight(cfg.seed_dir, cfg.steps, cfg.lr, cfg.d_s, cfg.r, dry_run)


def stage_gates(cfg: Cell, env: dict, dry_run: bool) -> None:
    gen_chunk = DOCVQA_GATES_GEN_CHUNK if cfg.task == "docvqa" else cfg.dchunk
    run_cmd([cfg.learner_py, "-m", "kvskill.gates", "--model", cfg.model_id,
              "--artifact", str(cfg.theta0_dir), "--task", cfg.task,
              "--eval_limit", str(GATES_EVAL_LIMIT), "--max_new", str(GATES_MAX_NEW),
              "--gen_chunk", str(gen_chunk), "--n_probe", str(GATES_N_PROBE),
              "--probe_len", str(GATES_PROBE_LEN), "--out", str(cfg.gates_json)],
             env=env, dry_run=dry_run,
             label="gates (G0 loader / G1 identity / G2 injection-scale / G3 step-0 self-check)")


def stage_parity(cfg: Cell, env: dict, dry_run: bool, server_url: str) -> None:
    cmd = [cfg.learner_py, "-m", "kvskill.vllm_parity", "--model", cfg.model_id,
            "--artifact", str(cfg.theta_start), "--url", server_url, "--task", cfg.task,
            "--n", str(PARITY_N), "--max_new", str(PARITY_MAX_NEW),
            "--chunk", str(cfg.pchunk), "--factor", str(PARITY_FACTOR),
            "--abs_tol", str(cfg.abs_tol), "--out", str(cfg.parity_json)]
    if cfg.sleep:
        cmd.append("--sleep")
    if cfg.start == "scratch":

        cmd += ["--rand_v", str(RANDV_PROBE)]
    run_cmd(cmd, env=env, dry_run=dry_run, label="vllm_parity (HF-vs-vLLM injection parity gate)")


def _grpo_grad_checkpoint_flag(cfg: Cell) -> list:
    return ["--grad_checkpoint"] if GRAD_CHECKPOINT[cfg.backbone] else []


def check_smoke_gate(out_dir: Path, task: str, dry_run: bool) -> None:
    if dry_run:
        note = ("[smoke] (dry run) would assert on metrics.jsonl: >=1 non-degenerate "
                "step, ratio_mean~=1, base_params_with_grad==0, grad_max>0")
        if task != "docvqa":
            note += ", tis_w_mean within 0.2 of 1, tis_abs_logw_mean<=0.5"
        print(note, flush=True)
        return
    metrics_path = out_dir / "metrics.jsonl"
    if not metrics_path.exists():
        raise StageFailure(f"smoke gate: {metrics_path} not found (grpo wrote no metrics)")
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    steps = [r for r in rows if "reward_mean" in r and not r.get("skipped")]
    if not steps:
        raise StageFailure("smoke gate: every smoke step degenerate -- rerun "
                            "(EXTRACTED_COMMANDS.md sec 2.1 SA-SMOKE)")
    for row in steps:
        ratio = row.get("ratio_mean")
        if ratio is not None and abs(ratio - 1.0) > 1e-6:
            raise StageFailure(f"smoke gate: ratio_mean={ratio} not ~= 1 at step "
                                f"{row.get('step')} (pi_old != pi_new)")
        bpg = row.get("base_params_with_grad")
        if bpg is not None and bpg != 0:
            raise StageFailure(f"smoke gate: base_params_with_grad={bpg} != 0 -- "
                                f"the frozen base received a gradient")
        gm = row.get("grad_max")
        if gm is not None and not (gm > 0):
            raise StageFailure(f"smoke gate: grad_max={gm} <= 0 -- nothing moved")
        if task != "docvqa":
            tw = row.get("tis_w_mean")
            if tw is not None and abs(tw - 1.0) > 0.2:
                raise StageFailure(f"smoke gate: tis_w_mean={tw} outside 1 +/- 0.2")
            tl = row.get("tis_abs_logw_mean")
            if tl is not None and tl > 0.5:
                raise StageFailure(f"smoke gate: tis_abs_logw_mean={tl} > 0.5")
    print(f"[smoke] gate PASSED ({len(steps)} non-degenerate step(s))", flush=True)


def stage_smoke(cfg: Cell, env: dict, dry_run: bool, server_url: str) -> None:
    out_dir = Path(str(cfg.out_dir) + "-smoke")
    smoke_maxnew = 1024 if cfg.task == "livemath" else 512

    cmd = [cfg.learner_py, "-m", "kvskill.grpo", "--task", cfg.task,
            "--model_name", cfg.model_id, "--artifact_path", str(cfg.theta_start),
            "--out_dir", str(out_dir),
            "--steps", "3", "--prompts_per_step", "8", "--group_size", "8",
            "--lr", "0.0001", "--beta_kl", str(cfg.beta_kl), "--beta_ent", str(DEFAULT_BETA_ENT),
            "--learner_micro_seqs", "1",
            "--eval_every", "1000", "--eval_limit", "4", "--probe_every", "1",
            "--seed", str(cfg.seed)] + _grpo_grad_checkpoint_flag(cfg)

    if cfg.task == "docvqa":
        cmd += ["--max_new_tokens", "512", "--max_prompt_tokens", str(DOCVQA_MAX_PROMPT_TOKENS),
                 "--mm_rollout_chunk", str(DOCVQA_MM_ROLLOUT_CHUNK),
                 "--mm_cache_items", str(DOCVQA_MM_CACHE_ITEMS)]
    else:
        cmd += ["--rollout_backend", "vllm", "--vllm_url", server_url, "--tis_cap", "2.0",
                 "--max_new_tokens", str(smoke_maxnew),
                 "--max_prompt_tokens", str(DEFAULT_MAX_PROMPT_TOKENS)]
        if cfg.sleep:
            cmd.append("--vllm_sleep")

    run_cmd(cmd, env=env, dry_run=dry_run, label="grpo smoke gate (3 steps)")
    check_smoke_gate(out_dir, cfg.task, dry_run)


def stage_train(cfg: Cell, env: dict, dry_run: bool, server_url: str) -> None:
    face = task_face(cfg.task)
    cmd = [cfg.learner_py, "-m", "kvskill.grpo", "--task", cfg.task,
            "--model_name", cfg.model_id, "--artifact_path", str(cfg.theta_start),
            "--out_dir", str(cfg.out_dir),
            "--steps", str(cfg.steps), "--prompts_per_step", str(PROMPTS_PER_STEP),
            "--group_size", str(GROUP_SIZE),
            "--lr", str(cfg.lr), "--op_gb_lr", str(DEFAULT_OP_GB_LR),
            "--beta_kl", str(cfg.beta_kl), "--beta_ent", str(DEFAULT_BETA_ENT),
            "--learner_micro_seqs", "1",
            "--eval_every", "10", "--save_every", "25", "--probe_every", "10",
            "--seed", str(cfg.seed)] + _grpo_grad_checkpoint_flag(cfg)

    if cfg.task == "docvqa":
        cmd += ["--max_new_tokens", str(face["train_maxnew"]),
                 "--max_prompt_tokens", str(DOCVQA_MAX_PROMPT_TOKENS),
                 "--mm_rollout_chunk", str(DOCVQA_MM_ROLLOUT_CHUNK),
                 "--mm_cache_items", str(DOCVQA_MM_CACHE_ITEMS),
                 "--eval_max_new", str(face["val_maxnew"])]
    else:
        cmd += ["--rollout_backend", "vllm", "--vllm_url", server_url, "--tis_cap", "2.0",
                 "--max_new_tokens", str(face["train_maxnew"]),
                 "--max_prompt_tokens", str(DEFAULT_MAX_PROMPT_TOKENS)]
        if cfg.sleep:
            cmd.append("--vllm_sleep")
        if face["val_maxnew"]:
            cmd += ["--eval_max_new", str(face["val_maxnew"])]

    run_cmd(cmd, env=env, dry_run=dry_run, label="grpo training (full GRPO run)")


def stage_eval(cfg: Cell, env: dict, dry_run: bool, server_url: str) -> None:
    face = task_face(cfg.task)
    candidates = [("theta0", cfg.theta_start), ("best", cfg.out_dir / "artifact-best")]
    for tag, artifact in candidates:
        if not dry_run and not (Path(artifact) / "meta.json").exists():
            print(f"[eval] {tag}: {artifact}/meta.json missing -- skipping "
                  f"(SA-TESTEVAL: a missing tag is skipped, not a hard failure)", flush=True)
            continue
        eval_out = cfg.out_dir / f"testeval-{tag}"
        cmd = [cfg.learner_py, "-m", "kvskill.grpo", "--task", cfg.task,
                "--model_name", cfg.model_id, "--artifact_path", str(artifact),
                "--out_dir", str(eval_out), "--eval_only", "--eval_split", "test",
                "--eval_max_new", str(face["test_maxnew"]),
                "--seed", str(cfg.seed)] + _grpo_grad_checkpoint_flag(cfg)
        if cfg.task == "docvqa":
            cmd += ["--max_prompt_tokens", str(DOCVQA_MAX_PROMPT_TOKENS),
                     "--mm_rollout_chunk", str(DOCVQA_EVAL_MM_CHUNK)]
        else:
            cmd += ["--rollout_backend", "vllm", "--vllm_url", server_url]
            if cfg.sleep:
                cmd.append("--vllm_sleep")
        run_cmd(cmd, env=env, dry_run=dry_run, label=f"test-set eval ({tag})")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m kvskill.run",
        description=(
            "Run one KV-Skill cell (backbone x benchmark x starting point) end "
            "to end: build/reuse the V=0 identity carrier, run the P0 "
            "correctness gates, stand up the vLLM rollout server, run the "
            "HF-vs-vLLM parity gate, run the GRPO smoke gate, train, and "
            "test-set evaluate. Reproduces sbatch_kvskill_full_vllm.sh (A2) "
            "and its sibling launchers as ordinary subprocess calls -- see "
            "kv_release_notes/EXTRACTED_COMMANDS.md."))
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONES))
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--start", required=True, choices=("scratch", "skill"),
                    help="scratch = start at the V=0 identity carrier; skill = "
                         "first solve for V so the injection reproduces the "
                         "residual-stream shift of the shared seed skill text, "
                         "then train from there")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--r", type=int, default=32, help="number of key-value slot pairs")
    p.add_argument("--d_s", type=int, default=256, help="canonical skill-space dimension")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--beta_kl", type=float, default=None,
                    help="KL penalty coefficient; default 0.03 for docvqa, 0.01 otherwise")
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--stage", default="all",
                    choices=("all", "init", "gates", "serve", "parity", "smoke", "train", "eval"),
                    help="run the full pipeline (default) or resume at one stage")
    p.add_argument("--dry_run", action="store_true",
                    help="print every command that would run, in order, and exit 0 "
                         "without executing anything (needs no GPU and no data)")
    p.add_argument("--out", default=None,
                    help="override the training run's output directory "
                         "(default: $KVSKILL_ROOT/runs/rl/kvskill-<backbone>-<task>...)")
    return p


def validate_args(args: argparse.Namespace) -> None:
    if args.task == "docvqa" and args.backbone not in VISION_BACKBONES:
        raise Refusal(
            f"--task docvqa needs a backbone with a vision tower; "
            f"--backbone {args.backbone!r} has none (only "
            f"{sorted(VISION_BACKBONES)} do). EXTRACTED_COMMANDS.md sec 3, "
            f"A8/A9: 'K (4b|35b)'.")
    if args.task == "docvqa" and args.stage in ("serve", "parity"):
        raise Refusal(
            f"--task docvqa never touches the vLLM server: vLLM 0.24's "
            f"continuous batching corrupts multimodal decoding (A8's header: "
            f"ANLS 87.00 on 24 items alone vs. 17.45 on the same 374-item "
            f"test set submitted together). DocVQA always uses "
            f"kvskill.grpo's pure-HF rollout, so --stage {args.stage!r} has "
            f"nothing to run for this task; use --stage smoke/train/eval or "
            f"--stage all instead.")


STAGE_ORDER = ("init", "gates", "serve", "parity", "smoke", "train", "eval")


class _Terminated(Exception):
    pass


def _describe(cfg: Cell, args: argparse.Namespace) -> str:
    lines = [
        f"[cell] backbone={cfg.backbone} ({cfg.model_id}) task={cfg.task} "
        f"start={cfg.start} seed={cfg.seed} r={cfg.r} d_s={cfg.d_s} steps={cfg.steps} "
        f"beta_kl={cfg.beta_kl} lr={cfg.lr} stage={args.stage}",
        f"[cell] root={cfg.root}",
        f"[cell] theta0={cfg.theta0_dir}",
    ]
    if cfg.seed_dir is not None:
        lines.append(f"[cell] seed_artifact={cfg.seed_dir}")
    lines.append(f"[cell] out_dir={cfg.out_dir}")
    if cfg.task != "docvqa":
        lines.append(f"[cell] server: port={cfg.port} gpu_mem_util={cfg.gmu} "
                      f"max_num_seqs={cfg.mns} max_model_len={cfg.maxlen} "
                      f"sleep_colocate={cfg.sleep}")
    else:
        lines.append("[cell] docvqa: pure-HF rollout inside kvskill.grpo, no vLLM server")
    return "\n".join(lines)


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        validate_args(args)
    except Refusal as exc:
        print(f"[refuse] {exc}", file=sys.stderr)
        return 1

    cfg = resolve_cell(args)
    env = build_env(cfg)
    stages = list(STAGE_ORDER) if args.stage == "all" else [args.stage]
    server_url = f"http://127.0.0.1:{cfg.port}"
    server_state: dict = {}

    print(_describe(cfg, args), flush=True)

    def _sigterm(signum, frame):
        raise _Terminated(f"received signal {signum}")

    old_handler = signal.signal(signal.SIGTERM, _sigterm)
    try:
        for stage in stages:
            if stage == "init":
                stage_init(cfg, env, args.dry_run)
            elif stage == "gates":
                stage_gates(cfg, env, args.dry_run)
            elif stage == "serve":
                if cfg.task == "docvqa":
                    print("[serve] task=docvqa: no vLLM server needed "
                          "(pure-HF rollout) -- skipping", flush=True)
                    continue
                handle = ensure_server(cfg, env, args.dry_run, server_state)
                if args.stage == "serve" and handle is not None:
                    print(f"[serve] up on {handle.url} (pid {handle.proc.pid}) -- "
                          f"waiting (Ctrl-C to stop)", flush=True)
                    handle.proc.wait()
            elif stage == "parity":
                if cfg.task == "docvqa":
                    print("[parity] task=docvqa: no vLLM engine to compare "
                          "against -- skipping", flush=True)
                    continue
                ensure_server(cfg, env, args.dry_run, server_state)
                stage_parity(cfg, env, args.dry_run, server_url)
            elif stage == "smoke":
                ensure_server(cfg, env, args.dry_run, server_state)
                stage_smoke(cfg, env, args.dry_run, server_url)
            elif stage == "train":
                ensure_server(cfg, env, args.dry_run, server_state)
                stage_train(cfg, env, args.dry_run, server_url)
            elif stage == "eval":
                ensure_server(cfg, env, args.dry_run, server_state)
                stage_eval(cfg, env, args.dry_run, server_url)
        if args.dry_run:
            print("[dry_run] every command above would run in this order; "
                  "nothing was executed", flush=True)
        return 0
    except (StageFailure, _Terminated) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        handle = server_state.get("handle")
        if handle is not None:
            if cfg.sleep:
                try:
                    post_json(handle.url, "/sleep", {"level": 1})
                except Exception:
                    pass
            handle.terminate()


if __name__ == "__main__":
    sys.exit(main())
