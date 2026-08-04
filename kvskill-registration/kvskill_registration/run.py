"""Single-command driver for the registration experiments: runs each as a fixed."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_HUB = "Qwen/Qwen3.5-4B"

EXPERIMENTS = (
    "universal_adapter", "register", "stark", "rank_ablation", "identity",
    "self_replay", "retention", "efficiency",
)

STARK_TASKS = ("stark_prime", "stark_prime_type", "stark_mag")

REGISTER_BENCH9_THRESHOLD = 9

RETRY_BACKOFF_S = 1800

RANK_GRID_SEARCHQA = "1,2,4,8,16,64,512"
RANK_GRID_LIVEMATH = "1,2,4,8,16,64,512"
RANK_GRID_STARK = "1,16,2048"


def resolve_root() -> Path:
    kv_root = os.environ.get("KVSKILL_REGISTRATION_ROOT")
    if kv_root:
        return Path(kv_root)
    return Path(__file__).resolve().parent.parent


def registration_python() -> str:
    py = os.environ.get("PY")
    if py:
        return py
    env_root = os.environ.get("KVSKILL_REGISTRATION_ENV")
    if env_root:
        return str(Path(env_root) / "bin" / "python")
    return sys.executable


def build_env() -> dict:


    env = dict(os.environ)
    hf_home = env.get("HF_HOME")
    if hf_home:
        env.setdefault("HF_HUB_CACHE", hf_home.rstrip("/") + "/hub")
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_XET"] = "1"
    env.setdefault("TMPDIR", "/tmp")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return env


def hub_tag(hub: str) -> str:
    if hub == DEFAULT_HUB:
        return ""
    slug = hub.rsplit("/", 1)[-1]
    slug = re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")
    return f"_{slug}"


class StageFailure(Exception):
    pass


def _fmt(cmd) -> str:
    return " ".join(shlex.quote(str(c)) for c in cmd)


def run_cmd(cmd, *, env, cwd, dry_run, label="", capture=False):
    print(f"+ {label + ': ' if label else ''}{_fmt(cmd)}", flush=True)
    if dry_run:
        return None
    kwargs = dict(env=env, cwd=str(cwd))
    if capture:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    result = subprocess.run(cmd, **kwargs)
    if result.returncode != 0:
        raise StageFailure(f"{label or 'command'} failed (exit {result.returncode}): {_fmt(cmd)}")
    return result


def pgrep_running(pattern: str) -> bool:
    try:
        result = subprocess.run(["pgrep", "-f", pattern], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True)
        return result.returncode == 0 and bool(result.stdout.strip())
    except FileNotFoundError:
        return False


def registration_complete(out_dir: Path, required: set, dry_run: bool) -> bool:
    if dry_run:
        return True
    ck_path = out_dir / "interface_registered.pt"
    if not ck_path.exists():
        return False
    import torch
    data = torch.load(str(ck_path), map_location="cpu")
    registered = set(data.get("registered") or [])
    return required.issubset(registered)


def register_until_complete(cmd, out_dir: Path, required: set, *, env, cwd, dry_run,
                             label: str) -> None:
    attempt = 0
    while True:
        attempt += 1
        run_cmd(cmd, env=env, cwd=cwd, dry_run=dry_run, label=f"{label} (attempt {attempt})")
        if dry_run or registration_complete(out_dir, required, dry_run):
            return
        print(f"[retry] {out_dir}: still incomplete after attempt {attempt} "
              f"(need {sorted(required)}); sleeping {RETRY_BACKOFF_S}s and retrying",
              flush=True)
        time.sleep(RETRY_BACKOFF_S)


def _hub_flag(hub: str) -> list:
    return [] if hub == DEFAULT_HUB else ["--hub", hub]


def exp_universal_adapter(py, root, env, dry_run, hub: str) -> None:
    tag = hub_tag(hub)
    out = f"outputs/uni_diverse_full{tag}"
    cmd = [py, "scripts/train_unified.py", "--rank", "0", "--distill", "1",
            "--unfreeze_norms", "1", "--read_corpus", "data/diverse_skills.json",
            "--phase1", "600", "--steps", "2000", "--out", out] + _hub_flag(hub)
    run_cmd(cmd, env=env, cwd=root, dry_run=dry_run,
             label="train_unified (Stage 1: universal read-adapter)")


def exp_register(py, root, env, dry_run, hub: str) -> None:
    busy_pattern = r"register_benchmark[s]|eval_matched_al[l]|eval_prefix_matche[d]|train_soft_prefi[x]"
    if not dry_run and pgrep_running(busy_pattern):
        raise StageFailure(
            "register: another registration/eval/prefix process is already "
            "running (run_kvskill.sh's whole-script concurrency guard) -- "
            "refusing to start a second one")

    tag = hub_tag(hub)
    ckpt = f"outputs/uni_diverse_full{tag}/interface_best.pt"
    for seed in (0, 1, 2):
        reg = Path(f"outputs/registered_bench9_s{seed}{tag}")
        cmd = [py, "scripts/register_benchmarks.py", "--ckpt", ckpt,
                "--seed", str(seed), "--out", str(reg), "--no_eval"] + _hub_flag(hub)
        register_until_complete(cmd, root / reg, {"searchqa"},
                                 env=env, cwd=root, dry_run=dry_run,
                                 label=f"register_benchmarks (seed {seed}, all default TASKS)")

        if seed == 0:
            run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                     ["--tasks", "arc,sciq,qasc,boolq,gpqa",
                      "--conds", "base,text,kv_t3,wrong_t3", "--t3", f"{reg}/interface_registered.pt",
                      "--t3_all", "--n", "300", "--sample_seed", "0",
                      "--out", f"outputs/matched_eval_all{tag}"],
                     env=env, cwd=root, dry_run=dry_run,
                     label="eval_matched_all (seed 0, base/text + kv_t3/wrong_t3)")
            run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                     ["--tasks", "searchqa,livemath,csqa,openbookqa",
                      "--conds", "kv_t3,wrong_t3", "--t3", f"{reg}/interface_registered.pt",
                      "--t3_all", "--n", "300", "--sample_seed", "0",
                      "--out", f"outputs/matched_kvskill_s0{tag}"],
                     env=env, cwd=root, dry_run=dry_run,
                     label="eval_matched_all (seed 0, kv_t3/wrong_t3)")
        else:
            run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                     ["--tasks", "searchqa,livemath,gpqa", "--conds", "kv_t3,wrong_t3",
                      "--t3", f"{reg}/interface_registered.pt", "--t3_all",
                      "--n", "300", "--sample_seed", "0",
                      "--out", f"outputs/matched_kvskill_s{seed}{tag}"],
                     env=env, cwd=root, dry_run=dry_run,
                     label=f"eval_matched_all (seed {seed}, kv_t3/wrong_t3)")
            run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                     ["--tasks", "csqa,openbookqa,arc,sciq,qasc,boolq", "--conds", "kv_t3",
                      "--t3", f"{reg}/interface_registered.pt", "--t3_all",
                      "--n", "300", "--sample_seed", "0",
                      "--out", f"outputs/matched_kvskill_s{seed}{tag}"],
                     env=env, cwd=root, dry_run=dry_run,
                     label=f"eval_matched_all (seed {seed}, kv_t3 only)")


def exp_stark(py, root, env, dry_run, hub: str) -> None:
    tag = hub_tag(hub)
    base_ckpt = root / f"outputs/uni_diverse_full{tag}/interface_best.pt"
    if not dry_run:
        missing = []
        for t in STARK_TASKS:
            for split in ("train", "test"):
                p = root / "data" / f"{t}_split" / split / "items.json"
                if not p.exists():
                    missing.append(str(p))
        for md in ("data/skills/stark_prime_skill.md", "data/skills/stark_mag_skill.md"):
            if not (root / md).exists():
                missing.append(md)
        if not base_ckpt.exists():
            missing.append(str(base_ckpt))
        if missing:
            raise StageFailure("stark: missing prerequisite file(s) before "
                                f"requesting a GPU: {missing}")

    stark3 = ",".join(STARK_TASKS)
    for seed in (0, 1, 2):
        busy_pattern = rf"(register_benchmarks|eval_matched_all)\.py.*stark_s{seed}([^0-9]|$)"
        if not dry_run and pgrep_running(busy_pattern):
            print(f"[stark] seed {seed} already being processed by another "
                  f"job -- skipping (run_stark.sh's seed_busy guard)", flush=True)
            continue

        reg = Path(f"outputs/registered_stark{tag}_s{seed}")
        cmd = [py, "scripts/register_benchmarks.py", "--ckpt", str(base_ckpt),
                "--only", stark3, "--slots", "1024", "--steps", "300",
                "--seed", str(seed), "--out", str(reg), "--no_eval"] + _hub_flag(hub)
        register_until_complete(cmd, root / reg, set(STARK_TASKS), env=env, cwd=root,
                                 dry_run=dry_run, label=f"register_benchmarks (STaRK, seed {seed})")

        conds = "base,text,kv_t3,wrong_t3" if seed == 0 else "kv_t3,wrong_t3"
        run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                 ["--tasks", stark3, "--conds", conds, "--slots", "1024", "--t3_all",
                  "--t3", f"{reg}/interface_registered.pt", "--n", "300",
                  "--sample_seed", "0", "--out", f"outputs/matched_stark{tag}_s{seed}"],
                 env=env, cwd=root, dry_run=dry_run,
                 label=f"eval_matched_all (STaRK, seed {seed})")


def exp_rank_ablation(py, root, env, dry_run, hub: str) -> None:
    tag = hub_tag(hub)
    t3 = f"outputs/registered_bench9_s0{tag}/interface_registered.pt"


    run_cmd([py, "scripts/rank_spectrum.py"] + _hub_flag(hub) +
             ["--tasks", "livemath,searchqa,stark_prime", "--slots", "512",
              "--out", f"outputs/rank_spectrum{tag}"],
             env=env, cwd=root, dry_run=dry_run,
             label="rank_spectrum (Stage 0: singular values + reconstruction control)")


    run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
             ["--tasks", "livemath", "--t3", t3, "--t3_all",
              "--conds", "kv_t3,kv_t3_r512", "--ranks", "512", "--slots", "512",
              "--n", "24", "--sample_seed", "0", "--out", f"outputs/rank_gate{tag}"],
             env=env, cwd=root, dry_run=dry_run,
             label="eval_matched_all (Stage 1 plumbing gate: kv_t3 vs kv_t3_r512 @ slots=512)")
    print("[rank_ablation] Stage 1: inspect outputs/rank_gate"
          f"{tag}'s summary by hand -- kv_t3 and kv_t3_r512 must match to "
          "<1e-9 before trusting Stage 2's curve.",
          flush=True)


    run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
             ["--tasks", "livemath", "--t3", t3, "--t3_all", "--conds", "base,text",
              "--force_budget", "512", "--slots", "512", "--n", "0",
              "--out", f"outputs/rank_curve_livemath_base{tag}"],
             env=env, cwd=root, dry_run=dry_run,
             label="eval_matched_all (LiveMath rank curve: base/text)")
    for mode in ("trunc", "sham", "energy"):
        conds = ",".join(f"kv_t3_{mode}{r}" if mode != "trunc" else f"kv_t3_r{r}"
                          for r in RANK_GRID_LIVEMATH.split(","))
        run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                 ["--tasks", "livemath", "--t3", t3, "--t3_all",
                  "--ranks", RANK_GRID_LIVEMATH, "--rank_modes", mode,
                  "--force_budget", "512", "--slots", "512", "--n", "0",
                  "--conds", conds, "--out", f"outputs/rank_curve_livemath_{mode}{tag}"],
                 env=env, cwd=root, dry_run=dry_run,
                 label=f"eval_matched_all (LiveMath rank curve: {mode})")
    run_cmd([py, "scripts/rank_table.py", "--glob", f"outputs/rank_curve_livemath_*{tag}*",
              "--spectrum", f"outputs/rank_spectrum{tag}/spectrum.json"],
             env=env, cwd=root, dry_run=dry_run, label="rank_table (LiveMath)")


    conds_sq = ",".join(f"kv_t3_r{r}" for r in RANK_GRID_SEARCHQA.split(","))
    run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
             ["--tasks", "searchqa", "--t3", t3, "--t3_all",
              "--ranks", RANK_GRID_SEARCHQA, "--rank_modes", "trunc", "--slots", "512",
              "--n", "300", "--sample_seed", "0", "--conds", conds_sq,
              "--out", f"outputs/rank_s3_searchqa{tag}"],
             env=env, cwd=root, dry_run=dry_run, label="eval_matched_all (SearchQA rank sweep)")
    run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
             ["--tasks", "searchqa", "--t3", t3, "--t3_all", "--ranks", "1,512",
              "--rank_modes", "sham", "--slots", "512", "--n", "300", "--sample_seed", "0",
              "--conds", "kv_t3_sham1,kv_t3_sham512", "--out", f"outputs/rank_s3_searchqa_sham{tag}"],
             env=env, cwd=root, dry_run=dry_run, label="eval_matched_all (SearchQA sham control)")
    run_cmd([py, "scripts/rank_table.py", "--glob", f"outputs/rank_s3_searchqa*{tag}*",
              "--spectrum", f"outputs/rank_spectrum{tag}/spectrum.json"],
             env=env, cwd=root, dry_run=dry_run, label="rank_table (SearchQA)")


    stark_t3 = f"outputs/registered_stark{tag}_s0/interface_registered.pt"
    for stark_task in ("stark_prime", "stark_mag"):
        conds_st = "kv_t3_r1,kv_t3_r16,kv_t3_r2048"
        run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                 ["--tasks", stark_task, "--t3", stark_t3, "--t3_all",
                  "--ranks", RANK_GRID_STARK, "--rank_modes", "trunc", "--slots", "1024",
                  "--n", "100", "--sample_seed", "0", "--conds", conds_st,
                  "--out", f"outputs/rank_stark_{stark_task}{tag}"],
                 env=env, cwd=root, dry_run=dry_run,
                 label=f"eval_matched_all ({stark_task} rank sweep)")
        run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                 ["--tasks", stark_task, "--t3", stark_t3, "--t3_all", "--ranks", "1,2048",
                  "--rank_modes", "randsub", "--slots", "1024", "--n", "100", "--sample_seed", "0",
                  "--conds", "kv_t3_randsub1,kv_t3_randsub2048",
                  "--out", f"outputs/rank_stark_{stark_task}{tag}"],
                 env=env, cwd=root, dry_run=dry_run,
                 label=f"eval_matched_all ({stark_task} randsub control)")
    run_cmd([py, "scripts/rank_table.py", "--glob", f"outputs/rank_stark_*{tag}*"],
             env=env, cwd=root, dry_run=dry_run, label="rank_table (STaRK)")


def exp_identity(py, root, env, dry_run, hub: str) -> None:

    tag = hub_tag(hub)
    t3 = f"outputs/registered_bench9_s0{tag}/interface_registered.pt"
    conds = "base,kv_t3_r1,wrong_t3_r1,kv_t3_randsub1"

    run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
             ["--tasks", "livemath", "--t3", t3, "--t3_all", "--ranks", "1",
              "--rank_modes", "trunc,randsub", "--rank_wrong", "--force_budget", "1024",
              "--slots", "512", "--n", "0", "--sample_seed", "0", "--conds", conds,
              "--out", f"outputs/identity_livemath{tag}"],
             env=env, cwd=root, dry_run=dry_run,
             label="eval_matched_all (identity intervention: LiveMath)")
    run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
             ["--tasks", "searchqa", "--t3", t3, "--t3_all", "--ranks", "1",
              "--rank_modes", "trunc,randsub", "--rank_wrong", "--slots", "512",
              "--n", "300", "--sample_seed", "0", "--conds", conds,
              "--out", f"outputs/identity_searchqa{tag}"],
             env=env, cwd=root, dry_run=dry_run,
             label="eval_matched_all (identity intervention: SearchQA)")


def exp_self_replay(py, root, env, dry_run, hub: str) -> None:
    tag = hub_tag(hub)
    ckpt = f"outputs/uni_diverse_full{tag}/interface_best.pt"
    for rp, run_tag in ((2, "self_r2"), (6, "self_r6")):
        out = f"outputs/consol_livemath_{run_tag}{tag}"
        run_cmd([py, "scripts/register_benchmarks.py"] + _hub_flag(hub) +
                 ["--ckpt", ckpt, "--only", "livemath", "--order", "livemath",
                  "--seed", "0", "--steps", "300", "--replay", str(rp),
                  "--replay_source", "self", "--max_prompt", "4096", "--slots", "512",
                  "--out", out, "--no_eval"],
                 env=env, cwd=root, dry_run=dry_run,
                 label=f"register_benchmarks (self-replay, replay={rp})")
        run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                 ["--tasks", "livemath", "--conds", "kv_t3", "--t3",
                  f"{out}/interface_registered.pt", "--t3_all", "--n", "0",
                  "--sample_seed", "0", "--out", f"outputs/consol_eval_{run_tag}{tag}"],
                 env=env, cwd=root, dry_run=dry_run,
                 label=f"eval_matched_all (self-replay, replay={rp})")


def exp_retention(py, root, env, dry_run, hub: str) -> None:
    tag = hub_tag(hub)
    ckpt = f"outputs/uni_diverse_full{tag}/interface_best.pt"
    order = ["searchqa", "livemath", "stark_prime"]
    max_prompt = "4096"

    for replay, run_tag in ((2, "replay"), (0, "noreplay")):
        for seed in (0, 1, 2):
            out = f"outputs/seq_{run_tag}_s{seed}{tag}"
            cmd = [py, "scripts/register_benchmarks.py"] + _hub_flag(hub) + [
                "--ckpt", ckpt, "--only", ",".join(order), "--order", ",".join(order),
                "--seed", str(seed), "--replay", str(replay), "--max_prompt", max_prompt,
                "--snapshot_each", "1", "--out", out, "--no_eval"]
            run_cmd(cmd, env=env, cwd=root, dry_run=dry_run,
                     label=f"register_benchmarks (retention, {run_tag}, seed {seed})")
            for k in (1, 2, 3):
                snap = f"{out}/interface_after_k{k}_{order[k - 1]}.pt"
                run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                         ["--tasks", ",".join(order[:k]), "--conds", "kv_t3", "--t3", snap,
                          "--t3_all", "--n", "300", "--sample_seed", "0",
                          "--out", f"{out}_evalk{k}"],
                         env=env, cwd=root, dry_run=dry_run,
                         label=f"eval_matched_all (retention, {run_tag}, seed {seed}, k={k})")

    for task in order:
        out = f"outputs/seq_single_{task}{tag}"
        run_cmd([py, "scripts/register_benchmarks.py"] + _hub_flag(hub) +
                 ["--ckpt", ckpt, "--only", task, "--order", task, "--seed", "0",
                  "--replay", "2", "--max_prompt", max_prompt, "--out", out, "--no_eval"],
                 env=env, cwd=root, dry_run=dry_run,
                 label=f"register_benchmarks (retention, single-skill reference: {task})")
        run_cmd([py, "scripts/eval_matched_all.py"] + _hub_flag(hub) +
                 ["--tasks", task, "--conds", "kv_t3", "--t3", f"{out}/interface_registered.pt",
                  "--t3_all", "--n", "300", "--sample_seed", "0", "--out", f"{out}_eval"],
                 env=env, cwd=root, dry_run=dry_run,
                 label=f"eval_matched_all (retention, single-skill reference: {task})")


def exp_efficiency(py, root, env, dry_run, hub: str) -> None:
    tag = hub_tag(hub)
    t3 = f"outputs/registered_bench9_s0{tag}/interface_registered.pt"
    if not dry_run and not (root / t3).exists():
        raise StageFailure(f"efficiency: {t3} does not exist (build it with "
                            f"--experiment register first)")
    for task in ("livemath", "searchqa"):
        run_cmd([py, "scripts/bench_latency.py"] + _hub_flag(hub) +
                 ["--t3", t3, "--task", task, "--slots", "512"],
                 env=env, cwd=root, dry_run=dry_run, label=f"bench_latency ({task})")


EXPERIMENT_FUNCS = {
    "universal_adapter": exp_universal_adapter,
    "register": exp_register,
    "stark": exp_stark,
    "rank_ablation": exp_rank_ablation,
    "identity": exp_identity,
    "self_replay": exp_self_replay,
    "retention": exp_retention,
    "efficiency": exp_efficiency,
}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m kvskill_registration.run",
        description=(
            "Run one registration experiment family end to end via plain "
            "subprocess calls into scripts/*.py."))
    p.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    p.add_argument("--hub", default=DEFAULT_HUB, help="backbone checkpoint, e.g. Qwen/Qwen3.5-4B")
    p.add_argument("--dry_run", action="store_true",
                    help="print every command that would run, in order, and exit 0 "
                         "without executing anything (needs no GPU and no data)")
    return p


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = resolve_root()
    py = registration_python()
    env = build_env()

    print(f"[experiment] {args.experiment} hub={args.hub} root={root} py={py}", flush=True)
    try:
        EXPERIMENT_FUNCS[args.experiment](py, root, env, args.dry_run, args.hub)
        if args.dry_run:
            print("[dry_run] every command above would run in this order; "
                  "nothing was executed", flush=True)
        return 0
    except StageFailure as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
