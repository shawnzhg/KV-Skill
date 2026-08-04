# RUN — one command per experiment

Every published cell is one command. Each section below gives a concrete command,
says which environment to run it in, and lists which argument to change to reach
the neighbouring cells.

Add `--dry_run` to any command to print the exact sequence of stages it would
execute and exit without running anything. That needs no GPU and no data, and is
the fastest way to check your setup.

## Environments

Three, deliberately separate. train and serve pin different PyTorch versions and
break each other if merged; alfworld needs an older interpreter than both. The
processes talk over HTTP, so they never share an interpreter.

| Name | Install | Used for |
|---|---|---|
| **train** | `pip install -r requirements-train.txt` | everything below, unless stated otherwise |
| **serve** | `pip install -r requirements-serve.txt` | the vLLM rollout server, started for you by the driver |
| **alfworld** | `pip install -r requirements-alfworld.txt` (Python 3.10) | the ALFWorld simulator only |

DocVQA additionally needs `pip install -r requirements-docvqa.txt` on top of
train, installed to its own directory and appended to `PYTHONPATH` so its Pillow
and torchvision do not shadow serve's.

## Before the first run

```bash
pip install -e kvskill/ -e kvskill-registration/
cp env.sh.example env.sh          # edit the paths to match your machine
source env.sh
```

`env.sh` sets where model weights, datasets and outputs live, and where the two
interpreters are. Three things are not in this repository and must be fetched
first: the dataset splits (`kvskill/scripts/data/*.py`, plus
`kvskill/scripts/materialize_docvqa.py` for DocVQA), and clones of the SkillOpt
and SoftSkill repositories on `PYTHONPATH` — their official data loaders and
reward verifiers are what the main line imports, so nothing runs without them.

---

## 1. SearchQA and LiveMath

Environment: **train** (the driver starts the serve-environment server itself).

```bash
python -m kvskill.run --backbone 35b --task searchqa --start scratch
```

| To get | Change |
|---|---|
| the other three backbones | `--backbone 4b` / `glm` / `gptoss` |
| LiveMath instead of SearchQA | `--task livemath` |
| the RL-from-skill column | `--start skill` |
| the 35B SearchQA headline recipe | add `--beta_kl 0.03` |
| the 4B LiveMath headline recipe | add `--beta_kl 0.03 --lr 1e-3` |

The result is `em` × 100 in
`runs/rl/<run>/testeval-best/eval_test.json`; `testeval-theta0` in the same
directory is the no-skill anchor.

## 2. DocVQA

Environment: **train** plus the DocVQA overlay. No server is used — vLLM 0.24's
continuous batching corrupts multimodal decoding, so this cell runs the pure
HuggingFace rollout path, and the driver refuses the server stages.

```bash
python kvskill/scripts/materialize_docvqa.py          # once
python -m kvskill.run --backbone 4b --task docvqa --start scratch
```

| To get | Change |
|---|---|
| 35B instead of 4B | `--backbone 35b` |
| the RL-from-skill column | `--start skill` |

Only `35b` and `4b` have a vision tower; the driver refuses `glm` and `gptoss`
here. The metric is ANLS (Average Normalized Levenshtein Similarity).

## 3. STaRK-Prime and STaRK-MAG

Two methods, so two commands.

### KV-Skill (RL from scratch) — environment: **train**

```bash
python -m kvskill.run --backbone 4b --task stark_prime --start scratch
```

| To get | Change |
|---|---|
| gpt-oss instead of 4B | `--backbone gptoss` |
| STaRK-MAG instead of STaRK-Prime | `--task stark_mag` |

### KV-Skill (registered) — environment: **train**

```bash
python -m kvskill_registration.run --experiment universal_adapter   # once per backbone
python -m kvskill_registration.run --experiment stark
```

| To get | Change |
|---|---|
| gpt-oss instead of 4B | `--hub openai/gpt-oss-20b` on both commands |

This column trains no skill: it derives an operator from the STaRK schema text
and registers it into a shared per-model interface. `universal_adapter` builds
that interface and only has to run once per backbone. The registration programme
is resume-safe — re-running the same command continues where it stopped. Prime
and MAG are registered together into one adapter and evaluated in the same pass,
so there is no separate command for MAG here.

## 4. Long-horizon agentic — OfficeQA, SpreadsheetBench, ALFWorld

Environment: **train**, except the ALFWorld simulator, which runs in **alfworld**
and talks to the server over HTTP.

```bash
python -m kvskill.agentic.grpo_officeqa --model_name Qwen/Qwen3.5-4B \
    --artifact_path runs/artifacts/officeqa-4b-theta0-r32 \
    --out_dir runs/agentic/officeqa-4b --steps 120 --seed 42
```

| To get | Change |
|---|---|
| SpreadsheetBench | `kvskill.agentic.grpo_ssb` |
| ALFWorld | `kvskill.agentic.grpo_alfworld` |

These are Qwen3.5-4B only. The reported checkpoint is `artifact-last`, not
`artifact-best`: with validation sets of 18 to 40 episodes the selection signal is
too noisy, and in 8 of 12 agentic runs the best-by-validation checkpoint was the
untrained step-0 carrier.

Two operational requirements. ALFWorld needs `ALFWORLD_DATA` set and `TMPDIR` on
a local filesystem such as `/dev/shm` — TextWorld breaks on a network filesystem.
SpreadsheetBench executes model-written code, so run its verifier inside a working
directory sandbox.

## 5. Loaded KV-Skill — the identity intervention

Environment: **train**.

```bash
python -m kvskill_registration.run --experiment identity
```

| To get | Change |
|---|---|
| gpt-oss instead of 4B | `--hub openai/gpt-oss-20b` |

One command covers both benchmarks and all four conditions. The conditions are
magnitude-matched by construction, so only the direction of the injected operator
differs:

| Reported column | Condition in the output | What is injected |
|---|---|---|
| None (Base) | `base` | nothing; the bare frozen backbone |
| Random | `kv_t3_randsub1` | a Haar-random direction with the same singular value, so the same Frobenius norm and the same injected magnitude |
| Wrong task | `wrong_t3_r1` | another task's top direction — a real skill document, so shape-matched |
| Correct task | `kv_t3_r1` | the top singular direction of this task's own operator |

## 6. Carrier ablation

Environment: **train**. Single card, HuggingFace rollout, no server.

```bash
python -m kvskill.ablation.grpo_hf --model_name Qwen/Qwen3.5-4B --task searchqa \
    --carrier softprefix --n_tokens -1 --steps 300 --out_dir runs/ablation/sp-4b-searchqa
```

| To get | Change |
|---|---|
| LoRA | `--carrier lora --rank -1` |
| prefix-KV | `--carrier prefixkv --prefix_len -1` |
| the KV-Skill carrier through the same harness (the control arm) | `--carrier KV-Skill` |
| 35B instead of 4B | `--model_name Qwen/Qwen3.6-35B-A3B` |
| LiveMath instead of SearchQA | `--task livemath` |
| behavior cloning instead of reinforcement learning | `kvskill.ablation.bc_single` |

`-1` on a size argument means "solve it against the KV-Skill parameter budget for
this backbone", which is what makes the comparison parameter-matched.
`--carrier softprefix --n_tokens 32 --init seed` under behavior cloning
reproduces SoftSkill's published single-turn recipe — note 32 tokens is their
published size, not the parameter-aligned one.

## 7. Rank and skill-space-dimension sweeps

Environment: **train**. Same driver as section 1.

```bash
python -m kvskill.run --backbone 4b --task searchqa --start scratch --r 32 --d_s 256
```

| To get | Change |
|---|---|
| a different rank r | `--r 1` / `4` / `8` / `64` / `128` |
| a different skill space dimension d_s | `--d_s 64` / `128` / `512` |

Non-default values go into the artifact and output directory names automatically,
so sweep points cannot overwrite each other. The parameter count is
`2·d_s·d_m + 2·d_s·r + d_m + n_depths`, where d_m is the model hidden size; the
two projection matrices are 98.6% of it, which is why d_s is the real budget knob
and r is nearly free.

## 8. Baselines and reporting

Environment: **train**.

```bash
# no-skill, and the shared seed skill placed in the system segment
python -m kvskill.run --backbone 4b --task searchqa --stage eval

# rebuild the tables from whatever is already on disk (no GPU, seconds)
python kvskill/scripts/docvqa_report.py
python kvskill/scripts/report_mcq.py
python -m kvskill_registration.run --experiment efficiency
```

The no-skill baseline attaches the V = 0 carrier so it runs through exactly the
same engine as the trained cells. V = 0 makes the injection branch the identity,
so it cannot change the score — that equality is checked by the identity gate on
every run.

---

## What the driver does for you

`kvskill.run` executes one cell end to end: it builds the V = 0 carrier, runs the
correctness gates, starts and health-checks the rollout server in the serve
environment, runs the parity gate that requires the HuggingFace and vLLM forward
passes to agree, runs a three-step smoke gate, trains, evaluates on the test
split, and shuts the server down — including on failure. It stops with a nonzero
exit code if any gate fails.

It also carries the per-backbone constants that were measured rather than chosen:
GPU memory fractions, generation and parity wave widths, per-benchmark generation
budgets and context windows, and the parity gate's absolute-tolerance exception
for the cells whose off-injection divergence can land at exactly zero. Run with
`--dry_run` to see all of them resolved for your cell.

`--stage {init,gates,serve,parity,smoke,train,eval}` runs one piece instead of
the whole thing, which is how you resume after an interruption.
