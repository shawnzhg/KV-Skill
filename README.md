# KV-Skill

[![arXiv](https://img.shields.io/badge/arXiv-2608.05475-b31b1b.svg)](https://arxiv.org/abs/2608.05475)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)

Code for **[KV-Skill: Forging Expertise in the Model's Native Language](https://arxiv.org/abs/2608.05475)**.

Zhaowei Han†, Xiang Zhang†, Bing Han, Kai Liu, Danqi Hu, Jie Liu — University of Michigan, Ann Arbor  
<sub>† Equal contribution.</sub>

KV-Skill turns a task skill into an **external factorized operator** that a frozen
language model reads through a lightweight interface. The skill becomes a fixed-size
carrier θ injected onto the residual stream: it adds no positions to the prompt, and it
can be loaded, swapped, or removed without touching the backbone weights.

Two paths produce a carrier, and each has its own package here:

| Path | What it does | Package |
|---|---|---|
| **Registration** | Converts an authored text skill into a text-derived operator and trains a shared per-backbone interface. Trains no skill of its own. | [`kvskill-registration/`](kvskill-registration/) |
| **Reward learning** | Learns a compact latent operator directly from task outcomes with GRPO, starting either from V = 0 or from an authored skill. | [`kvskill/`](kvskill/) |

## Requirements

Python 3.12+, PyTorch 2.8, Transformers 5.13, and at least one CUDA GPU for anything that
trains or generates.

The environments are deliberately split in three. `train` and `serve` pin different
PyTorch versions and break each other if merged, and the ALFWorld simulator needs an older
interpreter than both; the processes talk over HTTP, so they never share an interpreter.
Each has its own requirements file, and DocVQA adds an overlay on top of `train`. See
[`RUN.md`](RUN.md#environments) for the full matrix.

## Installation

```bash
pip install -r requirements-train.txt
pip install -e kvskill/ -e kvskill-registration/

cp env.sh.example env.sh          # edit the paths to match your machine
source env.sh
```

`env.sh` declares where model weights, datasets, and outputs live, and where the separate
interpreters are. Every variable in the template is documented inline.

### Data and external dependencies

Three things are not in this repository and must be fetched first:

- **Dataset splits** — built by `kvskill/scripts/data/*.py`.
- **DocVQA images** — materialized by `kvskill/scripts/materialize_docvqa.py`.
- **The SkillOpt and SoftSkill repositories**, cloned onto `PYTHONPATH`. Their official
  data loaders and reward verifiers are what this code imports, so the baseline
  comparisons run against the original implementations rather than a reimplementation.

## Quick start

Reinforcement learning from scratch on SearchQA with the 35B backbone:

```bash
python -m kvskill.run --backbone 35b --task searchqa --start scratch
```

Add `--dry_run` to any command to print the exact sequence of stages it would execute and
then exit. It needs no GPU and no data, which makes it the fastest way to check a fresh
setup.

## Reproducing the experiments

[`RUN.md`](RUN.md) gives one command per experiment, together with the single argument to
change to reach each neighbouring result — other backbones, other benchmarks, the ablation
arms, and the rank and skill-space sweeps.

`kvskill.run` executes one experiment end to end: it builds the V = 0 carrier, runs the
correctness gates, starts and health-checks the rollout server, requires the HuggingFace
and vLLM forward passes to agree, trains, evaluates on the test split, and shuts the
server down — including on failure. It exits nonzero if any gate fails, and
`--stage {init,gates,serve,parity,smoke,train,eval}` resumes a single piece after an
interruption.

## Repository layout

```
kvskill/                             reward-learning line: θ trained from V = 0 with GRPO
  kvskill/run.py                       the driver — one experiment end to end
  kvskill/operator.py                  the factorized operator and its injection interface
  kvskill/grpo.py                      the GRPO learner
  kvskill/gates.py                     identity, parity, and smoke correctness gates
  kvskill/agentic/                     long-horizon tasks (OfficeQA, SpreadsheetBench, ALFWorld)
  kvskill/ablation/                    parameter-matched carriers (LoRA, prefix-KV, soft prefix)
  scripts/                             data materialization and table rebuilding
kvskill-registration/                registration line: text skill → operator → interface
  kvskill_registration/derive.py       text skill to operator
  kvskill_registration/interface.py    the shared per-backbone interface
  kvskill_registration/run.py          the registration driver — resume-safe
RUN.md                               one command per experiment
env.sh.example                       path and interpreter template — copy to env.sh
```

## Tests

```bash
python -m pytest kvskill/tests kvskill-registration/tests
```

The GPU-dependent tests skip themselves when no device is visible.

## Citation

```bibtex
@misc{han2026kvskillforgingexpertisemodels,
      title={KV-Skill: Forging Expertise in the Model's Native Language},
      author={Zhaowei Han and Xiang Zhang and Bing Han and Kai Liu and Danqi Hu and Jie Liu},
      year={2026},
      eprint={2608.05475},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2608.05475},
}
```

## License

MIT — see [`LICENSE`](LICENSE).
