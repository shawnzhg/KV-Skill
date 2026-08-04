"""Test-set evaluation for the ablation carriers under a fixed per-benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import kvskill
from kvskill.ablation.carriers import load_carrier
from kvskill.ablation.mm_bridge import DOCVQA_FACE
from kvskill.runtime import cut_at_answer, decode_for_reward

FACES = {
    "searchqa": dict(enable_thinking=False, temperature=0.0, max_new=2048),
    "livemath": dict(enable_thinking=False, temperature=0.0, max_new=8000),
    "docvqa": dict(enable_thinking=DOCVQA_FACE["enable_thinking"],
                   temperature=0.0, max_new=DOCVQA_FACE["test_max_new"]),
}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True,
                    help="carrier artifact dir (meta.json declares the type)")
    ap.add_argument("--bench", required=True, choices=sorted(FACES))
    ap.add_argument("--model_name", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=32,
                    help="generation batch width")
    ap.add_argument("--max_new", type=int, default=0,
                    help="0 = the declared face; any override is flagged as a "
                         "face mismatch in the output")
    a = ap.parse_args()

    face = dict(FACES[a.bench])
    face_mismatch = bool(a.max_new and a.max_new != face["max_new"])
    if a.max_new:
        face["max_new"] = a.max_new
    from kvskill.dims import FlexAuto
    from kvskill.chat import is_harmony, stop_token_ids, tokenize_prompt
    from kvskill.rl.tasks import get_task

    task = get_task(a.bench)
    mm = bool(getattr(task, "is_multimodal", False))
    print(f"[eval_hf] protocol face: bench={a.bench} thinking="
          f"{'ON' if face['enable_thinking'] else 'OFF'} "
          f"temperature={face['temperature']} (greedy) "
          f"max_new={face['max_new']}"
          + (f" | multimodal: MPT={DOCVQA_FACE['max_prompt_tokens']}(eval does not truncate) "
             f"mm_chunk={DOCVQA_FACE['eval_chunk']} metric=ANLS(+hard ANLS>=0.999) "
             f"answer extraction=SkillOpt extract_answer" if mm else "")
          + ("  FACE OVERRIDE — not comparable to the main table" if face_mismatch else ""),
          flush=True)

    flex = FlexAuto(a.model_name, multimodal=mm)
    carrier = load_carrier(a.artifact, flex)
    if mm:
        from kvskill.ablation.mm_bridge import MMCarrier, build_prompt
        carrier = MMCarrier(flex, carrier)
    print(f"[eval_hf] carrier={carrier.name} artifact={a.artifact} "
          f"n_params={carrier.num_trainable():,}", flush=True)

    eos_ids = stop_token_ids(flex.tokenizer,
                             getattr(flex.model, "generation_config", None))
    pad_id = flex.tokenizer.pad_token_id or next(iter(eos_ids))
    harmony = is_harmony(flex.tokenizer)
    cut = (cut_at_answer if getattr(task, "cut_first_answer", True)
           else (lambda t: t))

    pool = {"train": task.train_items, "val": task.val_items,
            "test": getattr(task, "test_items", None)}[a.split]
    assert pool is not None, f"task {a.bench} has no {a.split} split"
    items = pool[: a.limit] if a.limit else pool


    prompts = ([(lambda it=it: build_prompt(flex, task, it)) for it in items]
               if mm else
               [tokenize_prompt(flex.tokenizer, task.build_messages(it),
                                enable_thinking=face["enable_thinking"])
                for it in items])

    t0 = time.time()
    resp = carrier.generate(prompts, eos_ids=eos_ids, pad_id=pad_id,
                            max_new_tokens=face["max_new"],
                            temperature=face["temperature"], chunk=a.chunk)
    t_gen = time.time() - t0

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hard_fn = getattr(task, "hard_metric", None)
    correct, hard_sum, n_trunc = 0.0, 0.0, 0
    with open(out / f"per_item_{a.split}.jsonl", "w") as f:
        for it, r in zip(items, resp):
            text = cut(decode_for_reward(flex.tokenizer, r, harmony=harmony))
            em = task.metric(text, it)
            correct += em
            row = {"id": it.get("id"), "em": em, "resp_len": len(r),
                   "resp": text[-200:]}
            if hard_fn is not None:
                row["hard"] = hard_fn(text, it)
                hard_sum += row["hard"]
            if len(r) >= face["max_new"]:
                n_trunc += 1
            f.write(json.dumps(row) + "\n")
    n = max(1, len(items))
    em = correct / n
    se = (em * (1 - em) / n) ** 0.5
    result = {"bench": a.bench, "split": a.split, "n": len(items), "em": em,
              "se_binomial": se, "truncated": n_trunc / n,
              "artifact": a.artifact, "carrier": carrier.name,
              "model": a.model_name, "single_run": True,
              "face": {"thinking": face["enable_thinking"],
                       "temperature": face["temperature"],
                       "max_new": face["max_new"],
                       "multimodal": mm,
                       "mm_chunk": DOCVQA_FACE["eval_chunk"] if mm else None,
                       "mismatch_vs_declared": face_mismatch},
              "t_generate_s": t_gen}
    if hard_fn is not None:
        result["hard"] = hard_sum / n
    (out / f"eval_{a.split}.json").write_text(json.dumps(result, indent=2))
    print(f"[eval_hf] split={a.split} n={n} em={em:.4f} "
          + (f"hard={hard_sum/n:.4f} " if hard_fn is not None else "")
          + f"truncated={n_trunc/n:.4f} max_new={face['max_new']} "
          f"t={t_gen:.0f}s", flush=True)


if __name__ == "__main__":
    main()
