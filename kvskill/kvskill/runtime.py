"""Generation and learner forward for the KV-Skill branch."""

from __future__ import annotations

import torch

from kvskill.hf.batching import _logprobs_from_hidden, _pad_batch


@torch.no_grad()
def generate_batch(flex, *, prompt_rows, eos_ids, pad_id, max_new_tokens,
                   temperature: float, chunk: int = 32) -> list[list[int]]:
    outs: list[list[int]] = []
    eos_sorted = sorted(eos_ids)
    for i in range(0, len(prompt_rows), chunk):
        rows = prompt_rows[i:i + chunk]
        L = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
        mask = torch.zeros(len(rows), L, dtype=torch.long)
        for j, r in enumerate(rows):
            input_ids[j, L - len(r):] = torch.tensor(r, dtype=torch.long)
            mask[j, L - len(r):] = 1
        gen = flex.model.generate(
            input_ids=input_ids.to(flex.device), attention_mask=mask.to(flex.device),
            do_sample=temperature > 0, temperature=max(temperature, 1e-6),
            top_p=1.0, top_k=0, max_new_tokens=max_new_tokens,
            pad_token_id=pad_id, eos_token_id=eos_sorted)
        for j in range(len(rows)):
            resp = gen[j, L:].tolist()
            for k, t in enumerate(resp):
                if t in eos_ids:
                    resp = resp[:k]
                    break
            else:
                while resp and resp[-1] == pad_id:
                    resp.pop()
            outs.append(resp)
        torch.cuda.empty_cache()
    return outs


def batched_logprobs(flex, branch, theta, prompts, responses, pad_id, *,
                     grad: bool, want_entropy: bool = False,
                     grad_checkpoint: bool = False, mm_prompts=None):
    branch.bind(theta)
    input_ids, rows, cols, targets = _pad_batch(prompts, responses, pad_id,
                                                flex.device)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    ckpt = grad and grad_checkpoint
    if ckpt:

        flex.text_model.train()
    try:
        with ctx:
            if mm_prompts is not None:
                from kvskill.mm import mm_forward, stack_mm
                mm = stack_mm(mm_prompts, input_ids.shape[1], flex.device,
                              flex.dtype)
                hidden = mm_forward(flex, input_ids, mm)
            else:
                hidden = flex.text_model(input_ids=input_ids,
                                         use_cache=False).last_hidden_state
            return _logprobs_from_hidden(hidden, rows, cols, targets,
                                         flex.lm_head, want_entropy=want_entropy)
    finally:
        if ckpt:
            flex.text_model.eval()


def decode_for_reward(tokenizer, resp_ids, *, harmony: bool) -> str:
    if harmony:
        from kvskill.chat import harmony_final_text
        return harmony_final_text(tokenizer.decode(resp_ids))
    return tokenizer.decode(resp_ids, skip_special_tokens=True)


def cut_at_answer(text: str) -> str:
    cut = text.find("</answer>")
    return text[: cut + len("</answer>")] if cut != -1 else text
