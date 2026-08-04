"""Vectorized packed sampler for flex-attention models with a trainable."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RolloutResult:
    response_ids: list[list[int]]
    logprobs: list[torch.Tensor]
    entropies: list[torch.Tensor]
    stop_reason: list[str]


@torch.no_grad()
def sample_packed(
    model,
    cache,
    prompts: list[list[int]],
    *,
    eos_token_ids: set[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    device: str = "cuda",
) -> RolloutResult:
    n = len(prompts)
    model.eval()


    ids = torch.tensor([t for p in prompts for t in p], dtype=torch.long, device=device)
    seq = torch.cat([torch.full((len(p),), i, dtype=torch.long) for i, p in enumerate(prompts)]).to(device)
    pos = torch.cat([torch.arange(len(p), dtype=torch.long) for p in prompts]).to(device)
    out = model(input_ids=ids, seq_ids=seq, position_ids=pos,
                past_key_values=cache, use_cache=True, mode="generate")

    last_idx = torch.cumsum(torch.tensor([len(p) for p in prompts], device=device), 0) - 1
    logits = out.logits.squeeze(0)[last_idx]

    resp_ids: list[list[int]] = [[] for _ in range(n)]
    lp_buf: list[list[torch.Tensor]] = [[] for _ in range(n)]
    ent_buf: list[list[torch.Tensor]] = [[] for _ in range(n)]
    stop = ["length"] * n

    active = torch.arange(n, device=device)
    cur_pos = torch.tensor([len(p) for p in prompts], device=device)
    eos = torch.tensor(sorted(eos_token_ids), device=device)

    for _ in range(max_new_tokens):
        logp = torch.log_softmax(logits.float() / max(temperature, 1e-6), dim=-1)
        if temperature > 0:
            nxt = torch.multinomial(logp.exp(), 1).squeeze(1)
        else:
            nxt = logp.argmax(-1)
        step_lp = logp.gather(1, nxt.unsqueeze(1)).squeeze(1)
        step_ent = -(logp.exp() * logp).sum(-1)

        is_eos = torch.isin(nxt, eos)

        nxt_c, lp_c, ent_c, eos_c = (nxt.cpu(), step_lp.cpu(), step_ent.cpu(), is_eos.cpu())
        act_c = active.cpu()
        keep_rows = []
        for row, (s, tok) in enumerate(zip(act_c.tolist(), nxt_c.tolist())):
            if eos_c[row]:
                stop[s] = "eos"
                continue
            resp_ids[s].append(tok)
            lp_buf[s].append(lp_c[row])
            ent_buf[s].append(ent_c[row])
            keep_rows.append(row)
        if not keep_rows:
            break
        keep = torch.tensor(keep_rows, device=device)
        active = active[keep]
        step_ids = nxt[keep]
        step_pos = cur_pos[active]
        cur_pos[active] += 1

        out = model(input_ids=step_ids, seq_ids=active, position_ids=step_pos,
                    past_key_values=cache, use_cache=True, mode="generate")
        logits = out.logits.squeeze(0)[-len(keep_rows):]

    cache.clear()
    return RolloutResult(
        response_ids=resp_ids,
        logprobs=[torch.stack(b) if b else torch.empty(0) for b in lp_buf],
        entropies=[torch.stack(b) if b else torch.empty(0) for b in ent_buf],
        stop_reason=stop,
    )
