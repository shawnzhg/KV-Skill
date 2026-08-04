"""Batched (not seq-packed) samplers for the hybrid Qwen3.5 model."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from kvskill.hf.cache import build_rollout_cache, merge_rollout_caches


@dataclass
class HybridRollout:
    response_ids: list[list[int]]
    logprobs: list[torch.Tensor]
    entropies: list[torch.Tensor]
    stop_reason: list[str]


@dataclass
class BatchRollout:
    response_ids: list[list[int]]
    stop_reason: list[str]
    logprobs: list[torch.Tensor] | None = None
    entropies: list[torch.Tensor] | None = None


def _sample_step(logits: torch.Tensor, temps: torch.Tensor) -> torch.Tensor:
    greedy = temps <= 0
    nxt = logits.argmax(-1)
    if not bool(greedy.all()):
        probs = torch.softmax(logits / temps.clamp(min=1e-6).unsqueeze(1), dim=-1)
        sampled = torch.multinomial(probs, 1).squeeze(1)
        nxt = torch.where(greedy, nxt, sampled)
    return nxt


@torch.no_grad()
def sample_group(flex, theta, prompt_ids: list[int], n_samples: int, *,
                 eos_token_ids: set[int], max_new_tokens: int,
                 temperature: float = 1.0, pad_token_id: int | None = None,
                 pos_offset: int | None = None) -> HybridRollout:
    device = flex.device
    text_model, lm_head = flex.text_model, flex.lm_head
    n = n_samples
    if pad_token_id is None:
        pad_token_id = next(iter(eos_token_ids))

    cache = build_rollout_cache(
        flex.text_cfg, flex.dims,
        s0=theta.s0_tensors(), conv0=theta.conv0_tensors(),
        keys=theta.k_tensors(), values=theta.v_tensors(),
        batch=n, device=device, compute_dtype=flex.dtype,
    )

    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).expand(n, -1)
    pos_kw = {}
    cur_pos = None
    if pos_offset is not None:
        lp = ids.shape[1]
        pos_kw = {"position_ids": torch.arange(pos_offset, pos_offset + lp,
                                               device=device).unsqueeze(0).expand(n, -1)}
        cur_pos = pos_offset + lp
    out = text_model(input_ids=ids, past_key_values=cache, use_cache=True, **pos_kw)
    logits = lm_head(out.last_hidden_state[:, -1, :]).float()

    eos = torch.tensor(sorted(eos_token_ids), device=device)
    pad = torch.tensor(pad_token_id, device=device)

    toks = torch.full((n, max_new_tokens), pad_token_id, dtype=torch.long, device=device)
    lp_buf = torch.zeros(n, max_new_tokens, dtype=torch.float32, device=device)
    ent_buf = torch.zeros(n, max_new_tokens, dtype=torch.float32, device=device)
    n_resp = torch.zeros(n, dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    hit_eos = torch.zeros(n, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        logp = torch.log_softmax(logits / max(temperature, 1e-6), dim=-1)
        if temperature > 0:
            nxt = torch.multinomial(logp.exp(), 1).squeeze(1)
        else:
            nxt = logp.argmax(-1)
        step_lp = logp.gather(1, nxt.unsqueeze(1)).squeeze(1)
        step_ent = -(logp.exp() * logp).sum(-1)

        is_eos = torch.isin(nxt, eos)
        hit_eos |= ~done & is_eos
        emit = ~done & ~is_eos
        rows = emit.nonzero(as_tuple=True)[0]
        toks[rows, n_resp[rows]] = nxt[rows]
        lp_buf[rows, n_resp[rows]] = step_lp[rows]
        ent_buf[rows, n_resp[rows]] = step_ent[rows]
        n_resp += emit.long()
        done |= is_eos
        if bool(done.all()):
            break

        step_ids = torch.where(done, pad, nxt)
        if cur_pos is not None:
            pos_kw = {"position_ids": torch.full((n, 1), cur_pos, dtype=torch.long,
                                                 device=device)}
            cur_pos += 1
        out = text_model(input_ids=step_ids.unsqueeze(1), past_key_values=cache,
                         use_cache=True, **pos_kw)
        logits = lm_head(out.last_hidden_state[:, -1, :]).float()

    toks_c, lp_c, ent_c = toks.cpu(), lp_buf.cpu(), ent_buf.cpu()
    n_c, eos_c = n_resp.cpu().tolist(), hit_eos.cpu().tolist()
    return HybridRollout(
        response_ids=[toks_c[i, : n_c[i]].tolist() for i in range(n)],
        logprobs=[lp_c[i, : n_c[i]].clone() for i in range(n)],
        entropies=[ent_c[i, : n_c[i]].clone() for i in range(n)],
        stop_reason=["eos" if eos_c[i] else "length" for i in range(n)],
    )


@torch.no_grad()
def sample_batch(flex, theta, prompts: list[list[int]], *,
                 eos_token_ids: set[int],
                 max_new_tokens: int | list[int],
                 temperature: float | list[float] = 0.0,
                 pad_token_id: int | None = None,
                 pos_offset: int | None = None,
                 want_diag: bool = False) -> BatchRollout:
    device = flex.device
    text_model, lm_head = flex.text_model, flex.lm_head
    B = len(prompts)
    if B == 0:
        return BatchRollout(response_ids=[], stop_reason=[])
    if pad_token_id is None:
        pad_token_id = next(iter(eos_token_ids))
    max_new = ([int(max_new_tokens)] * B if isinstance(max_new_tokens, int)
               else [int(m) for m in max_new_tokens])
    temps_l = ([float(temperature)] * B if isinstance(temperature, (int, float))
               else [float(t) for t in temperature])
    assert len(max_new) == B and len(temps_l) == B
    cap = max(max_new)


    row_caches, last_logits = [], []
    for ids_row in prompts:
        cache_i = build_rollout_cache(
            flex.text_cfg, flex.dims,
            s0=theta.s0_tensors(), conv0=theta.conv0_tensors(),
            keys=theta.k_tensors(), values=theta.v_tensors(),
            batch=1, device=device, compute_dtype=flex.dtype,
        )
        ids = torch.tensor(ids_row, dtype=torch.long, device=device).unsqueeze(0)
        pos_kw = {}
        if pos_offset is not None:
            pos_kw = {"position_ids": torch.arange(
                pos_offset, pos_offset + ids.shape[1], device=device).unsqueeze(0)}
        out = text_model(input_ids=ids, past_key_values=cache_i, use_cache=True, **pos_kw)
        last_logits.append(lm_head(out.last_hidden_state[:, -1, :]).float())
        row_caches.append(cache_i)

    cache, attn_mask, next_pos = merge_rollout_caches(
        flex.text_cfg, flex.dims, row_caches, device=device, compute_dtype=flex.dtype)
    if pos_offset is not None:

        p_slots = theta.k_tensors()[0].shape[-2]
        next_pos = next_pos + (pos_offset - p_slots)
    del row_caches
    logits = torch.cat(last_logits, dim=0)

    eos = torch.tensor(sorted(eos_token_ids), device=device)
    pad = torch.tensor(pad_token_id, device=device)
    temps = torch.tensor(temps_l, dtype=torch.float32, device=device)
    max_new_t = torch.tensor(max_new, dtype=torch.long, device=device)

    toks = torch.full((B, cap), pad_token_id, dtype=torch.long, device=device)
    n_resp = torch.zeros(B, dtype=torch.long, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    hit_eos = torch.zeros(B, dtype=torch.bool, device=device)
    ones_col = torch.ones(B, 1, dtype=attn_mask.dtype, device=device)
    lp_buf = ent_buf = None
    if want_diag:
        lp_buf = torch.zeros(B, cap, dtype=torch.float32, device=device)
        ent_buf = torch.zeros(B, cap, dtype=torch.float32, device=device)

    for _ in range(cap):
        if want_diag:
            logp = torch.log_softmax(
                logits / temps.clamp(min=1e-6).unsqueeze(1), dim=-1)
            greedy = temps <= 0
            nxt = logp.argmax(-1)
            if not bool(greedy.all()):
                sampled = torch.multinomial(logp.exp(), 1).squeeze(1)
                nxt = torch.where(greedy, nxt, sampled)
            step_lp = logp.gather(1, nxt.unsqueeze(1)).squeeze(1)
            step_ent = -(logp.exp() * logp).sum(-1)
        else:
            nxt = _sample_step(logits, temps)
        is_eos = torch.isin(nxt, eos)
        hit_eos |= ~done & is_eos
        emit = ~done & ~is_eos
        rows = emit.nonzero(as_tuple=True)[0]
        toks[rows, n_resp[rows]] = nxt[rows]
        if want_diag:
            lp_buf[rows, n_resp[rows]] = step_lp[rows]
            ent_buf[rows, n_resp[rows]] = step_ent[rows]
        n_resp += emit.long()
        done |= is_eos
        done |= n_resp >= max_new_t
        if bool(done.all()):
            break

        step_ids = torch.where(done, pad, nxt).unsqueeze(1)
        attn_mask = torch.cat([attn_mask, ones_col], dim=1)
        out = text_model(input_ids=step_ids, past_key_values=cache, use_cache=True,
                         attention_mask=attn_mask,
                         position_ids=next_pos.unsqueeze(1))
        next_pos += 1
        logits = lm_head(out.last_hidden_state[:, -1, :]).float()

    toks_c = toks.cpu()
    n_c, eos_c = n_resp.cpu().tolist(), hit_eos.cpu().tolist()
    lp_out = ent_out = None
    if want_diag:
        lp_c, ent_c = lp_buf.cpu(), ent_buf.cpu()
        lp_out = [lp_c[i, : n_c[i]].clone() for i in range(B)]
        ent_out = [ent_c[i, : n_c[i]].clone() for i in range(B)]
    return BatchRollout(
        response_ids=[toks_c[i, : n_c[i]].tolist() for i in range(B)],
        stop_reason=["eos" if eos_c[i] else "length" for i in range(B)],
        logprobs=lp_out, entropies=ent_out,
    )
