"""Packing utilities for the flex-attention models (cartridges convention):."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PackedBatch:
    input_ids: torch.Tensor
    seq_ids: torch.Tensor
    position_ids: torch.Tensor
    response_mask: torch.Tensor
    seq_lens: list[int]
    prompt_lens: list[int]


def pack_sequences(
    prompts: list[list[int]],
    responses: list[list[int]],
    device: str | torch.device = "cpu",
) -> PackedBatch:
    assert len(prompts) == len(responses)
    ids, seqs, poss, mask = [], [], [], []
    seq_lens, prompt_lens = [], []
    for i, (p, r) in enumerate(zip(prompts, responses)):
        full = list(p) + list(r)
        ids.extend(full)
        seqs.extend([i] * len(full))
        poss.extend(range(len(full)))
        mask.extend([False] * len(p) + [True] * len(r))
        seq_lens.append(len(full))
        prompt_lens.append(len(p))
    return PackedBatch(
        input_ids=torch.tensor(ids, dtype=torch.long, device=device),
        seq_ids=torch.tensor(seqs, dtype=torch.long, device=device),
        position_ids=torch.tensor(poss, dtype=torch.long, device=device),
        response_mask=torch.tensor(mask, dtype=torch.bool, device=device),
        seq_lens=seq_lens,
        prompt_lens=prompt_lens,
    )


def gather_response_logprobs(logits: torch.Tensor, batch: PackedBatch,
                             chunk_size: int = 1024) -> torch.Tensor:
    logits = logits.squeeze(0)
    tgt_idx = batch.response_mask.nonzero(as_tuple=True)[0]
    pred_idx = tgt_idx - 1
    targets = batch.input_ids[tgt_idx]
    out = []
    for i in range(0, len(tgt_idx), chunk_size):
        rows = logits[pred_idx[i : i + chunk_size]].float()
        picked = rows.gather(1, targets[i : i + chunk_size].unsqueeze(1)).squeeze(1)
        out.append(picked - torch.logsumexp(rows, dim=-1))
    return torch.cat(out)


def split_by_sequence(flat: torch.Tensor, batch: PackedBatch) -> list[torch.Tensor]:
    lens = [sl - pl for sl, pl in zip(batch.seq_lens, batch.prompt_lens)]
    return list(torch.split(flat, lens))
