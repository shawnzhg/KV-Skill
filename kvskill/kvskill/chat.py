"""Chat tokenization and stop-token utilities."""

from __future__ import annotations


class PromptTooLongError(ValueError):
    pass


def stop_token_ids(tokenizer, generation_config=None) -> set[int]:
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    if generation_config is not None:
        eos = generation_config.eos_token_id
        if eos is None:
            eos = []
        elif isinstance(eos, int):
            eos = [eos]
        ids.update(int(e) for e in eos)
    if not ids:
        raise ValueError("no EOS token id could be derived")
    return ids


def is_harmony(tokenizer) -> bool:
    tpl = getattr(tokenizer, "chat_template", None) or ""
    return "<|channel|>" in tpl


def tokenize_prompt(tokenizer, messages, *, enable_thinking: bool = False,
                    max_tokens: int | None = None,
                    reasoning_effort: str | None = None) -> list[int]:
    kwargs = dict(tokenize=True, add_generation_prompt=True)
    if is_harmony(tokenizer):
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        if reasoning_effort is not None:
            raise ValueError(
                "reasoning_effort is a harmony-only knob; this tokenizer's "
                "chat template would silently drop it")
        try:
            ids = tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
        except TypeError:
            ids = tokenizer.apply_chat_template(messages, **kwargs)

    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    if max_tokens is not None and len(ids) > max_tokens:
        raise PromptTooLongError(f"prompt has {len(ids)} tokens > cap {max_tokens}")
    return list(ids)


_HARMONY_FINAL = "<|channel|>final"
_HARMONY_MSG = "<|message|>"
_HARMONY_STOPS = ("<|return|>", "<|end|>", "<|call|>", "<|endoftext|>")


def harmony_final_text(text: str) -> str:
    i = text.rfind(_HARMONY_FINAL)
    if i == -1:
        return ""
    j = text.find(_HARMONY_MSG, i)
    if j == -1:
        return ""
    out = text[j + len(_HARMONY_MSG):]
    cut = min((k for k in (out.find(s) for s in _HARMONY_STOPS) if k != -1),
              default=-1)
    return out[:cut] if cut != -1 else out
