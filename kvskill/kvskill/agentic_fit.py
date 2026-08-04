"""Loads seed-fitting prompts for agentic benchmarks from recorded training."""

from __future__ import annotations

import glob
import json

STYLES = {
    "alfworld": "user",
    "officeqa": "system",
    "ssb": "system",
}


class AgenticPromptTask:

    is_multimodal = False

    def __init__(self, tokenizer, prompts, skill_text, style):
        self.tokenizer = tokenizer
        self.skill_text = skill_text
        self.style = style
        self.train_items = prompts

    def raw_prompt_ids(self, item, skill):
        if not skill:
            return list(item["ids"])
        return self.tokenizer.encode(_insert(item["text"], self.skill_text, self.style),
                                     add_special_tokens=False)


def _insert(text: str, skill: str, style: str) -> str:
    anchor = f"<|im_start|>{style}\n"
    i = text.find(anchor)
    if i < 0:
        raise ValueError(
            f"could not find the {anchor!r} anchor in the prompt, cannot "
            f"insert the seed with style={style!r}. This backbone's chat "
            f"template may not be im_start-based and needs its own adapter.")
    j = i + len(anchor)
    return text[:j] + skill + "\n" + text[j:]


def load_agentic_prompts(tokenizer, pattern: str, *, n_items: int,
                         turns_per_episode: int = 4):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"--fit_prompts_jsonl matched no files: {pattern!r}")
    out, seen = [], set()
    n_read = n_dup = n_short = n_rt = 0
    for fn in files:
        for line in open(fn):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            n_read += 1
            eid = str(d.get("episode_id", ""))
            turns = d.get("turns") or []
            if not turns:
                n_short += 1
                continue
            for ti, tn in enumerate(turns[:turns_per_episode]):
                key = (eid, ti)
                if key in seen:
                    n_dup += 1
                    continue
                ids = tn.get("prompt_token_ids")
                if not ids:
                    n_short += 1
                    continue
                ids = list(ids)
                text = tokenizer.decode(ids, skip_special_tokens=False)

                if tokenizer.encode(text, add_special_tokens=False) != ids:
                    n_rt += 1
                    continue
                seen.add(key)
                out.append({"ids": ids, "text": text, "episode_id": eid, "turn": ti})
                if len(out) >= n_items:
                    break
            if len(out) >= n_items:
                break
        if len(out) >= n_items:
            break
    stats = dict(files=len(files), rollouts_read=n_read, kept=len(out),
                 episodes=len({e for e, _ in seen}),
                 dropped_dup=n_dup, dropped_no_turn=n_short,
                 dropped_roundtrip=n_rt)
    if not out:
        raise ValueError(f"got no usable prompts at all: {stats}")
    print(f"[agentic_fit] {stats}", flush=True)
    return out, stats
