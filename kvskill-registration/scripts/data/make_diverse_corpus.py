"""Builds a diverse stage-1 (read) corpus across several text styles of the same skill."""
import glob
import json
import os
import random
import re

RNG = random.Random(0)
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _sents(t):
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", t.strip()) if x.strip()]
    return s or [t.strip()]


def to_steps(t):
    s = _sents(t)
    return "How to do this, step by step:\n" + "\n".join(f"Step {i+1}: {x}" for i, x in enumerate(s[:8]))


def to_method(t):
    s = _sents(t)
    head, rest = s[0], " ".join(s[1:]) or s[0]
    return f"# Skill\n## Overview\n{head}\n## Details\n{rest}\n## Usage\nApply this skill whenever the task calls for it."


def to_qa(t):
    return f"Q: What does the loaded skill do?\nA: {t.strip()}"


def to_code(name, desc):
    return (f"def {name}(input_text):\n    \"\"\"{desc.strip()}\"\"\"\n"
            f"    # read the input, apply the rule above, return the transformed output\n"
            f"    return apply_rule(input_text)")


def main():
    dolly = json.load(open(os.path.join(ROOT, "data", "skills_dolly.json")))
    RNG.shuffle(dolly)
    dolly = [t for t in dolly if 120 < len(t) < 900]

    synth = json.load(open(os.path.join(ROOT, "data", "synth_skills.json")))
    synth_train = synth["train"]

    docs = []
    for p in sorted(glob.glob(os.path.join(ROOT, "..", "SkillOpt", "ckpt", "*", "gpt5.5_skill.md"))) + \
             sorted(glob.glob(os.path.join(ROOT, "data", "skills", "*.md"))):
        try:
            t = open(p).read().strip()
            if t:
                docs.append(t[:2000])
        except OSError:
            pass

    train, held = [], []

    def add(style, texts, n_train, n_held):
        pool = list(texts)
        for t in pool[:n_train]:
            train.append({"style": style, "text": t})
        for t in pool[n_train:n_train + n_held]:
            held.append({"style": style, "text": t})

    add("dolly_prose",  dolly[0:320],                              300, 12)
    add("dolly_steps",  [to_steps(t) for t in dolly[320:500]],     168, 8)
    add("dolly_method", [to_method(t) for t in dolly[500:680]],    168, 8)
    add("synth_rule",   [s["desc"] for s in synth_train],           99, 8)
    add("synth_code",   [to_code(s["name"], s["desc"].splitlines()[1] if len(s["desc"].splitlines()) > 1 else s["desc"])
                         for s in synth_train[:70]],                 62, 6)
    add("method_doc",   docs,                                        8, 2)
    add("dolly_qa",     [to_qa(t) for t in dolly[680:700]],           0, 12)

    out = {"read_train": train, "read_heldout": held}
    path = os.path.join(ROOT, "data", "diverse_skills.json")
    json.dump(out, open(path, "w"), indent=1)
    from collections import Counter
    print(f"wrote {path}")
    print("train:", Counter(x["style"] for x in train))
    print("held :", Counter(x["style"] for x in held))
    print(f"total: {len(train)} train / {len(held)} held-out read skills")


if __name__ == "__main__":
    main()
