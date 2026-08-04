"""Generates a synthetic corpus of text-transformation skills."""
import json
import os
import random

RNG = random.Random(0)
WORDS = ("time year people way day man thing woman life child world school state family student "
         "group country problem hand part place case week company system program question work "
         "government number night point home water room mother area money story fact month lot "
         "right study book eye job word business issue side kind head house service friend").split()


def _sentence(n_lo=4, n_hi=8):
    n = RNG.randint(n_lo, n_hi)
    return " ".join(RNG.choice(WORDS) for _ in range(n))


def _nums(n_lo=4, n_hi=7):
    n = RNG.randint(n_lo, n_hi)
    return " ".join(str(RNG.randint(1, 99)) for _ in range(n))


RULES = [
    ("reverse_words", "Reverse the order of the words in the input.", _sentence, lambda s: " ".join(s.split()[::-1])),
    ("uppercase", "Convert the entire input to UPPERCASE.", _sentence, lambda s: s.upper()),
    ("first_letters", "Output the first letter of each word, concatenated (an acronym), uppercase.", _sentence, lambda s: "".join(w[0] for w in s.split()).upper()),
    ("word_count", "Output only the number of words in the input.", _sentence, lambda s: str(len(s.split()))),
    ("last_word", "Output only the last word of the input.", _sentence, lambda s: s.split()[-1]),
    ("every_second", "Output every second word (the 2nd, 4th, ... words).", _sentence, lambda s: " ".join(s.split()[1::2])),
    ("sort_words", "Sort the words alphabetically, space-separated.", _sentence, lambda s: " ".join(sorted(s.split()))),
    ("dedupe", "Remove duplicate words, keeping first occurrence order.", _sentence, lambda s: " ".join(dict.fromkeys(s.split()))),
    ("reverse_letters", "Reverse the letters within each word, keep word order.", _sentence, lambda s: " ".join(w[::-1] for w in s.split())),
    ("hyphenate", "Replace every space with a hyphen.", _sentence, lambda s: s.replace(" ", "-")),
    ("word_lengths", "Output the length of each word, space-separated.", _sentence, lambda s: " ".join(str(len(w)) for w in s.split())),
    ("swap_ends", "Swap the first and last words; keep the middle words in place.", _sentence, lambda s: (lambda w: " ".join([w[-1]] + w[1:-1] + [w[0]]) if len(w) > 1 else s)(s.split())),
    ("bracket_words", "Wrap each word in square brackets.", _sentence, lambda s: " ".join(f"[{w}]" for w in s.split())),
    ("count_vowels", "Output the total number of vowels (a,e,i,o,u) in the input.", _sentence, lambda s: str(sum(c in "aeiou" for c in s))),
    ("title_case", "Capitalize the first letter of every word (Title Case).", _sentence, lambda s: s.title()),
    ("no_vowels", "Delete all vowels (a,e,i,o,u) from the input.", _sentence, lambda s: "".join(c for c in s if c not in "aeiou")),
    ("sum_numbers", "The input is numbers; output their sum.", _nums, lambda s: str(sum(int(x) for x in s.split()))),
    ("max_number", "The input is numbers; output the largest.", _nums, lambda s: str(max(int(x) for x in s.split()))),
    ("sort_numbers", "The input is numbers; output them sorted ascending, space-separated.", _nums, lambda s: " ".join(str(x) for x in sorted(int(x) for x in s.split()))),
    ("double_numbers", "The input is numbers; output each multiplied by 2, space-separated.", _nums, lambda s: " ".join(str(int(x) * 2) for x in s.split())),
    ("first_two", "Output only the first two words.", _sentence, lambda s: " ".join(s.split()[:2])),
    ("repeat_first", "Output the first word three times, space-separated.", _sentence, lambda s: " ".join([s.split()[0]] * 3)),
    ("count_letters", "Output the total number of letters (ignore spaces).", _sentence, lambda s: str(len(s.replace(" ", "")))),
    ("alternate_case", "Uppercase odd-position words (1st,3rd,...), lowercase the rest.", _sentence, lambda s: " ".join(w.upper() if i % 2 == 0 else w.lower() for i, w in enumerate(s.split()))),
]

def _rot(k):
    return (f"rot{k}", f"Apply a Caesar cipher: shift every letter forward by {k} in the alphabet (wrap z->a).",
            _sentence, lambda s, k=k: "".join(chr((ord(c) - 97 + k) % 26 + 97) if c.isalpha() else c for c in s))
def _firstk(k):
    return (f"first{k}", f"Output only the first {k} words.", _sentence, lambda s, k=k: " ".join(s.split()[:k]))
def _lastk(k):
    return (f"last{k}", f"Output only the last {k} words.", _sentence, lambda s, k=k: " ".join(s.split()[-k:]))
def _everyk(k):
    return (f"every{k}", f"Output every {k}-th word (words at positions {k},{2*k},...).", _sentence,
            lambda s, k=k: " ".join(s.split()[k-1::k]))
def _repeatk(k):
    return (f"repeat{k}", f"Output the first word {k} times, space-separated.", _sentence,
            lambda s, k=k: " ".join([s.split()[0]] * k))
def _addk(k):
    return (f"add{k}", f"The input is numbers; add {k} to each, space-separated.", _nums,
            lambda s, k=k: " ".join(str(int(x) + k) for x in s.split()))
def _multk(k):
    return (f"mult{k}", f"The input is numbers; multiply each by {k}, space-separated.", _nums,
            lambda s, k=k: " ".join(str(int(x) * k) for x in s.split()))
def _dropfirstk(k):
    return (f"drop{k}", f"Remove the first {k} words; output the rest.", _sentence,
            lambda s, k=k: " ".join(s.split()[k:]))
def _subk(k):
    return (f"sub{k}", f"The input is numbers; subtract {k} from each, space-separated.", _nums,
            lambda s, k=k: " ".join(str(int(x) - k) for x in s.split()))
def _wordk(k):
    return (f"word{k}", f"Output only the word at position {k}.", lambda: _sentence(6, 9),
            lambda s, k=k: s.split()[k-1] if len(s.split()) >= k else "")
def _keeplonger(L):
    return (f"longer{L}", f"Output only the words with more than {L} letters.", _sentence,
            lambda s, L=L: " ".join(w for w in s.split() if len(w) > L))
def _takefirstchars(k):
    return (f"prefix{k}", f"Output the first {k} characters of each word, space-separated.", _sentence,
            lambda s, k=k: " ".join(w[:k] for w in s.split()))

RULES = RULES \
    + [_rot(k) for k in range(1, 26)] + [_firstk(k) for k in range(1, 13)] + [_lastk(k) for k in range(1, 13)] \
    + [_everyk(k) for k in range(2, 11)] + [_repeatk(k) for k in range(2, 11)] + [_addk(k) for k in range(1, 41)] \
    + [_multk(k) for k in range(2, 31)] + [_dropfirstk(k) for k in range(1, 11)] + [_subk(k) for k in range(1, 31)] \
    + [_wordk(k) for k in range(1, 9)] + [_keeplonger(L) for L in range(1, 9)] + [_takefirstchars(k) for k in range(1, 7)]

N_HELDOUT = 60


def build_skill(name, desc, gen, fn, n_train=40, n_val=10, n_test=40):
    def mk(n):
        out, seen = [], set()
        while len(out) < n:
            s = gen()
            if s in seen:
                continue
            seen.add(s)
            out.append({"input": s, "target": fn(s)})
        return out
    train, val, test = mk(n_train), mk(n_val), mk(n_test)

    ex = "\n".join(f"Input: {e['input']}  =>  Output: {e['target']}" for e in train[:3])
    rich = (f"# Skill: {name}\n{desc}\n\n## Worked examples\n{ex}\n\n"
            f"Apply this same transformation to any new input.")
    return {"name": name, "desc": rich, "items": {"train": train, "val": val, "test": test}}


def main():
    skills = [build_skill(n, d, g, f) for (n, d, g, f) in RULES]

    order = list(range(len(skills)))
    random.Random(7).shuffle(order)
    skills = [skills[i] for i in order]
    train, heldout = skills[:-N_HELDOUT], skills[-N_HELDOUT:]
    out = {"train": train, "heldout": heldout}
    path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "synth_skills.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {path}")
    print(f"  {len(train)} TRAIN skills, {len(heldout)} HELD-OUT (novel) skills")
    print(f"  held-out (novel) skills: {[s['name'] for s in heldout]}")
    ex = train[0]
    print(f"  example skill '{ex['name']}': {ex['desc']}")
    print(f"    input:  {ex['items']['train'][0]['input']}")
    print(f"    target: {ex['items']['train'][0]['target']}")


if __name__ == "__main__":
    main()
