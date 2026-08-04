"""Benchmark reward functions, ported verbatim from SoftSkill's evaluators."""
from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s.strip()


def extract_answer(text: str) -> str:
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return text.strip()


def has_answer_tag(text: str) -> float:
    return 1.0 if re.search(r"<answer>.*?</answer>", text, re.DOTALL | re.IGNORECASE) else 0.0


def exact_match(prediction: str, gold_answers: list[str]) -> float:
    norm_pred = normalize_answer(prediction)
    for gold in gold_answers:
        if normalize_answer(gold) == norm_pred:
            return 1.0
    return 0.0


def f1_score(prediction: str, gold_answers: list[str]) -> float:
    norm_pred = normalize_answer(prediction)
    pred_tokens = norm_pred.split()

    if not pred_tokens:
        for gold in gold_answers:
            if not normalize_answer(gold).split():
                return 1.0
        return 0.0

    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = normalize_answer(gold).split()
        if not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        n_common = sum(common.values())
        if n_common == 0:
            continue
        precision = n_common / len(pred_tokens)
        recall = n_common / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)

    return best_f1


def sub_em(prediction: str, gold_answers: list[str]) -> float:
    norm_pred = normalize_answer(prediction)
    for gold in gold_answers:
        norm_gold = normalize_answer(gold)
        if norm_gold in norm_pred or norm_pred in norm_gold:
            return 1.0
    return 0.0


def searchqa_metrics(completion: str, gold_answers: list[str]) -> dict:
    answer = extract_answer(completion)
    return {
        "em": exact_match(answer, gold_answers),
        "f1": f1_score(answer, gold_answers),
        "sub_em": sub_em(answer, gold_answers),
    }


def normalize_label(text: str) -> str:
    return str(text).strip().upper().rstrip(".):")


def parse_choice_label(prediction_text: str, choices: list[dict]) -> str:
    answer = extract_answer(prediction_text)
    label = normalize_label(answer)
    valid_labels = {normalize_label(choice.get("label", "")) for choice in choices}
    if label in valid_labels:
        return label

    answer_lower = answer.lower()
    for choice in choices:
        choice_label = normalize_label(choice.get("label", ""))
        choice_text = str(choice.get("text", "")).strip()
        if choice_text and choice_text.lower() == answer_lower:
            return choice_label

    first_token = normalize_label(answer.split()[0]) if answer.split() else ""
    if first_token in valid_labels:
        return first_token
    return label


def mcq_is_correct(completion: str, choices: list[dict], correct_label: str) -> float:
    predicted = parse_choice_label(completion, choices)
    return 1.0 if predicted == normalize_label(correct_label) else 0.0


def reward_searchqa(completion: str, task: dict) -> float:
    pred = extract_answer(completion)
    golds = task["answers"]
    if task.get("shaped", True):
        return f1_score(pred, golds)
    return exact_match(pred, golds)


def reward_mcq(completion: str, task: dict) -> float:
    choices = task["choices"]
    correct_label = task["correct_label"]
    predicted = parse_choice_label(completion, choices)
    if predicted == normalize_label(correct_label):
        return 1.0
    if not task.get("shaped", True):
        return 0.0
    valid_labels = {normalize_label(c.get("label", "")) for c in choices}
    return 0.1 if predicted in valid_labels else 0.0


import string as _string

def _oq_norm(text: str) -> str:
    text = text.lower().strip().replace(",", "")
    text = "".join(ch for ch in text if ch not in _string.punctuation or ch in "0123456789.-" or ch == "%")
    import re as _re
    text = _re.sub(r"\b(million|millions|billion|billions|dollars|dollar|nominal)\b", " ", text)
    return " ".join(text.split())


def officeqa_metrics(prediction: str, golds: list) -> dict:
    from collections import Counter
    import re as _re
    m = _re.search(r"<answer>(.*?)</answer>", prediction, _re.S)
    pred = (m.group(1) if m else prediction).strip()
    best_em, best_f1 = 0.0, 0.0
    for gold in golds:
        p, g = _oq_norm(pred), _oq_norm(str(gold))
        em = 1.0 if p == g else 0.0
        pt, gt = p.split(), g.split()
        if not pt or not gt:
            f1 = 1.0 if pt == gt else 0.0
        else:
            common = Counter(pt) & Counter(gt)
            n = sum(common.values())
            f1 = 0.0 if n == 0 else 2 * (n / len(pt)) * (n / len(gt)) / ((n / len(pt)) + (n / len(gt)))
        best_em, best_f1 = max(best_em, em), max(best_f1, f1)
    return {"em": best_em, "f1": best_f1}


def _hm_norm(text: str) -> str:
    import re as _re
    t = text.strip().replace(",", "").replace("$", "").rstrip(".")
    m = _re.findall(r"-?\d+\.?\d*", t)
    return m[-1] if m else t.strip().upper()


def hardmath_is_correct(prediction: str, golds) -> float:
    import re as _re
    m = _re.search(r"<answer>(.*?)</answer>", prediction, _re.S)
    pred = (m.group(1) if m else prediction).strip()
    p = _hm_norm(pred)
    for g in (golds if isinstance(golds, (list, tuple)) else [golds]):
        gs = str(g).strip()
        if _hm_norm(gs) == p:
            return 1.0
        try:
            if abs(float(p) - float(_hm_norm(gs))) <= 1e-2 * max(1.0, abs(float(_hm_norm(gs)))):
                return 1.0
        except Exception:
            pass

        pl = "".join(sorted(c for c in pred.upper() if c.isalpha()))
        gl = "".join(sorted(c for c in gs.upper() if c.isalpha()))
        if pl and pl == gl:
            return 1.0
        if pred.upper() == gs.upper():
            return 1.0
    return 0.0
