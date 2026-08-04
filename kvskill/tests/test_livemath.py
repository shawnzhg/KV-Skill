"""LiveMath protocol tests: parser behaviour + split fidelity to SoftSkill manifests."""

from pathlib import Path

import pytest

skillopt = pytest.importorskip("skillopt")

from kvskill.data.livemath import DATA_DIR, EXPECTED_COUNTS, build_messages, load_split
from kvskill.rl.rewards.livemath import reward

ITEM = {
    "question": "What is 1+1?",
    "choices": [
        {"label": "A", "text": "1"},
        {"label": "B", "text": "2"},
        {"label": "C", "text": "3"},
    ],
    "correct_choice": {"label": "B", "text": "2"},
}


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Reasoning...\n<answer>B</answer>", 1.0),
        ("<answer>A</answer> wait no <answer>B</answer>", 1.0),
        ("<answer>b.</answer>", 1.0),
        ("<answer>2</answer>", 1.0),
        ("blah blah\nB", 1.0),
        ("<answer>A</answer>", 0.0),
        ("I refuse to answer.", 0.0),
    ],
)
def test_reward_parser(text, expected):
    assert reward(text, ITEM) == expected


needs_data = pytest.mark.skipif(not DATA_DIR.exists(), reason="LiveMath data not downloaded")


@needs_data
def test_split_counts_match_softskill_manifest():
    for split, n in EXPECTED_COUNTS.items():
        items = load_split(split)
        assert len(items) == n, f"{split}: {len(items)} != {n}"
        for it in items:
            assert it["question"] and it["choices"] and it["correct_choice"]["label"]


@needs_data
def test_correct_answer_not_always_A():
    from collections import Counter

    for split in ("train", "val", "test"):
        dist = Counter(it["correct_choice"]["label"] for it in load_split(split))
        n = sum(dist.values())
        assert dist.most_common(1)[0][1] < n, f"{split}: correct answer still constant {dist}"
    a = [it["correct_choice"]["label"] for it in load_split("val")]
    b = [it["correct_choice"]["label"] for it in load_split("val")]
    assert a == b
    it = load_split("val")[0]
    cc = it["correct_choice"]
    assert any(c["label"] == cc["label"] and c["text"] == cc["text"] for c in it["choices"])


@needs_data
def test_splits_disjoint():
    ids = {s: {it["id"] for it in load_split(s)} for s in ("train", "val", "test")}
    assert not (ids["train"] & ids["test"]) and not (ids["train"] & ids["val"]) \
        and not (ids["val"] & ids["test"])


@needs_data
def test_prompt_contains_protocol_markers():
    item = load_split("val")[0]
    msgs = build_messages(item)
    assert msgs[0]["role"] == "system"
    assert "<answer>" in msgs[0]["content"]
    assert "## Question" in msgs[1]["content"]
    assert "## Choices" in msgs[1]["content"]
    assert "## Skill" not in msgs[0]["content"]
