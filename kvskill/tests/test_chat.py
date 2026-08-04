"""Tests for kvskill.chat's stop-token resolution and prompt tokenization."""

import pytest

from kvskill.chat import PromptTooLongError, stop_token_ids, tokenize_prompt


class FakeTok:
    eos_token_id = 100

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True,
                            enable_thinking=False):
        return list(range(20))


class FakeGenCfg:
    def __init__(self, eos):
        self.eos_token_id = eos


def test_stop_tokens_merges_generation_config_list():
    ids = stop_token_ids(FakeTok(), FakeGenCfg([100, 200]))
    assert ids == {100, 200}


def test_stop_tokens_scalar_and_none():
    assert stop_token_ids(FakeTok(), FakeGenCfg(300)) == {100, 300}
    assert stop_token_ids(FakeTok(), None) == {100}


def test_stop_tokens_requires_some_eos():
    class NoEos:
        eos_token_id = None

    with pytest.raises(ValueError):
        stop_token_ids(NoEos(), None)


def test_tokenize_prompt_fails_loud_on_overflow():
    with pytest.raises(PromptTooLongError):
        tokenize_prompt(FakeTok(), [], max_tokens=10)
    assert len(tokenize_prompt(FakeTok(), [], max_tokens=None)) == 20
    assert len(tokenize_prompt(FakeTok(), [], max_tokens=20)) == 20
