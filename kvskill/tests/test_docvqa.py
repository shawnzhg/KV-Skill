"""CPU tests for the DocVQA cell — the first multimodal benchmark in this repo."""

import json
import os
from pathlib import Path

import pytest
import torch

pytest.importorskip("PIL", reason="DocVQA needs Pillow (envs/site-docvqa)")

from kvskill.mm import MMPrompt, _is_positional, stack_mm


ROOT = os.environ.get("KVSKILL_ROOT",
                      str(Path(__file__).resolve().parent.parent))
MANIFEST = os.path.join(ROOT, "third_party/SkillOpt/data/docvqa_id_split")
SPLIT = os.path.join(ROOT, "data/docvqa/splits")
needs_data = pytest.mark.skipif(
    not os.path.isdir(SPLIT),
    reason="DocVQA split not materialized (scripts/materialize_docvqa.py)")


@needs_data
def test_split_is_the_published_manifest():
    from kvskill.data import docvqa

    for split, n in docvqa.EXPECTED_COUNTS.items():
        items = docvqa.load_split(split)
        assert len(items) == n
        man = json.load(open(os.path.join(MANIFEST, split, "items.json")))
        assert [str(i["id"]) for i in items] == [str(m["questionId"]) for m in man]


@needs_data
def test_every_item_has_answers_and_a_readable_image():
    from kvskill.data import docvqa

    for split in docvqa.EXPECTED_COUNTS:
        for it in docvqa.load_split(split):
            assert it["answers"], f"{split}/{it['id']} lost its gold answers"
            assert os.path.getsize(it["image_path"]) > 0


@needs_data
def test_prompt_text_is_byte_identical_to_skillopt():
    from kvskill.data import docvqa

    items = docvqa.load_split("val")[:5]
    seed = open(os.path.join(
        ROOT, "third_party/SkillOpt/skillopt/envs/docvqa/skills/initial.md")).read()
    for it in items:
        docvqa.assert_prompt_matches_skillopt(it, "")
        docvqa.assert_prompt_matches_skillopt(it, seed)


@needs_data
def test_message_shape_is_text_then_image():
    from kvskill.data import docvqa

    it = docvqa.load_split("val")[0]
    msgs = docvqa.build_messages(it)
    assert [m["role"] for m in msgs] == ["system", "user"]
    kinds = [c["type"] for c in msgs[1]["content"]]
    assert kinds == ["text", "image"], "SkillOpt puts the text BEFORE the image"
    assert msgs[1]["content"][1]["image"] == it["image_path"]


@needs_data
def test_reward_is_their_anls_and_task_opts_out_of_cut():
    from kvskill.rl.rewards.docvqa import hard_reward, reward
    from kvskill.rl.tasks import get_task

    task = get_task("docvqa")
    assert task.is_multimodal is True
    assert task.cut_first_answer is False

    item = {"answers": ["0.28", "0.280"]}
    assert reward("<answer>0.28</answer>", item) == 1.0
    assert hard_reward("<answer>0.28</answer>", item) == 1.0
    part = reward("<answer>0.29</answer>", {"answers": ["0.28"]})
    assert 0 < part < 1
    assert hard_reward("<answer>0.29</answer>", {"answers": ["0.28"]}) == 0.0
    assert reward("<answer>totally wrong</answer>", item) == 0.0


@needs_data
def test_last_answer_block_wins_which_is_why_cut_is_off():
    from kvskill.runtime import cut_at_answer
    from kvskill.rl.rewards.docvqa import reward

    text = "<answer>wrong</answer> on reflection <answer>0.28</answer>"
    assert reward(text, {"answers": ["0.28"]}) == 1.0
    assert reward(cut_at_answer(text), {"answers": ["0.28"]}) == 0.0


def test_stack_mm_pads_positional_and_concats_the_rest():
    p1 = MMPrompt(ids=[1, 2, 3], text="a", images=["x"], extra={
        "pixel_values": torch.ones(4, 8), "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "token_type_ids": torch.ones(1, 3, dtype=torch.long)})
    p2 = MMPrompt(ids=[1, 2, 3, 4, 5], text="b", images=["y"], extra={
        "pixel_values": torch.ones(6, 8), "image_grid_thw": torch.tensor([[1, 2, 3]]),
        "token_type_ids": torch.ones(1, 5, dtype=torch.long)})


    out = stack_mm([p1, p2], width=7, device="cpu", dtype=torch.float16)

    assert out["pixel_values"].shape == (10, 8)
    assert out["pixel_values"].dtype == torch.float16
    assert out["image_grid_thw"].shape == (2, 3)
    assert out["image_grid_thw"].dtype == torch.long
    tt = out["token_type_ids"]
    assert tt.shape == (2, 7)
    assert tt[0].tolist() == [1, 1, 1, 0, 0, 0, 0]
    assert tt[1].tolist() == [1, 1, 1, 1, 1, 0, 0]


def test_mmprompt_is_a_drop_in_for_the_shared_right_padder():
    from kvskill.hf.batching import _pad_batch

    p = MMPrompt(ids=[7, 8, 9], text="t", images=[], extra={})
    assert len(p) == 3 and list(p) == [7, 8, 9]
    ids, rows, cols, targets = _pad_batch([p], [[11, 12]], pad_id=0, device="cpu")
    assert ids[0].tolist() == [7, 8, 9, 11, 12]
    assert cols.tolist() == [2, 3] and targets.tolist() == [11, 12]


def test_positional_split_is_by_name_not_shape():
    assert _is_positional("token_type_ids", torch.zeros(1, 5))
    assert _is_positional("mm_token_type_ids", torch.zeros(1, 5, 2))
    assert not _is_positional("image_grid_thw", torch.zeros(1, 3))
    assert not _is_positional("pixel_values", torch.zeros(9, 1536))


def test_ambiguous_concat_key_fails_loudly():
    p = MMPrompt(ids=[1, 2, 3], text="a", images=[], extra={
        "image_grid_thw": torch.tensor([[1, 2, 2]])})
    with pytest.raises(RuntimeError, match="cannot be told apart"):
        stack_mm([p], width=3, device="cpu")
    q = MMPrompt(ids=[1, 2, 3, 4], text="b", images=[], extra={
        "image_grid_thw": torch.tensor([[1, 2, 3]])})
    out = stack_mm([p, q], width=4, device="cpu")
    assert out["image_grid_thw"].shape == (2, 3)


@needs_data
def test_processor_expands_the_image_placeholder():
    transformers = pytest.importorskip("transformers")
    from kvskill.mm import build_mm_prompt
    from kvskill.data import docvqa

    try:
        proc = transformers.AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B")
    except Exception as e:
        pytest.skip(f"no local processor: {e}")

    class _Flex:
        processor = proc

    it = docvqa.load_split("val")[0]
    p = build_mm_prompt(_Flex(), docvqa.build_messages(it))
    img_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    n_img = sum(1 for t in p.ids if t == img_id)
    assert n_img > 100, "placeholder was not expanded"
    assert len(p.ids) > n_img
    assert p.images == [it["image_path"]]
    assert "pixel_values" in p.extra

    assert p.text.count("<|image_pad|>") == 1


@needs_data
def test_rendered_text_expands_to_exactly_the_learner_ids_qwen():
    transformers = pytest.importorskip("transformers")
    from kvskill.mm import build_mm_prompt
    from kvskill.data import docvqa

    try:
        proc = transformers.AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B")
    except Exception as e:
        pytest.skip(f"no local processor: {e}")

    class _Flex:
        processor = proc

    tok = proc.tokenizer
    img = tok.convert_tokens_to_ids("<|image_pad|>")
    p = build_mm_prompt(_Flex(), docvqa.build_messages(docvqa.load_split("val")[0]))
    n_img = sum(1 for t in p.ids if t == img)

    for add_special in (True, False):
        ids = tok(p.text, add_special_tokens=add_special)["input_ids"]
        assert sum(1 for t in ids if t == img) == 1
        assert len(ids) + n_img - 1 == len(p.ids), (
            f"add_special_tokens={add_special}: rendered text tokenizes to "
            f"{len(ids)} ids, which cannot expand to the learner's {len(p.ids)}")

    ids = tok(p.text, add_special_tokens=False)["input_ids"]
    i, j = ids.index(img), p.ids.index(img)
    assert ids[:i] == p.ids[:j], "prefix differs"
    assert ids[i + 1:] == p.ids[j + n_img:], "suffix differs"


@needs_data
def test_tensorless_prompt_is_server_only():
    transformers = pytest.importorskip("transformers")
    from kvskill.mm import build_mm_prompt, generate_mm
    from kvskill.data import docvqa

    try:
        proc = transformers.AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B")
    except Exception as e:
        pytest.skip(f"no local processor: {e}")

    class _Flex:
        processor = proc

    msgs = docvqa.build_messages(docvqa.load_split("val")[0])
    full = build_mm_prompt(_Flex(), msgs)
    lite = build_mm_prompt(_Flex(), msgs, tensors=False)
    assert lite.text == full.text and lite.images == full.images
    assert lite.extra == {} and lite.tensors is False
    assert len(lite.ids) < len(full.ids)
    with pytest.raises(AssertionError, match="tensors=False"):
        stack_mm([lite], width=len(lite.ids), device="cpu")
    with pytest.raises(AssertionError, match="processed prompts"):
        generate_mm(None, [lite], eos_ids={0}, pad_id=0, max_new_tokens=1,
                    temperature=0.0)


@needs_data
@pytest.mark.parametrize("model,off_tail", [
    ("Qwen/Qwen3.5-4B", "</think>"),
])
def test_thinking_is_off_on_the_image_prompt(model, off_tail):
    transformers = pytest.importorskip("transformers")
    from kvskill.mm import build_mm_prompt
    from kvskill.data import docvqa

    try:
        proc = transformers.AutoProcessor.from_pretrained(model)
    except Exception as e:
        pytest.skip(f"no local processor for {model}: {e}")

    class _Flex:
        processor = proc

    msgs = docvqa.build_messages(docvqa.load_split("val")[0])
    off = build_mm_prompt(_Flex(), msgs, enable_thinking=False).text
    on = build_mm_prompt(_Flex(), msgs, enable_thinking=True).text
    assert off != on, "enable_thinking was dropped by the processor template"
    assert off.rstrip().endswith(off_tail), off[-80:]
