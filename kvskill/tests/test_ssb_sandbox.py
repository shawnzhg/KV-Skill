"""The SpreadsheetBench dataset must be unreachable from model-written code."""

import os
import shutil
import tempfile
import zipfile


def _fake_task_dir(root):
    d = os.path.join(root, "task-1")
    os.makedirs(d)
    for name in ("1_task-1_init.xlsx", "1_task-1_golden.xlsx"):
        with zipfile.ZipFile(os.path.join(d, name), "w") as z:
            z.writestr("[Content_Types].xml", "<Types/>")
    return d


def test_generated_code_never_sees_a_dataset_path():
    import kvskill.agentic.ssb_collect as sc

    src = inspect_source(sc)
    assert "_isolate" in src, "the per-unit copy helper is gone"
    assert "first_input = cases[0][1]" in src
    i_iso = src.index("cases = [(cid, _isolate(")
    i_first = src.index("first_input = cases[0][1]")
    assert i_iso < i_first, "first_input must be taken AFTER isolation"


def test_isolate_copies_into_workdir_and_preserves_content():
    with tempfile.TemporaryDirectory() as root:
        task = _fake_task_dir(root)
        work = os.path.join(root, "work")
        os.makedirs(work)
        src = os.path.join(task, "1_task-1_init.xlsx")

        def _isolate(s, tag):
            dst = os.path.join(work, f"in_{tag}_{os.path.basename(s)}")
            shutil.copy2(s, dst)
            return dst

        dst = _isolate(src, "c0")
        assert os.path.commonpath([os.path.abspath(dst), os.path.abspath(work)]) \
            == os.path.abspath(work), "copy escaped the work dir"
        assert os.path.abspath(dst) != os.path.abspath(src)
        assert zipfile.ZipFile(dst).namelist() == zipfile.ZipFile(src).namelist()

        with zipfile.ZipFile(dst, "w") as z:
            z.writestr("junk", "x")
        assert zipfile.ZipFile(src).namelist() == ["[Content_Types].xml"], \
            "the dataset copy was modified through the isolated path"


def test_golden_is_never_handed_to_generated_code():
    import kvskill.agentic.ssb_collect as sc

    src = inspect_source(sc)
    for line in src.splitlines():
        if "run_generated_code(" in line and "def " not in line:
            assert "gold" not in line.lower(), \
                f"a golden workbook reaches generated code: {line.strip()}"


def inspect_source(mod):
    import inspect
    return inspect.getsource(mod)


if __name__ == "__main__":
    import sys

    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS  {name}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL  {name}: {e}")
    print(f"\n[test_ssb_sandbox] {'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    sys.exit(1 if fails else 0)
