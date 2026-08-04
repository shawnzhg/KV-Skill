"""kvskill.vllm_inject — out-of-tree vLLM KV connector for the KV-skill carrier."""

import os


def publish_op_payload_env(meta: dict) -> None:
    os.environ["KVSKILL_SLOT_R"] = str(int(meta.get("op_slot_r", "0") or 0))
    per_qhead = int(meta.get("op_per_qhead", "0") or 0)
    os.environ["KVSKILL_OP_PER_QHEAD"] = str(per_qhead)

    suffix = "".join(s for s, on in (("-opqh", per_qhead),
                                     ("-gdn", meta.get("op_gdn") == "1")) if on)
    if suffix:
        root = (os.environ.get("VLLM_CACHE_ROOT")
                or os.path.expanduser("~/.cache/vllm")).rstrip("/")
        if not root.endswith(suffix):
            os.environ["VLLM_CACHE_ROOT"] = root + suffix
        print(f"[vllm_inject] branch-shape payload (per_qhead={per_qhead} G="
              f"{meta.get('op_group')}, gdn={meta.get('op_gdn')}): "
              f"VLLM_CACHE_ROOT={os.environ['VLLM_CACHE_ROOT']}", flush=True)
