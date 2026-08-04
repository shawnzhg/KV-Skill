"""HTTP client that drives one or more external kvskill op_server rollout."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path


class VllmRolloutClient:
    def __init__(self, url: str, out_dir: str | Path):
        self.urls = [u.strip().rstrip("/") for u in str(url).split(",") if u.strip()]
        self.out = Path(out_dir)
        self.art_dir = self.out / "artifact-live"
        self.payload = self.out / "theta_payload_live.safetensors"

    @property
    def base_url(self) -> str:
        return ",".join(f"{u}/v1" for u in self.urls)

    def _post(self, url: str, path: str, payload: dict, timeout: float = 600.0) -> dict:
        req = urllib.request.Request(
            url + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def wait_healthy(self, timeout_s: float = 900.0):
        for u in self.urls:
            t0 = time.time()
            while True:
                try:
                    with urllib.request.urlopen(u + "/health", timeout=10) as r:
                        json.loads(r.read().decode("utf-8"))
                    break
                except Exception:
                    if time.time() - t0 > timeout_s:
                        raise RuntimeError(
                            f"op_server at {u} not healthy after {timeout_s}s")
                    time.sleep(5)

    def sync(self, theta) -> int:
        art = theta.to_artifact(stage="rl-live")
        art.save(str(self.art_dir))
        if art.is_kvskill:

            from kvskill.export import export_from_theta
            export_from_theta(theta, str(self.payload))
        else:
            from kvskill.vllm_inject.export_theta import export_operator_payload
            export_operator_payload(str(self.art_dir), str(self.payload))
        version = -1
        for u in self.urls:
            r = self._post(u, "/reload", {"path": str(self.payload)})
            if not r.get("ok"):
                raise RuntimeError(f"op_server {u} /reload failed: {r}")
            version = int(r.get("version", -1))
        return version
