"""Contract for `init_theta --v_init` (the A1-rand arm)."""

import math

import torch
import torch.nn.functional as F

from kvskill.init_theta import _value_init

D_S, R = 256, 32


def _legacy_draws(d_s: int, r: int, d_m: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "cn_a": torch.randn(d_s, d_m, generator=g) / (d_m ** 0.5),
        "cn_b": torch.randn(d_m, d_s, generator=g) / (d_s ** 0.5),
        "cn_k": torch.randn(d_s, r, generator=g),
        "cn_v": torch.zeros(d_s, r),
        "cn_w": torch.zeros(d_m),
    }


def _draws(d_s: int, r: int, d_m: int, seed: int, kind: str,
           fro: float = 0.0) -> dict:
    g = torch.Generator().manual_seed(seed)
    cn_v = _value_init(d_s, r, kind, fro,
                       torch.Generator().manual_seed(seed + 991))
    return {
        "cn_a": torch.randn(d_s, d_m, generator=g) / (d_m ** 0.5),
        "cn_b": torch.randn(d_m, d_s, generator=g) / (d_s ** 0.5),
        "cn_k": torch.randn(d_s, r, generator=g),
        "cn_v": cn_v,
        "cn_w": torch.zeros(d_m),
    }


def test_zero_is_bitwise_identical_to_legacy():
    for seed in (0, 42):
        old = _legacy_draws(D_S, R, 2048, seed)
        new = _draws(D_S, R, 2048, seed, "zero")
        for k in old:
            assert torch.equal(old[k], new[k]), f"{k} drifted at seed {seed}"


def test_rand_changes_only_V():
    for seed in (0, 42):
        z = _draws(D_S, R, 2048, seed, "zero")
        r = _draws(D_S, R, 2048, seed, "rand", 1.1615)
        for k in ("cn_a", "cn_b", "cn_k", "cn_w"):
            assert torch.equal(z[k], r[k]), (
                f"{k} differs between the zero and rand arms -- the experiment "
                f"would no longer isolate the value basis")
        assert not torch.equal(z["cn_v"], r["cn_v"])


def test_rand_is_orthonormal_and_norm_matched():
    for fro in (0.5, 1.1615, 4.0):
        v = _value_init(D_S, R, "rand", fro, torch.Generator().manual_seed(1))
        assert abs(float(v.norm()) - fro) < 1e-5, "Frobenius norm not matched"
        vn = F.normalize(v, dim=0)
        cos = vn.T @ vn
        off = cos[~torch.eye(R, dtype=torch.bool)].abs().max()
        assert float(off) < 1e-5, f"columns not orthogonal (max |cos| {off})"
        sv = torch.linalg.svdvals(v.double())
        p = sv.pow(2) / sv.pow(2).sum()
        reff = math.exp(float(-(p[p > 0] * p[p > 0].log()).sum()))
        assert abs(reff - R) < 1e-4, f"r_eff(V) = {reff}, expected {R}"


def test_rand_is_deterministic():
    a = _value_init(D_S, R, "rand", 1.0, torch.Generator().manual_seed(5))
    b = _value_init(D_S, R, "rand", 1.0, torch.Generator().manual_seed(5))
    assert torch.equal(a, b)


def test_rand_rejects_missing_scale():
    for bad in (0.0, -1.0):
        try:
            _value_init(D_S, R, "rand", bad, torch.Generator().manual_seed(0))
        except ValueError:
            continue
        raise AssertionError(f"--v_init rand accepted fro={bad} silently")


def test_unknown_kind_rejected():
    try:
        _value_init(D_S, R, "orthogonal", 1.0, torch.Generator().manual_seed(0))
    except ValueError:
        return
    raise AssertionError("unknown --v_init silently accepted")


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
    print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    sys.exit(1 if fails else 0)
