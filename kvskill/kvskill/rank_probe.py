"""Gauge-invariant functional-rank probe for the KV-Skill carrier."""

from __future__ import annotations

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors.torch import safe_open

_EPS = 1e-12


def spectrum(mat: torch.Tensor) -> torch.Tensor:
    if isinstance(mat, tuple):
        left, right = mat[0].double(), mat[1].double()
        if float(left.abs().max()) == 0.0 or float(right.abs().max()) == 0.0:
            return torch.zeros(0, dtype=torch.float64)
        _, r = torch.linalg.qr(left, mode="reduced")
        sv = torch.linalg.svdvals(r @ right)

        dust = float(left.norm()) * float(right.norm()) * 1e-12
        return sv[sv > dust]
    mat = mat.double()
    if mat.numel() == 0 or float(mat.abs().max()) == 0.0:
        return torch.zeros(0, dtype=torch.float64)
    return torch.linalg.svdvals(mat)


def entropy_effective_rank(sv: torch.Tensor) -> tuple[float, list[float]]:
    if sv.numel() == 0:
        return 0.0, []
    energy = sv.pow(2)
    p = energy / energy.sum().clamp_min(_EPS)
    p = p[p > 0]
    h = float(-(p * p.log()).sum())
    return math.exp(h), [float(x) for x in p]


def participation_ratio(sv: torch.Tensor) -> float:
    if sv.numel() == 0:
        return 0.0
    e = sv.pow(2)
    return float(e.sum().pow(2) / e.pow(2).sum().clamp_min(_EPS))


def energy_rank(spectrum: list[float], frac: float) -> int:
    tot, k = 0.0, 0
    for p in spectrum:
        tot += p
        k += 1
        if tot >= frac:
            break
    return k


_KEYS = ("cn_a", "cn_b", "cn_k", "cn_v", "cn_w", "cn_bl")


def load_theta(path: str) -> dict:
    st = path if path.endswith(".safetensors") else os.path.join(
        path, "tensors.safetensors")
    if not os.path.exists(st):
        raise FileNotFoundError(f"no KV-Skill tensors at {st}")
    out = {}
    with safe_open(st, "pt") as f:
        keys = set(f.keys())
        missing = [k for k in _KEYS if k not in keys]
        if missing:
            raise KeyError(
                f"{st} is not a KV-Skill artifact (missing {missing}); "
                f"this probe only applies to the KV-Skill carrier")
        for k in _KEYS:
            out[k] = f.get_tensor(k).float()
    meta_p = os.path.join(os.path.dirname(st), "meta.json")
    out["_meta"] = json.load(open(meta_p)) if os.path.exists(meta_p) else {}

    if out["cn_v"].dim() != 2:
        raise NotImplementedError(
            f"{st}: cn_v is {tuple(out['cn_v'].shape)} (meta.cn_v_per_depth). "
            f"rank_probe reports ONE composite map and has no per-depth mode yet; "
            f"probe a shared-V artifact, or add the per-depth loop before using "
            f"this on S2 arms.")
    return out


def composite_map(th: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return th["cn_b"], skill_space_map(th)


def composite_dense(th: dict) -> torch.Tensor:
    left, right = composite_map(th)
    return left @ right


def skill_space_map(th: dict) -> torch.Tensor:
    khat = F.normalize(th["cn_k"], dim=0)
    return (th["cn_v"] @ khat.T) @ th["cn_a"]


def addressing_map(th: dict) -> torch.Tensor:
    return F.normalize(th["cn_k"], dim=0).T @ th["cn_a"]


def parameter_probe(before: dict, after: dict) -> dict:
    res: dict = {}

    la, ra = composite_map(after)
    lb, rb = composite_map(before)
    sv_dm = spectrum((torch.cat([la, lb], dim=1),
                      torch.cat([ra, -rb], dim=0)))
    r, spec = entropy_effective_rank(sv_dm)
    res["r_eff_dM"] = r
    res["pr_dM"] = participation_ratio(sv_dm)
    res["k90_dM"] = energy_rank(spec, 0.90)
    res["k99_dM"] = energy_rank(spec, 0.99)
    res["top8_energy_dM"] = spec[:8]

    ds_mat = skill_space_map(after) - skill_space_map(before)
    res["r_eff_dMs"], _ = entropy_effective_rank(spectrum(ds_mat))

    dv = after["cn_v"] - before["cn_v"]
    sv_dv = spectrum(dv)
    res["r_eff_dV"], _ = entropy_effective_rank(sv_dv)
    res["pr_dV"] = participation_ratio(sv_dv)


    for tag, th in (("before", before), ("after", after)):
        v, k = th["cn_v"], th["cn_k"]
        sv_v = spectrum(v)
        res[f"r_eff_V_{tag}"], v_spec = entropy_effective_rank(sv_v)
        res[f"v_top1_energy_{tag}"] = v_spec[0] if v_spec else 0.0
        res[f"r_eff_K_{tag}"], _ = entropy_effective_rank(spectrum(k))
        res[f"r_eff_B_{tag}"], _ = entropy_effective_rank(spectrum(th["cn_b"]))
        if float(v.abs().max()) > 0:
            vn = F.normalize(v, dim=0)
            cos = (vn.T @ vn)
            off = cos[~torch.eye(cos.shape[0], dtype=torch.bool)]
            res[f"v_collinearity_{tag}"] = float(off.abs().mean())
        else:
            res[f"v_collinearity_{tag}"] = 0.0


    col = dv.norm(dim=0)
    tot = float(col.pow(2).sum())
    res["slots_moved_1pct"] = int(
        (col.pow(2) / max(tot, _EPS) > 0.01).sum()) if tot > 0 else 0
    res["slot_energy_top8"] = [
        float(x) for x in (col.pow(2) / max(tot, _EPS)).sort(descending=True).values[:8]]


    for tag, th in (("before", before), ("after", after)):
        res[f"r_eff_M_{tag}"], _ = entropy_effective_rank(
            spectrum(composite_map(th)))
        res[f"r_eff_addr_{tag}"], _ = entropy_effective_rank(
            spectrum(addressing_map(th)))


    n_before = float(composite_dense(before).norm())
    res["rel_dM_fro"] = float(
        (composite_dense(after) - composite_dense(before)).norm() / n_before
    ) if n_before > 0 else float("inf")
    res["dbl_max"] = float((after["cn_bl"] - before["cn_bl"]).abs().max())
    res["dw_rel"] = float(
        (after["cn_w"] - before["cn_w"]).norm() /
        before["cn_w"].norm().clamp_min(_EPS))
    return res


def functional_probe(before: dict, after: dict, hidden: torch.Tensor,
                     depth_index: torch.Tensor | None = None) -> dict:
    n = hidden.shape[0]
    idx = torch.zeros(n, dtype=torch.long) if depth_index is None else depth_index

    def apply(th: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = hidden.float()
        rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        q = F.normalize(rms @ th["cn_a"].T, dim=-1)
        a = q @ F.normalize(th["cn_k"], dim=0)
        rv = a @ th["cn_v"].T
        g = torch.sigmoid(rms @ th["cn_w"] + th["cn_bl"][idx])
        return g.unsqueeze(-1) * (rv @ th["cn_b"].T), a, g

    f_after, a_after, g_after = apply(after)
    f_before, a_before, g_before = apply(before)
    d_mat = f_after - f_before

    res: dict = {"n_probe_states": int(n)}

    sv_d = spectrum(d_mat)
    res["r_eff_D"], spec = entropy_effective_rank(sv_d)
    res["pr_D"] = participation_ratio(sv_d)
    res["k90_D"] = energy_rank(spec, 0.90)
    res["k99_D"] = energy_rank(spec, 0.99)


    for tag, aa in (("before", a_before), ("after", a_after)):
        centered = aa - aa.mean(0, keepdim=True)
        res[f"r_eff_actcov_{tag}"], _ = entropy_effective_rank(spectrum(centered))
        res[f"gate_mean_{tag}"] = float(
            (g_before if tag == "before" else g_after).mean())
    res["delta_rel_norm"] = float(
        d_mat.norm() / f_before.norm().clamp_min(_EPS)) if float(
            f_before.norm()) > 0 else float("inf")
    return res


def run_single(art_p: str) -> dict:
    th = load_theta(art_p)
    r = int(th["cn_k"].shape[1])
    out = {
        "artifact": art_p,
        "base_model": th["_meta"].get("base_model"),
        "d_s": int(th["cn_k"].shape[0]),
        "r": r,
        "rl_step": th["_meta"].get("rl_step"),
        "stage": th["_meta"].get("stage"),
    }
    out["r_eff_M"], spec = entropy_effective_rank(spectrum(composite_map(th)))
    out["k90_M"] = energy_rank(spec, 0.90)
    out["r_eff_addr"], _ = entropy_effective_rank(spectrum(addressing_map(th)))
    out["r_eff_K"], _ = entropy_effective_rank(spectrum(th["cn_k"]))
    out["r_eff_B"], _ = entropy_effective_rank(spectrum(th["cn_b"]))
    sv_v = spectrum(th["cn_v"])
    out["r_eff_V"], v_spec = entropy_effective_rank(sv_v)
    out["v_top1_energy"] = v_spec[0] if v_spec else 0.0
    v = th["cn_v"]
    if float(v.abs().max()) > 0:
        vn = F.normalize(v, dim=0)
        cos = vn.T @ vn
        out["v_collinearity"] = float(
            cos[~torch.eye(r, dtype=torch.bool)].abs().mean())
    else:
        out["v_collinearity"] = 0.0
    out["gate_bias"] = [float(x) for x in th["cn_bl"]]
    out["w_norm"] = float(th["cn_w"].norm())
    return out


def run_pair(before_p: str, after_p: str, hidden_p: str | None = None) -> dict:
    before, after = load_theta(before_p), load_theta(after_p)
    for k in ("cn_a", "cn_b", "cn_k", "cn_v"):
        if before[k].shape != after[k].shape:
            raise ValueError(
                f"shape mismatch on {k}: {tuple(before[k].shape)} vs "
                f"{tuple(after[k].shape)} -- the two artifacts are not the "
                f"same carrier configuration")
    out = {
        "before": before_p,
        "after": after_p,
        "base_model": after["_meta"].get("base_model"),
        "d_s": int(after["cn_k"].shape[0]),
        "r": int(after["cn_k"].shape[1]),
        "rl_step": after["_meta"].get("rl_step"),
    }
    out.update(parameter_probe(before, after))
    if hidden_p:
        blob = torch.load(hidden_p, map_location="cpu")
        h = blob["hidden"] if isinstance(blob, dict) else blob
        di = blob.get("depth_index") if isinstance(blob, dict) else None
        out.update(functional_probe(before, after, h, di))
    return out


def _fmt(res: dict) -> str:
    lines = [
        f"  gauge-invariant  r_eff(dM)      = {res['r_eff_dM']:.2f}   "
        f"(PR {res['pr_dM']:.2f}, k90={res['k90_dM']}, k99={res['k99_dM']})",
        f"  skill-space      r_eff(dM_s)    = {res['r_eff_dMs']:.2f}",
        f"  raw (gauged)     r_eff(dV)      = {res['r_eff_dV']:.2f}   "
        f"(PR {res['pr_dV']:.2f})  <- the participation ratio to watch",
        f"  slots moved (>1% energy)        = {res['slots_moved_1pct']} / {res['r']}",
        f"  static  r_eff(M) before/after   = "
        f"{res['r_eff_M_before']:.2f} / {res['r_eff_M_after']:.2f}",
        f"  addressing r_eff(Khat^T A)      = "
        f"{res['r_eff_addr_before']:.2f} / {res['r_eff_addr_after']:.2f}  (cap {res['r']})",
        f"  WHERE THE COLLAPSE LIVES  (before -> after)",
        f"    r_eff(K)  keys                = "
        f"{res['r_eff_K_before']:.2f} -> {res['r_eff_K_after']:.2f}   (cap {res['r']})",
        f"    r_eff(V)  values              = "
        f"{res['r_eff_V_before']:.2f} -> {res['r_eff_V_after']:.2f}   (cap {res['r']})",
        f"    r_eff(B)  write-out           = "
        f"{res['r_eff_B_before']:.1f} -> {res['r_eff_B_after']:.1f}",
        f"    mean |cos| between v_j        = "
        f"{res['v_collinearity_before']:.3f} -> {res['v_collinearity_after']:.3f}"
        f"   (1.0 = all slots write one direction)",
        f"    top-1 share of V energy       = "
        f"{res['v_top1_energy_before']:.3f} -> {res['v_top1_energy_after']:.3f}",
        f"  update size ||dM||/||M|| = {res['rel_dM_fro']:.4f}",
    ]
    if "r_eff_D" in res:
        lines += [
            f"  functional (real h, N={res['n_probe_states']})  r_eff(D) = "
            f"{res['r_eff_D']:.2f}  (k90={res['k90_D']}, k99={res['k99_D']})",
            f"  activation cov r_eff before/after = "
            f"{res['r_eff_actcov_before']:.2f} / {res['r_eff_actcov_after']:.2f}",
            f"  gate mean before/after            = "
            f"{res['gate_mean_before']:.3f} / {res['gate_mean_after']:.3f}",
        ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before")
    ap.add_argument("--after")
    ap.add_argument("--pairs", help="file of 'label<TAB>before<TAB>after' lines")
    ap.add_argument("--single", nargs="+", metavar="LABEL=PATH",
                    help="static diagnostics for one or more artifacts "
                         "(no before/after pair needed)")
    ap.add_argument("--hidden", help="cached no-skill residual states (.pt)")
    ap.add_argument("--json", help="write all results here")
    args = ap.parse_args()

    if args.single:
        allres = {}
        print(f"{'run':34s} {'r_eff(M)':>9s} {'k90':>4s} {'r_eff(V)':>9s} "
              f"{'|cos|':>7s} {'r_eff(K)':>9s} {'addr':>7s} {'step':>5s}")
        for spec_s in args.single:
            label, _, path = spec_s.partition("=")
            if not path:
                label, path = os.path.basename(spec_s.rstrip("/")), spec_s
            try:
                res = run_single(path)
            except Exception as e:
                print(f"{label:34s}  SKIP: {type(e).__name__}: {e}")
                continue
            allres[label] = res
            print(f"{label:34s} {res['r_eff_M']:9.2f} {res['k90_M']:4d} "
                  f"{res['r_eff_V']:9.2f} {res['v_collinearity']:7.3f} "
                  f"{res['r_eff_K']:9.2f} {res['r_eff_addr']:7.2f} "
                  f"{str(res['rl_step']):>5s}")
        if args.json:
            json.dump(allres, open(args.json, "w"), indent=2)
            print(f"wrote {args.json}")
        return

    jobs = []
    if args.pairs:
        for ln in open(args.pairs):
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split("\t") if "\t" in ln else ln.split()
            jobs.append((parts[0], parts[1], parts[2]))
    else:
        if not (args.before and args.after):
            ap.error("need --before/--after or --pairs")
        jobs.append(("pair", args.before, args.after))

    allres = {}
    for label, b, a in jobs:
        try:
            res = run_pair(b, a, args.hidden)
        except Exception as e:
            print(f"[{label}] SKIP: {type(e).__name__}: {e}")
            continue
        allres[label] = res
        print(f"[{label}]  step={res['rl_step']}")
        print(_fmt(res))
        print()
    if args.json:
        json.dump(allres, open(args.json, "w"), indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
