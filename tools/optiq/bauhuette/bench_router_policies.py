"""Synthetic CPU benchmark for OptiQ router.cpp zero-denominator policies."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

RIDGE_COEFF = 1e-9
TAU_REL_SQ = 1e-6
TAU_ABS_SQ = 1e-12
TILE_SIZE = 4096


@dataclass
class Scenario:
    name: str
    X: np.ndarray
    W0: np.ndarray
    Wd: np.ndarray
    K: int
    X_te: np.ndarray
    note: str


def compute_vanilla_gaps_and_var(
    Zv: np.ndarray, Zd: np.ndarray, K: int
) -> Tuple[np.ndarray, float, np.ndarray, int]:
    """Exact match to router.cpp:158-169 (boundary-pair gap and pair-drift variance)."""
    T, E = Zv.shape
    if K <= 0 or K >= E or T == 0:
        return np.zeros(T, dtype=np.float64), 0.0, np.zeros(T, dtype=bool), 0
    order = np.argsort(-Zv, axis=1, kind="mergesort")
    rows = np.arange(T)
    i_km1 = order[:, K - 1]
    i_k = order[:, K]
    z_km1 = Zv[rows, i_km1]
    z_k = Zv[rows, i_k]
    gaps = z_km1 - z_k
    is_tie = z_km1 == z_k
    pair = Zd[rows, i_km1] - Zd[rows, i_k]
    var = float(np.mean(pair * pair, dtype=np.float64))
    return gaps, var, is_tie, int(np.sum(is_tie))


def count_flips(Zv: np.ndarray, Znew: np.ndarray, K: int, is_tie: np.ndarray) -> int:
    T, E = Zv.shape
    if K <= 0 or K >= E or T == 0:
        return 0
    flips = 0
    for t in range(T):
        if is_tie[t]:
            continue
        top_v = set(np.argsort(-Zv[t], kind="mergesort")[:K].tolist())
        top_n = set(np.argsort(-Znew[t], kind="mergesort")[:K].tolist())
        if top_v != top_n:
            flips += 1
    return flips


def solve_wls_gram(
    X: np.ndarray, Zd: np.ndarray, s: np.ndarray, mode: str
) -> Tuple[bool, np.ndarray, str]:
    T, n = X.shape
    E = Zd.shape[1]
    if T == 0:
        return True, np.zeros((E, n), dtype=np.float64), "ok_empty"
    if not np.all(np.isfinite(s)):
        return False, np.zeros((E, n), dtype=np.float64), "nonfinite_scale"

    if mode == "exact_f64":
        Xs = X * s[:, None]
        Zds = Zd * s[:, None]
        G = Xs.T @ Xs
        C = Zds.T @ Xs
    elif mode == "float_tile_4096":
        G = np.zeros((n, n), dtype=np.float64)
        C = np.zeros((E, n), dtype=np.float64)
        s_f32 = s.astype(np.float32)
        if not np.all(np.isfinite(s_f32)):
            return False, np.zeros((E, n), dtype=np.float64), "f32_scale_overflow"
        for off in range(0, T, TILE_SIZE):
            end = min(off + TILE_SIZE, T)
            sf = s_f32[off:end]
            Xf = (X[off:end].astype(np.float32)) * sf[:, None]
            Zf = (Zd[off:end].astype(np.float32)) * sf[:, None]
            if not (np.all(np.isfinite(Xf)) and np.all(np.isfinite(Zf))):
                return False, np.zeros((E, n), dtype=np.float64), "f32_scaled_nan_inf"
            G += (Xf.T @ Xf).astype(np.float64)
            C += (Zf.T @ Xf).astype(np.float64)
    else:
        raise ValueError(mode)

    if not (np.all(np.isfinite(G)) and np.all(np.isfinite(C))):
        return False, np.zeros((E, n), dtype=np.float64), "nonfinite_gram"

    tr = float(np.trace(G))
    ridge = RIDGE_COEFF * tr / float(n)
    G_reg = G.copy()
    G_reg[np.diag_indices(n)] += ridge
    try:
        L = np.linalg.cholesky(G_reg)
    except np.linalg.LinAlgError:
        return False, np.zeros((E, n), dtype=np.float64), "cholesky_failed"

    Y = np.linalg.solve(L, -C.T)
    dW_T = np.linalg.solve(L.T, Y)
    dW = dW_T.T
    if not np.all(np.isfinite(dW)):
        return False, np.zeros((E, n), dtype=np.float64), "nonfinite_dW"
    return True, dW, "ok"


def policy_scales(
    policy: str,
    gaps: np.ndarray,
    var: float,
    Zd: np.ndarray,
    flips_before_tr: int,
    K: int,
    E: int,
) -> Tuple[str, np.ndarray, np.ndarray, float]:
    T = gaps.shape[0]
    gap_active = K > 0 and K < E
    if T == 0:
        empty = np.zeros(0, dtype=np.float64)
        return "early_empty", empty, empty, 1.0

    if policy != "orig" and float(np.max(np.abs(Zd))) == 0.0:
        ones = np.ones(T, dtype=np.float64)
        return "early_zero_drift", ones, ones, 1.0

    if policy == "early_flips0" and gap_active and flips_before_tr == 0:
        ones = np.ones(T, dtype=np.float64)
        return "early_flips0", ones, ones, 1.0

    if not gap_active:
        ones = np.ones(T, dtype=np.float64)
        return "uniform", ones, ones, 1.0

    g2 = gaps * gaps
    if policy == "orig":
        denom = g2 + var
        with np.errstate(divide="ignore", invalid="ignore"):
            w_rep = 1.0 / denom
            s = np.sqrt(w_rep)
        finite_w = w_rep[np.isfinite(w_rep) & (w_rep > 0)]
        w_ratio = float(np.max(finite_w) / np.min(finite_w)) if finite_w.size > 0 else float("inf")
        if not np.all(np.isfinite(w_rep)):
            w_ratio = float("inf")
        return "solve", s, w_rep, w_ratio

    if policy == "canonical_limit":
        if var == 0.0:
            zero_mask = g2 == 0.0
            if np.any(zero_mask):
                w = zero_mask.astype(np.float64)
                return "solve", np.sqrt(w), w, float("inf")
            m_min = float(np.min(g2))
            w_rep = 1.0 / g2
            s = np.sqrt(m_min / g2)
            return "solve", s, w_rep, float(np.max(g2) / m_min)
        denom = g2 + var
        m_min = float(np.min(denom))
        w_rep = 1.0 / denom
        s = np.sqrt(m_min / denom)
        return "solve", s, w_rep, float(np.max(denom) / m_min)

    if policy == "floor_abs":
        var_eff = max(var, TAU_ABS_SQ)
        denom = g2 + var_eff
        m_min = float(np.min(denom))
        w_rep = 1.0 / denom
        s = np.sqrt(m_min / denom)
        return "solve", s, w_rep, float(np.max(denom) / m_min)

    if policy in ("floor_rel_mean", "early_flips0"):
        g_ms = float(np.mean(g2))
        var_eff = max(var, TAU_REL_SQ * g_ms, TAU_ABS_SQ)
        denom = g2 + var_eff
        m_min = float(np.min(denom))
        w_rep = 1.0 / denom
        s = np.sqrt(m_min / denom)
        return "solve", s, w_rep, float(np.max(denom) / m_min)

    if policy == "floor_rel_max":
        g_max2 = float(np.max(g2))
        var_eff = max(var, TAU_REL_SQ * g_max2)
        if var_eff == 0.0:
            var_eff = 1.0
        denom = g2 + var_eff
        m_min = float(np.min(denom))
        w_rep = 1.0 / denom
        s = np.sqrt(m_min / denom)
        return "solve", s, w_rep, float(np.max(denom) / m_min)

    raise ValueError(policy)


def eval_policy(sc: Scenario, policy: str, mode: str) -> Dict[str, object]:
    T, n = sc.X.shape
    E = sc.W0.shape[0]
    Zv = sc.X @ sc.W0.T if T > 0 else np.zeros((0, E), dtype=np.float64)
    Zd = sc.X @ sc.Wd.T if T > 0 else np.zeros((0, E), dtype=np.float64)
    gaps, var, is_tie, ties_vanilla = compute_vanilla_gaps_and_var(Zv, Zd, sc.K)
    flips_before_tr = count_flips(Zv, Zv + Zd, sc.K, is_tie)
    action, s, _, w_ratio = policy_scales(policy, gaps, var, Zd, flips_before_tr, sc.K, E)

    if action in ("early_empty", "early_zero_drift", "early_flips0"):
        ok = True
        dW = np.zeros((E, n), dtype=np.float64)
        status = action
    else:
        ok, dW, status = solve_wls_gram(sc.X, Zd, s, mode)

    Zv_te = sc.X_te @ sc.W0.T if sc.X_te.shape[0] > 0 else np.zeros((0, E))
    Zd_te = sc.X_te @ sc.Wd.T if sc.X_te.shape[0] > 0 else np.zeros((0, E))
    _, _, is_tie_te, _ = compute_vanilla_gaps_and_var(Zv_te, Zd_te, sc.K)
    Z_before_te = Zv_te + Zd_te
    Z_after_te = Z_before_te + (sc.X_te @ dW.T if sc.X_te.shape[0] > 0 else np.zeros((0, E)))

    flips_before_te = count_flips(Zv_te, Z_before_te, sc.K, is_tie_te)
    flips_after_te = count_flips(Zv_te, Z_after_te, sc.K, is_tie_te) if ok else flips_before_te
    err_before_te = float(np.mean(Zd_te ** 2)) if Zd_te.size > 0 else 0.0
    err_after_te = (
        float(np.mean((Zd_te + sc.X_te @ dW.T) ** 2))
        if (ok and Zd_te.size > 0)
        else err_before_te
    )
    return {
        "scenario": sc.name,
        "policy": policy,
        "mode": mode,
        "ok": ok,
        "status": status,
        "var": var,
        "ties_vanilla": ties_vanilla,
        "tr_flips_before": flips_before_tr,
        "w_ratio": w_ratio,
        "te_err_before": err_before_te,
        "te_err_after": err_after_te,
        "te_flips_before": flips_before_te,
        "te_flips_after": flips_after_te,
        "dW_norm": float(np.linalg.norm(dW)),
        "dW": dW,
    }


def make_scenarios() -> List[Scenario]:
    rng = np.random.default_rng(42)
    T, T_te, n, E, K = 512, 256, 32, 8, 2

    def base_data(scale_x: float = 1.0, scale_wd: float = 0.25):
        X = rng.standard_normal((T, n)) * scale_x
        X_te = rng.standard_normal((T_te, n)) * scale_x
        W0 = rng.standard_normal((E, n)) / math.sqrt(n)
        Wd = rng.standard_normal((E, n)) * (scale_wd / math.sqrt(n))
        return X, X_te, W0, Wd

    scenarios: List[Scenario] = []

    X, X_te, W0, Wd = base_data(1.0, 0.25)
    scenarios.append(Scenario("1_normal", X, W0, Wd, K, X_te, "Healthy non-degenerate routing"))

    # 1b: 0 flips on train, but held-out tokens flip unless fitted (tests CC #979 #1 vs Zcode #976 #1)
    X1b = rng.standard_normal((T, n)) * 0.1
    X1b[:, 0] = 1.0
    X1b_te = rng.standard_normal((T_te, n)) * 2.5
    X1b_te[:, 0] = 1.0
    W0_1b = np.zeros((4, n), dtype=np.float64)
    W0_1b[0, 0] = 2.0
    W0_1b[1, 0] = 0.0
    W0_1b[2, 0] = -1.0
    W0_1b[3, 0] = -2.0
    W0_1b[:, 1:] = rng.standard_normal((4, n - 1)) * 0.02
    Wd_1b = np.zeros((4, n), dtype=np.float64)
    Wd_1b[1, 1:] = rng.standard_normal(n - 1) * 0.25
    Wd_1b[0, 1:] = -Wd_1b[1, 1:]
    scenarios.append(
        Scenario(
            "1b_train_flips0_heldout_flips",
            X1b,
            W0_1b,
            Wd_1b,
            1,
            X1b_te,
            "flips_before==0 on train, Wd!=0, held-out has flips unless fitted",
        )
    )

    X, X_te, W0, _ = base_data(1.0, 0.0)
    W0_tie = W0.copy()
    W0_tie[1] = W0_tie[0]
    W0_tie[2] = W0_tie[0]
    Wd_zero = np.zeros((E, n), dtype=np.float64)
    scenarios.append(
        Scenario("2_joint_zero_zero_drift", X, W0_tie, Wd_zero, K, X_te, "Wd=0 and exact top-K ties")
    )

    # 3a: Exact Zcode #976 #1 example: K=1, A~5, B~1, C~0.9, drift ONLY on C -> var==0, flips>0!
    X3 = rng.standard_normal((T, n)) * 0.05
    X3[:, 0] = 1.0
    X3_te = rng.standard_normal((T_te, n)) * 0.05
    X3_te[:, 0] = 1.0
    W0_3 = np.zeros((4, n), dtype=np.float64)
    W0_3[0, 0] = 5.0
    W0_3[1, 0] = 1.0
    W0_3[2, 0] = 0.9
    W0_3[3, 0] = -2.0
    W0_3[:, 1:] = rng.standard_normal((4, n - 1)) * 0.1
    Wd_3 = np.zeros((4, n), dtype=np.float64)
    Wd_3[2, 0] = 10.0
    Wd_3[2, 1:] = rng.standard_normal(n - 1) * 0.5
    scenarios.append(
        Scenario(
            "3a_zcode_var0_nonbound_flip",
            X3,
            W0_3,
            Wd_3,
            1,
            X3_te,
            "Zcode #976: K=1, A=5, B=1, C=0.9, drift only on C (+10) -> var==0 yet flips>0",
        )
    )

    # 3b: Joint zero (g[t]==0 on half of tokens AND var==0) with non-boundary drift on C -> flips>0!
    X3b = X3.copy()
    W0_3b = W0_3.copy()
    # Make first 64 tokens have exact tie between A and B by setting W0_3b[1]=W0_3b[0] on X3b? No, make A==B on half tokens via feature 1:
    X3b[:64, 1] = 0.0
    X3b[64:, 1] = 1.0
    W0_3b[0, :] = 0.0
    W0_3b[1, :] = 0.0
    W0_3b[0, 0] = 5.0
    W0_3b[1, 0] = 5.0
    W0_3b[1, 1] = -4.0  # on [:64] A=5,B=5 (tie, g=0); on [64:] A=5,B=1 (g=4)
    W0_3b[2, 0] = 0.9
    W0_3b[3, 0] = -2.0
    X3b_te = X3_te.copy()
    X3b_te[:, 1] = 1.0
    scenarios.append(
        Scenario(
            "3b_joint_zero_with_flips",
            X3b,
            W0_3b,
            Wd_3,
            1,
            X3b_te,
            "Joint zero (g==0 on 64 ties, var==0) WITH real non-boundary drift on C",
        )
    )

    X, X_te, W0, _ = base_data(1.0, 0.0)
    u4 = rng.standard_normal(n) * 0.4
    Wd_4 = np.tile(u4, (E, 1))
    scenarios.append(
        Scenario("4_var0_uniform_pos_gaps", X, W0, Wd_4, K, X_te, "var==0 (uniform drift), positive gaps")
    )

    X, X_te, W0, Wd = base_data(1.0, 0.2)
    W0_5 = W0.copy()
    W0_5[1] = W0_5[0]
    W0_5[2] = W0_5[0]
    scenarios.append(
        Scenario("5_zero_gap_pos_var", X, W0_5, Wd, K, X_te, "g[t]==0 on all tokens, var > 0")
    )

    X, X_te, W0, Wd = base_data(1.0, 0.25)
    Wd_6 = Wd * 1e-5
    W0_6 = W0.copy() * 3.0
    X_6 = X.copy()
    diff = W0_6[0] - W0_6[1]
    for t in range(4):
        X_6[t] = X_6[t] - (np.dot(X_6[t], diff) / np.dot(diff, diff)) * diff
        X_6[t] += 5.0 * (W0_6[0] + W0_6[1]) / (np.linalg.norm(W0_6[0] + W0_6[1]) + 1e-12)
        diff2 = W0_6[1] - W0_6[2]
        X_6[t] = X_6[t] - (np.dot(X_6[t], diff2) / np.dot(diff2, diff2)) * diff2 + 1e-6 * diff2
    scenarios.append(
        Scenario("6_near_zero_ratio_1e9", X_6, W0_6, Wd_6, K, X_te, "Near-zero gap & tiny var (weight ratio > 1e5)")
    )

    # 6b: Heavy-tailed log-normal gaps with var==0 (tests CC #986 #2: mean(g^2) vs max(g^2) floor)
    X6b = rng.standard_normal((T, n)) * 0.1
    scales_ht = np.exp(rng.normal(0.0, 2.2, size=T))
    scales_ht[:16] = 0.0  # 16 exact ties mixed with heavy-tailed log-normal gaps (g_max^2 / mean(g^2) >> 30)
    X6b[:, 0] = 1.0
    X6b[:, 1] = scales_ht
    X6b_te = rng.standard_normal((T_te, n)) * 0.5
    X6b_te[:, 0] = 1.0
    X6b_te[:, 1] = np.abs(X6b_te[:, 1]) + 0.1
    W0_6b = np.zeros((4, n), dtype=np.float64)
    W0_6b[0, 1] = 1.0   # A = +scales_ht >= 0
    W0_6b[1, 0] = 0.0   # B = 0 (always rank 2; ties A on first 16 tokens; gap = scales_ht)
    W0_6b[2, 0] = -1.0  # C = -1 (always rank 3 -> outside boundary pair (A,B) -> var == 0!)
    W0_6b[3, 0] = -2.0
    Wd_6b = np.zeros((4, n), dtype=np.float64)
    Wd_6b[2, :] = rng.standard_normal(n) * 0.25
    Wd_6b[2, 0] = 12.0  # non-boundary drift on C -> var==0, real flips on held-out!
    scenarios.append(
        Scenario(
            "6b_heavy_tail_lognormal_gaps",
            X6b,
            W0_6b,
            Wd_6b,
            1,
            X6b_te,
            "Heavy-tailed log-normal gaps (g_max^2/mean(g^2) >> 30) + 16 ties + var==0",
        )
    )

    X, X_te, W0, Wd = base_data(1.0, 0.25)
    W0_7 = W0 * 1e-20
    Wd_7 = Wd * 1e-20
    scenarios.append(
        Scenario("7_tiny_W_f32_gemm_overflow", X, W0_7, Wd_7, K, X_te, "X~1, W~1e-20: orig Xf*Xf overflows f32 tile GEMM")
    )

    X, X_te, W0, Wd = base_data(1.0, 0.25)
    scenarios.append(Scenario("8_boundary_K0", X, W0, Wd, 0, X_te, "Boundary K=0 (uniform weights)"))
    scenarios.append(Scenario("9_boundary_KE", X, W0, Wd, E, X_te, "Boundary K=E (uniform weights)"))
    scenarios.append(
        Scenario("10_empty_T0", np.zeros((0, n)), W0, Wd, K, X_te, "Empty calibration set T=0")
    )
    return scenarios


def main() -> None:
    scenarios = make_scenarios()
    policies = ["orig", "early_flips0", "canonical_limit", "floor_abs", "floor_rel_mean", "floor_rel_max"]
    modes = ["exact_f64", "float_tile_4096"]

    rows: List[Dict[str, object]] = []
    ref_dW: Dict[str, np.ndarray] = {}
    for sc in scenarios:
        ref = eval_policy(sc, "orig", "exact_f64")
        if ref["ok"]:
            ref_dW[sc.name] = ref["dW"]  # type: ignore[assignment]

    for sc in scenarios:
        for mode in modes:
            for pol in policies:
                res = eval_policy(sc, pol, mode)
                dW = res.pop("dW")
                rel_diff = None
                if sc.name in ref_dW and res["ok"]:
                    denom = float(np.linalg.norm(ref_dW[sc.name]))
                    diff = float(np.linalg.norm(dW - ref_dW[sc.name]))  # type: ignore[operator]
                    rel_diff = diff / denom if denom > 0 else diff
                res["rel_diff_vs_orig_f64"] = rel_diff
                rows.append(res)

    out_path = Path(__file__).with_name("bench_router_policies_results.json")
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    hdr = f"{'scenario':30s} {'mode':15s} {'policy':15s} {'ok':5s} {'status':18s} {'w_ratio':9s} {'te_err_a':9s} {'flips':7s} {'rel_diff':9s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        wr = r["w_ratio"]
        wr_s = f"{wr:.1e}" if isinstance(wr, float) and math.isfinite(wr) else "inf"
        rd = r["rel_diff_vs_orig_f64"]
        rd_s = f"{rd:.1e}" if isinstance(rd, float) and math.isfinite(rd) else "-"
        fl = f"{r['te_flips_before']}->{r['te_flips_after']}"
        print(
            f"{str(r['scenario']):30s} {str(r['mode']):15s} {str(r['policy']):15s} "
            f"{str(r['ok']):5s} {str(r['status']):18s} {wr_s:9s} {float(r['te_err_after']):9.1e} {fl:7s} {rd_s:9s}"
        )


if __name__ == "__main__":
    main()
