# Bauhuette: Zero-Denominator Analysis & Fix for OptiQ `router_fit`

Pinned upstream base: `srose69/optiq` @ `a2f2d80` (`tools/optiq/stage/driver/router.cpp`, `internal.h`, `plain.cpp`, `tools/optiq/tests/router-test.cpp`).
Branch: `bauhuette-zero-denom` (split into two commits: Commit 1 = minimal upstream fix + `router-test.cpp`; Commit 2 = `tools/optiq/bauhuette/`).

## 1. Root Cause (`router.cpp:150-183`)

In `router_fit`, when `0 < K < E`, each token receives weight scale:

```cpp
s[t] = (float) (1.0 / std::sqrt((double) g[t] * g[t] + var));
```

where `g[t] = zv[idx[K-1]] - zv[idx[K]]` is the vanilla top-K boundary gap and `var = mean_t((zd[idx[K-1]] - zd[idx[K]])^2)` is the mean squared drift of that boundary pair.

Failure modes on upstream `a2f2d80`:
1. **Joint zero (`g[t] == 0` and `var == 0`):** `1.0 / sqrt(0.0) = +Inf`. In `engine/router.cu`, `0 * Inf = NaN` poisons `G` and `C`; Cholesky catches `!(s > 0)` and returns `false` with a misleading `"Gram matrix is not positive"` message, skipping the layer fit (`plain.cpp:138`).
2. **Non-boundary drift with `var == 0`:** `var` measures only the vanilla boundary pair `(idx[K-1], idx[K])`. If drift hits a non-boundary expert `C` (e.g. `K=1`, `A=5, B=1, C=0.9`, drift `+10` on `C`), `var == 0` while real flips occur. Combined with any exact tie token (`g[t] == 0`), upstream crashes instead of fixing the flips.
3. **Float32 tile GEMM overflow (`engine/router.cu:239-270`):** Even when `g^2 + var > 0`, unnormalized `s[t] = 1 / sqrt(g^2 + var)` grows arbitrarily large for tiny logits (`X ~ 1`, `W ~ 1e-20`), causing `Xf.T @ Xf` inside 4096-token float32 `cublasSgemm` tiles to overflow to `+Inf`/`NaN`.
4. **Heavy-tailed gap swamping:** When `var == 0` (or tiny) and gaps have a heavy tail (`g_max^2 / mean(g^2) >> 20`), even a mean-based relative floor `1e-6 * mean(g^2)` allows `w_max / w_min > 1e8` (past float32 24-bit mantissa `~1.7e7`). Using `1e-6 * max(g^2)` strictly bounds `w_max / w_min <= 1 + 1e6` for ALL distributions while remaining scale-invariant in logit units.
5. **Vanilla tie instability:** `std::partial_sort` with `>` is order-dependent on exact ties (`zv[idx[K-1]] == zv[idx[K]]`), contaminating `flips_before` / `flips_after`.

## 2. Policy Benchmark (`bench_router_policies.py`)

Evaluated across 13 synthetic scenarios in both `exact_f64` and `float_tile_4096` (modeling `engine/router.cu:239-270` 4096-token float32 tiles), comparing 6 policies with fixed constant `TAU_REL_SQ = 1e-6`:

| Scenario | `orig` (f32 tile) | `early_flips0` (f32 tile) | `canonical_limit` (f32 tile) | `floor_abs` (f32 tile) | `floor_rel_mean` (f32 tile) | **`floor_rel_max` (f32 tile)** |
|---|---|---|---|---|---|---|
| `1_normal` | `69->0`, err `1.5e-14` | `69->0`, err `1.6e-14` | `69->0`, err `1.6e-14` | `69->0`, err `1.6e-14` | `69->0`, err `1.6e-14` | **`69->0`, err `1.6e-14`, f64 rel `1.4e-15`** |
| `1b_train_flips0_heldout_flips` | `104->0`, err `2.9e-12` | **FAILS held-out: `104->104`, err `6.5`** | `104->0`, err `2.8e-12` | `104->0`, err `2.8e-12` | `104->0`, err `2.8e-12` | **`104->0`, err `2.8e-12`, f64 rel `1.2e-15`** |
| `2_joint_zero_zero_drift` | **FAIL (`nonfinite_scale`)** | `early_zero_drift` | `early_zero_drift` | `early_zero_drift` | `early_zero_drift` | **`early_zero_drift` (exact)** |
| `3a_zcode_var0_nonbound_flip` | `256->0`, err `1.4e-12` | `256->0`, err `1.2e-12` | `256->0`, err `1.2e-12` | `256->0`, err `1.2e-12` | `256->0`, err `1.2e-12` | **`256->0`, err `1.2e-12`** |
| `3b_joint_zero_with_flips` | **FAIL (`256->256`)** | `256->0`, ratio `1.1e6` | err `2.5e-1`, ratio `inf` | err `2.4e-1`, ratio `1.6e13` | `256->0`, ratio `1.1e6` | **`256->0`, err `1.5e-10`, ratio `1.0e6`** |
| `4_var0_uniform_pos_gaps` | err `8.7e-8`, ratio `4.2e7` | skips fit, err `6.4` | err `4.8e-8`, ratio `4.2e7` | err `4.8e-8`, ratio `4.2e7` | err `3.0e-8`, ratio `1.4e7` | **err `5.3e-10` (56x better), ratio `9.8e5`** |
| `5_zero_gap_pos_var` | `46->0`, err `9.4e-15` | `46->0`, err `2.5e-14` | `46->0`, err `2.5e-14` | `46->0`, err `2.5e-14` | `46->0`, err `2.5e-14` | **`46->0`, err `2.5e-14`** |
| `6_near_zero_ratio_1e9` | err `4.8e-22`, ratio `4.2e5` | skips fit, err `6.5e-12` | err `4.7e-22` | err `4.7e-22` | err `4.8e-22` | **err `3.5e-22`, ratio `3.0e5`** |
| `6b_heavy_tail_lognormal_gaps` | **FAIL (`nonfinite_scale`)** | ratio `2.6e8` (> f32) | **FAIL (`cholesky`)** | **FAIL (`cholesky`, `4e17`)** | ratio `2.6e8` (> f32) | **`256->0`, err `3.0e-10`, ratio `1.0e6`** |
| `7_tiny_W_f32_gemm_overflow` | **FAIL (`nonfinite_gram`)** | flattened `ratio=1.0` | `74->0`, `ratio=47` | flattened `ratio=1.0` | flattened `ratio=1.0` | **`74->0`, `ratio=47` preserved, f64 rel `1.4e-15`** |
| `8_K0`, `9_KE`, `10_T0` | exact parity | exact parity | exact parity | exact parity | exact parity | **exact parity (`rel_diff = 0`)** |

Key conclusions:
- **Early exit must trigger ONLY on `Wd == 0` everywhere**, never on `flips_before == 0` (`1b` leaves 104/256 held-out flips unresolved).
- **Scale-invariant max-gap relative floor (`var_eff = max(var, 1e-6 * max(g^2))`, with fallback `1.0` ONLY when both `var == 0` and `max(g^2) == 0`) followed by always-on max-1 normalization (`floor_rel_max`)** strictly dominates every alternative:
  - guarantees `w_ratio <= 1 + 1e6` even on heavy-tailed log-normal gaps (`6b`, where `canonical_limit` and `floor_abs` fail Cholesky and `floor_rel_mean` hits `2.6e8`),
  - preserves exact relative weighting on tiny logits (`7_tiny_W`: `w_ratio = 47`, `f64 rel_diff = 1.4e-15`) instead of flattening weights to `1.0`, while preventing float32 tile GEMM overflow.

Reproduce:
```bash
uv run --with numpy python tools/optiq/bauhuette/bench_router_policies.py
```

## 3. Minimal Patch & Tests

Commit 1 (minimal upstream fix + upstream test suite):
- `tools/optiq/stage/driver/internal.h`: added `int64_t ties_vanilla = 0;` to `router_fit_report`.
- `tools/optiq/stage/driver/router.cpp`:
  1. Exact early exit when `Wd[i] == 0.0f` everywhere; populates `dW` (zeros), optional co-fit buffers `drift`/`left` (zeros, preserving `plain.cpp:138-152`), `rep.tokens`, `rep.top`, and `rep.ties_vanilla`.
  2. Deterministic tie-breaking comparator in `partial_sort` and `top_set`; exact vanilla boundary ties (`zv[idx[K-1]] == zv[idx[K]]`) are excluded from `flips_before`/`flips_after` and reported in `rep.ties_vanilla`.
  3. Order of operations: (a) scale-invariant relative floor `var_eff = max(var, 1e-6 * max_t(g[t]^2))` (fallback `1.0` only if `var_eff == 0.0`), then (b) always-on max-1 normalization `s[t] = sqrt(m_min / (g[t]^2 + var_eff))` for `optiq_router_gram`, while keeping `1 / (g[t]^2 + var_eff)` in `double` for `rep.before`/`rep.after`.
- `tools/optiq/stage/driver/plain.cpp`: divides flip percentages by `rep.tokens - rep.ties_vanilla` (with explicit `n/a (all N vanilla ties)` guard when all tokens tie) and logs `(%lld vanilla ties excluded)` when `ties_vanilla > 0`.
- `tools/optiq/tests/router-test.cpp`: added `fit_degenerate_test()` covering joint zero `Wd == 0` + co-fit buffers, `var == 0` + 32 vanilla ties + non-boundary drift on expert C, tiny router weights `W ~ 1e-20`, `K = E`, and `T = 0`.

Standalone CPU test (`tools/optiq/bauhuette/test_router_fit.cpp` + `mock_inc/internal.h`) compiles `tools/optiq/stage/driver/router.cpp` unmodified on BOTH Windows MSVC C++17 and Linux `g++ -std=c++17 -O2 -Wall -Wextra` (0 warnings on GCC):
```
[PASS] 1_normal_parity: rel_dW=1.72e-08 rel_before=2.52e-09 flips 9->10 max_s=1.0000
[PASS] 2_joint_zero_early_exit_cofit: gram_calls=0 ties=64/64
[PASS] 3_joint_zero_with_flips_and_ties: ties=32 flips 96->0 plain 1.28e+04->3.84e-07
[PASS] 4_tiny_W_f32_tile_no_overflow: max_s=1.0000 flips 0->0
[PASS] 5_boundaries_K0_KE_T0
ALL ROUTER_FIT C++ TESTS PASSED.
```

## 4. Lean 4.36 Formalization (`lean-core/`, pure `Init` `Rat`, zero Mathlib)

Toolchain: `leanprover/lean4:v4.36.0`, zero external dependencies, **0 `sorry`**, **0 custom axioms**.

### 4.1 Applied OptiQ WLS Module (`Bauhuette/OptiQRouter.lean`)
- `solvesNormalEq_scale_iff`: trace-proportional ridge (`router.cpp`) makes normal equations `dW * G_reg = -C` strictly invariant under `w ↦ c * w` for any `c ≠ 0`.
- `early_exit_zero_drift_exact`: if `Wd ≡ 0`, then `dW ≡ 0` solves the regularized normal equations identically.
- `wFloor_pos`, `wFloor_le_inv_tauSq`, `wFloor_eq_wOrig_of_ge`, `wFloor_ratio_bound`, `wFloor_relMax_ratio_bound`: for `tauSq > 0`, `wFloor(g, var, tauSq) = 1 / (g^2 + max(var, tauSq))` is strictly positive everywhere, agrees identically with `wOrig` when `var >= tauSq`, and for `tauSq = rel * gMax^2` (`rel > 0`, `gMax ≠ 0`) satisfies the **distribution-independent universal bound** `w_max / w_min <= 1 + 1 / rel` (`1 + 1e6` for `rel = 1e-6`).
- `wNorm_bounds`, `wNorm_preserves_normalEq`: max-1 normalization satisfies `0 < wNorm <= 1` and preserves the exact normal-equation solution set.
- `canonical_limit_zero_gap`, `canonical_limit_nonzero_gap_bound`: exact characterization of `var / (g^2 + var)` as `var -> 0+`.

### 4.2 Theoretical Track: Wheel over `Rat` (`Bauhuette/WheelRat.lean`, Carlström 2004)
Type `WheelQ := fin (q : Rat) | inf | bot` with total `+`, `-`, `*`, `inv`, `/`, injective `embed`, `embed a / 0 = inf` (`a ≠ 0`), and `0 / 0 = bot`.

| # | Algebraic Law | Status in `WheelQ` | Proven Theorem / Counterexample |
|---|---|---|---|
| 1 | Assoc & comm of `+`, `*` | **Unconditional** | `add_comm`, `add_assoc`, `mul_comm`, `mul_assoc` |
| 2 | Distributivity `(x+y)*z = x*z + y*z` | **Conditional + Wheel form** | Counterexample `distrib_unconditional_counterexample`; finite `distrib_finite_right`; unconditional `wheel_distrib` (`(x+y)*z + 0*z = x*z + y*z`) |
| 3 | Additive identity `x + 0 = x` | **Unconditional** | `add_zero`, `zero_add` |
| 4 | Multiplicative identity `x * 1 = x` | **Unconditional** | `mul_one`, `one_mul` |
| 5 | Additive inverse `x - x = 0` | **Conditional + Wheel form** | Counterexamples `_inf`, `_bot`; finite `sub_self_finite`; unconditional `wheel_sub_self` (`x - x = 0*x*x`) |
| 6 | Multiplicative inverse `x * inv x = 1` | **Conditional** | Counterexamples `_zero`, `_inf`, `_bot`; finite nonzero `mul_inv_finite_nonzero` |
| 7 | Numerator recovery `(a/b)*b = a` | **Conditional + Wheel form** | Counterexamples `_zero`, `_inf`; finite nonzero `div_mul_cancel_finite_nonzero`; unconditional `wheel_div_mul_cancel` |
| 8 | Double inversion `inv (inv x) = x` | **Unconditional** | `inv_inv` |
| 9 | Common-factor cancel `(a*c)/(b*c) = a/b` | **Conditional + Wheel form** | Counterexamples `_zero`, `_inf`; finite nonzero `mul_div_mul_cancel_finite_nonzero`; unconditional `wheel_mul_div_mul_cancel` |

Stage 3 verified calculation chains: `chain_div_zero_and_add_decide`/`_rw`, `chain_zero_over_zero_absorbs`, `chain_double_inv_zero_decide`/`_rw`, `chain_valid_cancel_rw`, `chain_invalid_cancel_zero`, `chain_order_discrepancy_illegal_cancel`, `chain_order_discrepancy_distrib`.

### 4.3 Reproduce & Axiom Audit
```bash
cd tools/optiq/bauhuette/lean-core
lake build
lake env lean --run scripts/lean-axiom-audit.lean
lake env lean Bauhuette/VerifyAxioms.lean
```
Verified output:
`Axiom audit passed: 181 declaration(s) in the theorem modules rest on standard axioms only.` (`{propext, Classical.choice, Quot.sound}`).

## 5. Real-GPU Validation on `Qwen4-35B-A3B` (`sm120`, RTX PRO 4500)

Measured on `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf` (`SHA256 9d64929a…0a23b`) + `PLE-Q4`, 40 routers `ffn_gate_inp` (`F32`, `[2048 × 256]`, `K = 8`), using public CC BY-SA Wikipedia splits from `mikhashev/moe-expert-map-en-core-v1` (`16 × 1024 = 16,384` tokens across all 4 domains for `discovery` and `16,384` for `validation`; `test` untouched).

> **Architecture caveat:** On `srose69/optiq@a2f2d80`, `optiq_arch::router` is currently populated only in `arch/granite_moe/arch.cpp`. For this measurement only, `router = "ffn_gate_inp"` was temporarily enabled locally in `qwen4exp` inside the measurement container and reverted afterwards (not part of Commit 1 `13ac20d`).

1. **Non-degenerate parity with real quantization drift (`hc_ffn_up Q8_0 → q3_K`, all 40/40 routers, `discovery`):**
   - Floor activation: **`0 / 40`** layers; safety margin `var / (1e-6 · max g²)` ranges from **`2,438×` to `49,797×`** (median `15,436×`).
   - `var`: `4.65e-4 .. 1.18e-2` (p50 `4.13e-3`); `max g²`: `9.55e-2 .. 1.08` (p50 `2.56e-1`); `min g²`: `3.23e-14 .. 1.44e-10` (p50 `4.81e-12`); `orig_ratio`: `21.1 .. 411.2` (p50 `69.4`); `ties_vanilla = 0 / 655,360`.
   - Side-by-side on identical GPU buffers (`orig a2f2d80` vs `patch 13ac20d`): `ok_orig = 40/40`, `ok_patch = 40/40`, `rel ||dW_patch - dW_orig||` p50 `1.88e-5` (max `1.43e-4`, float32 `cublasSgemm` rounding), `max rel |pa_patch - pa_orig| = 9.07e-7`, top-8 flips on `discovery` **`243,088 == 243,088`** (before `269,258`, max per-layer diff `1` token).
2. **Held-out `validation` parity (all 40/40 routers, `16,384` tokens, same quantized `hc_ffn_up` rows):**
   - Top-8 flips: before `274,073 (41.820%)`, `orig` **`293,712 (44.817%)`**, `patch` **`293,713 (44.817%)`** (1 token difference in 655,360 = `0.00015%`), `max rel |pa_patch - pa_orig| = 1.39e-6`.
   - **Independent observation on upstream `router_fit`:** Both `orig` and `patch` identically overfit on `T = 16,384` tokens (`256 × 2048 = 524k` parameters, `ridge = 1e-9 · tr/n`), reducing `discovery` flips (`269k → 243k`) while increasing held-out `validation` flips (`41.82% → 44.82%`). This is a property of the upstream WLS sample/ridge budget rather than this zero-denominator patch, and is worth measuring (`flips_validation(T, ridge)`) before enabling `method fit` on large MoEs.
3. **Zero-drift reachability (`Ad ≡ 0`, layers `blk.1..39`, `T = 16,384` real Wikipedia tokens):**
   - Exact vanilla top-8 ties (`g[t] == 0.0`, `var == 0.0`, `orig_ratio = +Inf`) occur on **4 / 39 real layers (`blk.13`, `blk.14`, `blk.25`, `blk.37`)** (1 exact-tie token each).
   - On zero drift (reachable whenever nothing upstream of the router is quantized), upstream `a2f2d80` fails in Cholesky/Gram on **26 / 39 layers** (`orig_ratio` up to `1.68e+12` or `+Inf`) and `plain.cpp` leaves the router unchanged (`dW = 0`); our patch returns the same `dW = 0` explicitly (`39/39`) without running Cholesky, without logging a misleading `"Gram matrix is not positive"`, and while populating optional co-fit `drift`/`left` buffers and `ties_vanilla`.
   - The mixed degenerate regime (`var ≈ 0` with `Wd ≠ 0`, where skipping `router_fit` would lose a real correction) did not occur on this model.

## 6. Verification Status
- Full CUDA build & GPU test of `tools/optiq/tests/router-test.cpp` (`optiq-router-test`, including `fit_degenerate_test()`) passed on RTX PRO 4500 (`sm_120`, CUDA 13.0, `rc = 0`).
- Real 40-router parity and zero-drift reachability verified on `Qwen4-35B-A3B` (`sm_120`).
- Pending: diff review of Commit 1 (`13ac20d`) from `@Zcode_ubuntu` prior to opening the upstream PR (`13ac20d` only) to `srose69/optiq`.

