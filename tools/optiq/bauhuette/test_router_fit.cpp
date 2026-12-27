/* Standalone CPU test compiling tools/optiq/stage/driver/router.cpp directly.
 * Tests normal parity vs upstream formula, Wd==0 early exit + co-fit drift/left contract,
 * var==0 non-boundary flips, joint-zero with real flips, tiny-W float32 tile GEMM overflow,
 * vanilla top-K tie exclusion, and boundary cases (K=0, K=E, T=0).
 */
#include "internal.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

const arch_info * g_arch = nullptr;
const weight_location * locate_weight(const std::string &) { return nullptr; }
bool load_weight(const std::string &, wtensor &) { return false; }
void dequant(const uint8_t *, int64_t, int, optiq_buffer<float> &, int) {}
int optiq_router_pull(const float *, const uint16_t *, const uint16_t *, int64_t, int,
                      const float *, const float *, int64_t, const uint16_t *, const float *, int,
                      const float *, const float *, const float *, uint16_t *, double *, int) { return 0; }

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (uint16_t) (u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// device == 0: exact float64 Gram; device == 1: float32 4096-token tile GEMM (models engine/router.cu:239-270)
static int g_gram_calls = 0;
static int g_solve_calls = 0;
static float g_max_s_seen = 0.0f;
static float g_min_s_seen = 1e30f;

int optiq_router_logits(const float * A, const uint16_t * A16, int64_t T, int n,
                        const float * W, int E, float * Z, int) {
    for (int64_t t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int j = 0; j < n; ++j) {
                const double x = A ? (double) A[(size_t) t * n + j]
                                   : (double) bf16_to_f32(A16[(size_t) t * n + j]);
                acc += x * (double) W[(size_t) e * n + j];
            }
            Z[(size_t) t * E + e] = (float) acc;
        }
    }
    return 0;
}

int optiq_router_gram(const float * A, const uint16_t * A16, int64_t T, int n,
                      const float * s, const float * Wd, int E, double * G, double * C, int device) {
    ++g_gram_calls;
    std::fill_n(G, (size_t) n * n, 0.0);
    std::fill_n(C, (size_t) E * n, 0.0);
    for (int64_t t = 0; t < T; ++t) {
        if (!std::isfinite(s[t])) return 1;
        if (s[t] > g_max_s_seen) g_max_s_seen = s[t];
        if (s[t] < g_min_s_seen) g_min_s_seen = s[t];
    }
    if (device == 0) {
        for (int64_t t = 0; t < T; ++t) {
            const double st = (double) s[t];
            for (int i = 0; i < n; ++i) {
                const double xi = (A ? (double) A[(size_t) t * n + i]
                                     : (double) bf16_to_f32(A16[(size_t) t * n + i])) * st;
                for (int j = 0; j < n; ++j) {
                    const double xj = (A ? (double) A[(size_t) t * n + j]
                                         : (double) bf16_to_f32(A16[(size_t) t * n + j])) * st;
                    G[(size_t) i * n + j] += xi * xj;
                }
                for (int e = 0; e < E; ++e) {
                    const double ze = (double) Wd[(size_t) t * E + e] * st;
                    C[(size_t) e * n + i] += ze * xi;
                }
            }
        }
    } else {
        const int64_t tile = 4096;
        std::vector<float> Xf((size_t) std::min(T, tile) * n);
        std::vector<float> Zf((size_t) std::min(T, tile) * E);
        for (int64_t off = 0; off < T; off += tile) {
            const int64_t m = std::min(tile, T - off);
            for (int64_t t = 0; t < m; ++t) {
                const float st = s[off + t];
                for (int i = 0; i < n; ++i) {
                    const float x = A ? A[(size_t) (off + t) * n + i]
                                      : bf16_to_f32(A16[(size_t) (off + t) * n + i]);
                    Xf[(size_t) t * n + i] = x * st;
                }
                for (int e = 0; e < E; ++e) {
                    Zf[(size_t) t * E + e] = Wd[(size_t) (off + t) * E + e] * st;
                }
            }
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    float acc = 0.0f;
                    for (int64_t t = 0; t < m; ++t) acc += Xf[(size_t) t * n + i] * Xf[(size_t) t * n + j];
                    if (!std::isfinite(acc)) return 1;
                    G[(size_t) i * n + j] += (double) acc;
                }
                for (int e = 0; e < E; ++e) {
                    float acc = 0.0f;
                    for (int64_t t = 0; t < m; ++t) acc += Zf[(size_t) t * E + e] * Xf[(size_t) t * n + i];
                    if (!std::isfinite(acc)) return 1;
                    C[(size_t) e * n + i] += (double) acc;
                }
            }
        }
    }
    return 0;
}

int optiq_router_solve(const double * G, int n, const double * C, int E, double * dW, int) {
    ++g_solve_calls;
    // Cholesky factorization G = L L^T
    std::vector<double> L((size_t) n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = G[(size_t) i * n + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t) i * n + k] * L[(size_t) j * n + k];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return 1;
                L[(size_t) i * n + j] = std::sqrt(s);
            } else {
                L[(size_t) i * n + j] = s / L[(size_t) j * n + j];
            }
        }
    }
    std::vector<double> y((size_t) n);
    for (int e = 0; e < E; ++e) {
        for (int i = 0; i < n; ++i) {
            double s = C[(size_t) e * n + i];
            for (int k = 0; k < i; ++k) s -= L[(size_t) i * n + k] * y[(size_t) k];
            y[(size_t) i] = s / L[(size_t) i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = y[(size_t) i];
            for (int k = i + 1; k < n; ++k) s -= L[(size_t) k * n + i] * dW[(size_t) e * n + k];
            dW[(size_t) e * n + i] = s / L[(size_t) i * n + i];
        }
    }
    return 0;
}

static bool run_orig_reference(const wtensor & w, const inputs & in, int n, int K,
                               std::vector<float> & dW_ref, double & rep_before_ref) {
    const int E = (int) w.ne1;
    const int64_t T = in.T;
    std::vector<float> Wx((size_t) T * E), Wd((size_t) T * E);
    optiq_router_logits(in.A->data(), nullptr, T, n, w.data.data(), E, Wx.data(), 0);
    optiq_router_logits(nullptr, in.Ad->data(), T, n, w.data.data(), E, Wd.data(), 0);
    std::vector<float> sw((size_t) T, 1.0f);
    if (K > 0 && K < E) {
        std::vector<float> g((size_t) T, 0.0f);
        double var = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            std::vector<double> zv(E);
            std::vector<int> idx(E);
            for (int i = 0; i < E; ++i) { zv[i] = (double) Wx[(size_t) t * E + i] - Wd[(size_t) t * E + i]; idx[i] = i; }
            std::partial_sort(idx.begin(), idx.begin() + K + 1, idx.end(), [&](int a, int b) { return zv[a] > zv[b]; });
            g[t] = (float) (zv[idx[K - 1]] - zv[idx[K]]);
            double p = (double) Wd[(size_t) t * E + idx[K - 1]] - Wd[(size_t) t * E + idx[K]];
            var += p * p;
        }
        var /= (double) T;
        for (int64_t t = 0; t < T; ++t) sw[t] = (float) (1.0 / std::sqrt((double) g[t] * g[t] + var));
    }
    std::vector<double> G((size_t) n * n), C((size_t) E * n), dW0((size_t) E * n);
    if (optiq_router_gram(in.A->data(), nullptr, T, n, sw.data(), Wd.data(), E, G.data(), C.data(), 0)) return false;
    double tr = 0.0;
    for (int i = 0; i < n; ++i) tr += G[(size_t) i * n + i];
    for (int i = 0; i < n; ++i) G[(size_t) i * n + i] += 1e-9 * tr / n;
    for (auto & v : C) v = -v;
    if (optiq_router_solve(G.data(), n, C.data(), E, dW0.data(), 0) != 0) return false;
    dW_ref.resize((size_t) E * n);
    for (size_t i = 0; i < dW_ref.size(); ++i) dW_ref[i] = (float) dW0[i];
    rep_before_ref = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        double st2 = (double) sw[t] * sw[t];
        for (int i = 0; i < E; ++i) rep_before_ref += st2 * (double) Wd[(size_t) t * E + i] * Wd[(size_t) t * E + i];
    }
    return true;
}

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

int main() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Test 1: Non-degenerate parity with upstream router_fit (both dW and rep.before)
    {
        const int64_t T = 128;
        const int n = 16, E = 6, K = 2;
        wtensor w;
        w.name = "blk.0.ffn_gate_inp.weight";
        w.ne0 = n; w.ne1 = E;
        w.data.resize((size_t) E * n);
        for (auto & v : w.data) v = nd(rng) * 0.3f;

        auto A = std::make_shared<optiq_buffer<float>>((size_t) T * n);
        auto Ad = std::make_shared<optiq_buffer<uint16_t>>((size_t) T * n);
        for (size_t i = 0; i < A->size(); ++i) {
            (*A)[i] = nd(rng);
            (*Ad)[i] = f32_to_bf16((*A)[i] * 0.15f + 0.05f * nd(rng));
        }
        inputs in; in.A = A; in.Ad = Ad; in.T = T;

        std::vector<float> dW_ref;
        double rep_before_ref = 0.0;
        check(run_orig_reference(w, in, n, K, dW_ref, rep_before_ref), "ref normal");

        g_max_s_seen = 0.0f;
        optiq_buffer<float> dW, drift, left;
        router_fit_report rep;
        check(router_fit(w, in, n, K, 0, dW, rep, &drift, &left), "patched normal f64");
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < dW.size(); ++i) {
            double diff = (double) dW[i] - dW_ref[i];
            num += diff * diff;
            den += (double) dW_ref[i] * dW_ref[i];
        }
        const double rel_dw = std::sqrt(num / std::max(den, 1e-30));
        const double rel_eb = std::fabs(rep.before - rep_before_ref) / std::max(rep_before_ref, 1e-30);
        check(rel_dw < 1e-5, "normal dW parity vs upstream");
        check(rel_eb < 1e-5, "normal rep.before parity vs upstream");
        check(g_max_s_seen <= 1.00001f && g_max_s_seen >= 0.9999f, "max-1 normalization active");
        check(drift.size() == (size_t) T * E && left.size() == (size_t) T * E, "normal co-fit buffers populated");
        check(rep.ties_vanilla == 0, "normal no ties");
        std::printf("[PASS] 1_normal_parity: rel_dW=%.2e rel_before=%.2e flips %lld->%lld max_s=%.4f\n",
                    rel_dw, rel_eb, (long long) rep.flips_before, (long long) rep.flips_after, g_max_s_seen);
    }

    // Test 2: Joint zero (g==0, var==0, Wd==0) -> exact early exit + co-fit drift/left contract
    {
        const int64_t T = 64;
        const int n = 8, E = 4, K = 2;
        wtensor w; w.name = "blk.1.ffn_gate_inp.weight"; w.ne0 = n; w.ne1 = E;
        w.data.resize((size_t) E * n);
        for (int j = 0; j < n; ++j) {
            float v = nd(rng);
            for (int e = 0; e < E; ++e) w.data[(size_t) e * n + j] = v; // exact tie across all experts!
        }
        auto A = std::make_shared<optiq_buffer<float>>((size_t) T * n);
        auto Ad = std::make_shared<optiq_buffer<uint16_t>>((size_t) T * n, 0); // zero drift
        for (auto & v : *A) v = nd(rng);
        inputs in; in.A = A; in.Ad = Ad; in.T = T;

        g_gram_calls = 0; g_solve_calls = 0;
        optiq_buffer<float> dW, drift, left;
        router_fit_report rep;
        check(router_fit(w, in, n, K, 1, dW, rep, &drift, &left), "joint zero Wd==0 returns true");
        check(g_gram_calls == 0 && g_solve_calls == 0, "early exit skipped gram & solve");
        check(dW.size() == (size_t) E * n, "early exit dW sized");
        check(drift.size() == (size_t) T * E && left.size() == (size_t) T * E, "early exit co-fit drift/left sized");
        for (float v : dW) check(v == 0.0f, "early exit dW==0");
        for (float v : drift) check(v == 0.0f, "early exit drift==0");
        for (float v : left) check(v == 0.0f, "early exit left==0");
        check(rep.tokens == T && rep.top == K && rep.ties_vanilla == T && rep.flips_before == 0 && rep.flips_after == 0,
              "early exit report + ties_vanilla");
        std::printf("[PASS] 2_joint_zero_early_exit_cofit: gram_calls=%d ties=%lld/%lld\n",
                    g_gram_calls, (long long) rep.ties_vanilla, (long long) rep.tokens);
    }

    // Test 3: Zcode #976 var==0 + exact vanilla ties on half of tokens + non-boundary drift on C causing flips
    {
        const int64_t T = 128;
        const int n = 8, E = 4, K = 1;
        wtensor w; w.name = "blk.2.ffn_gate_inp.weight"; w.ne0 = n; w.ne1 = E;
        w.data.assign((size_t) E * n, 0.0f);
        // Expert 0: 5*x0; Expert 1: 5*x0 - 4*x1 (tie with 0 when x1==0, gap=4 when x1==1)
        // Expert 2: 0.9*x0 + 1.0*x2 (drift on x2 moves C past A=5 while boundary pair (0,1) has pair_drift==0!)
        // Expert 3: -2*x0
        w.data[0 * n + 0] = 5.0f;
        w.data[1 * n + 0] = 5.0f; w.data[1 * n + 1] = -4.0f;
        w.data[2 * n + 0] = 0.9f; w.data[2 * n + 2] = 1.0f;
        w.data[3 * n + 0] = -2.0f;

        auto A = std::make_shared<optiq_buffer<float>>((size_t) T * n, 0.0f);
        auto Ad = std::make_shared<optiq_buffer<uint16_t>>((size_t) T * n, 0);
        for (int64_t t = 0; t < T; ++t) {
            (*A)[(size_t) t * n + 0] = 1.0f;
            (*A)[(size_t) t * n + 1] = (t < 32) ? 0.0f : 1.0f; // first 32 tokens: exact vanilla tie A==B==5!
            for (int j = 2; j < n; ++j) (*A)[(size_t) t * n + j] = 0.2f * nd(rng);
            // Drift ONLY on coordinate 2 (x_q = x_v + d): moves quantized C from ~0.9 to ~10.9 while pair drift (A-B) == 0 -> var == 0!
            (*A)[(size_t) t * n + 2] += 10.0f;
            (*Ad)[(size_t) t * n + 2] = f32_to_bf16(10.0f);
        }
        inputs in; in.A = A; in.Ad = Ad; in.T = T;

        optiq_buffer<float> dW, drift, left;
        router_fit_report rep;
        check(router_fit(w, in, n, K, 1, dW, rep, &drift, &left), "joint zero with flips f32 tile");
        check(rep.ties_vanilla == 32, "32 exact vanilla ties excluded");
        check(rep.flips_before == 96, "96 non-tie tokens flipped before fit");
        check(rep.flips_after == 0, "all 96 non-tie flips eliminated after fit");
        for (float v : dW) check(std::isfinite(v), "finite dW");
        check(std::isfinite(rep.before) && std::isfinite(rep.after), "finite weighted energy report");
        std::printf("[PASS] 3_joint_zero_with_flips_and_ties: ties=%lld flips %lld->%lld plain %.2e->%.2e\n",
                    (long long) rep.ties_vanilla, (long long) rep.flips_before, (long long) rep.flips_after,
                    rep.plain_before, rep.plain_after);
    }

    // Test 4: Tiny W ~ 1e-20 with X ~ 1.0 in float32 tile GEMM (upstream overflows Xf*Xf; patched succeeds!)
    {
        const int64_t T = 128;
        const int n = 8, E = 4, K = 1;
        wtensor w; w.name = "blk.3.ffn_gate_inp.weight"; w.ne0 = n; w.ne1 = E;
        w.data.resize((size_t) E * n);
        for (auto & v : w.data) v = nd(rng) * 1e-20f;
        auto A = std::make_shared<optiq_buffer<float>>((size_t) T * n);
        auto Ad = std::make_shared<optiq_buffer<uint16_t>>((size_t) T * n);
        for (size_t i = 0; i < A->size(); ++i) {
            (*A)[i] = nd(rng);
            (*Ad)[i] = f32_to_bf16((*A)[i] * 0.25f);
        }
        inputs in; in.A = A; in.Ad = Ad; in.T = T;
        g_max_s_seen = 0.0f;
        optiq_buffer<float> dW;
        router_fit_report rep;
        check(router_fit(w, in, n, K, 1, dW, rep), "tiny W f32 tile succeeds without overflow");
        check(g_max_s_seen <= 1.00001f, "max_s <= 1 prevents f32 GEMM overflow");
        for (float v : dW) check(std::isfinite(v), "tiny W finite dW");
        std::printf("[PASS] 4_tiny_W_f32_tile_no_overflow: max_s=%.4f flips %lld->%lld\n",
                    g_max_s_seen, (long long) rep.flips_before, (long long) rep.flips_after);
    }

    // Test 5: Boundary K=0, K=E, and T=0
    {
        const int64_t T = 32;
        const int n = 8, E = 4;
        wtensor w; w.name = "blk.4.ffn_gate_inp.weight"; w.ne0 = n; w.ne1 = E;
        w.data.resize((size_t) E * n);
        for (auto & v : w.data) v = nd(rng) * 0.5f;
        auto A = std::make_shared<optiq_buffer<float>>((size_t) T * n);
        auto Ad = std::make_shared<optiq_buffer<uint16_t>>((size_t) T * n);
        for (size_t i = 0; i < A->size(); ++i) {
            (*A)[i] = nd(rng);
            (*Ad)[i] = f32_to_bf16((*A)[i] * 0.2f);
        }
        inputs in; in.A = A; in.Ad = Ad; in.T = T;
        optiq_buffer<float> dW;
        router_fit_report rep;
        check(router_fit(w, in, n, 0, 1, dW, rep) && rep.top == 0, "K=0");
        check(router_fit(w, in, n, E, 1, dW, rep) && rep.top == 0, "K=E");
        inputs empty_in; empty_in.A = A; empty_in.Ad = Ad; empty_in.T = 0;
        check(!router_fit(w, empty_in, n, 1, 1, dW, rep), "T=0 returns false as upstream");
        std::printf("[PASS] 5_boundaries_K0_KE_T0\n");
    }

    std::printf("ALL ROUTER_FIT C++ TESTS PASSED.\n");
    return 0;
}
