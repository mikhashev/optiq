// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The router that reads the stream after the attention writer of a layer (arch.h: router, router_norm): the router fitted to the input it reads (method fit), and the offsets of
// the pull that make the writer answer what the fitted router cannot (the co-fit, engine/router.cu).
#include "internal.h"

// the name of the router that reads the stream after the attention writer `writer` ("blk.<L>.attn_output.weight"), "" for another tensor or an architecture without one
std::string router_of_writer(const std::string & writer) {
    if (!g_arch || g_arch->router.empty() || writer.compare(0, 4, "blk.") != 0) return std::string();
    const size_t at = writer.find('.', 4);
    const size_t tail = std::strlen(".weight");
    if (at == std::string::npos || writer.size() <= at + 1 + tail || writer.compare(writer.size() - tail, tail, ".weight") != 0) return std::string();
    const std::string base = writer.substr(at + 1, writer.size() - at - 1 - tail);
    if (std::find(g_arch->attention_writers.begin(), g_arch->attention_writers.end(), base) == g_arch->attention_writers.end()) return std::string();
    return writer.substr(0, at + 1) + g_arch->router + ".weight";
}

// the tensor is the router of a layer of the architecture
bool is_router_tensor(const std::string & name) {
    if (!g_arch || g_arch->router.empty() || name.compare(0, 4, "blk.") != 0) return false;
    const std::string tail = "." + g_arch->router + ".weight";
    return name.size() > tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
}

// the router is float in the model file: its rows are written back as float, so a router of another type is not fitted
bool router_source_f32(const std::string & name) {
    const weight_location * l = locate_weight(name);
    return l && l->type == GGML_TYPE_F32;
}

bool router_matrix(const std::string & writer, const optiq_dumps & D, int64_t R, std::vector<float> & Rt, int & Ne) {
    const std::string name = router_of_writer(writer);
    if (name.empty()) return false;
    const std::string prefix = name.substr(0, name.size() - g_arch->router.size() - std::strlen(".weight"));
    // (a tensor is loaded padded to whole blocks of the type the recipe gives it, so the width is ne0_orig and a row is ne0 long)
    wtensor router, norm;
    if (!load_weight(name, router) || router.data.empty() || router.ne0_orig != R) return false;
    const bool normed = !g_arch->router_norm.empty() && load_weight(prefix + g_arch->router_norm + ".weight", norm) && !norm.data.empty() && norm.ne0_orig == R;
    const auto gain = D.writer_gain.find(writer);
    const float rho = gain != D.writer_gain.end() ? (float) gain->second : 1.0f;      // the stream gets rho times the output of the writer
    Ne = (int) router.ne1;
    Rt.resize((size_t) Ne * R);
    for (int i = 0; i < Ne; ++i)
        for (int64_t r = 0; r < R; ++r) Rt[(size_t) i * R + r] = rho * (normed ? (float) norm.data[(size_t) r] : 1.0f) * (float) router.data[(size_t) i * router.ne0 + r];
    return true;
}

// Minv [Ne][Ne] = (Rt Rt')^-1 (engine/router.cu); false when the rows of the router are dependent
bool router_metric(const std::vector<float> & Rt, int64_t R, int Ne, std::vector<float> & Minv) {
    std::vector<double> M((size_t) Ne * Ne, 0.0), I((size_t) Ne * Ne, 0.0);
    for (int i = 0; i < Ne; ++i)
        for (int j = 0; j < Ne; ++j) {
            double s = 0;
            for (int64_t r = 0; r < R; ++r) s += (double) Rt[(size_t) i * R + r] * Rt[(size_t) j * R + r];
            M[(size_t) i * Ne + j] = s;
        }
    for (int i = 0; i < Ne; ++i) I[(size_t) i * Ne + i] = 1.0;
    for (int c = 0; c < Ne; ++c) {                                       // Gauss-Jordan with a pivot
        int p = c;
        for (int r = c + 1; r < Ne; ++r) if (std::fabs(M[(size_t) r * Ne + c]) > std::fabs(M[(size_t) p * Ne + c])) p = r;
        if (std::fabs(M[(size_t) p * Ne + c]) <= 0) return false;
        for (int l = 0; l < Ne; ++l) { std::swap(M[(size_t) c * Ne + l], M[(size_t) p * Ne + l]); std::swap(I[(size_t) c * Ne + l], I[(size_t) p * Ne + l]); }
        const double d = M[(size_t) c * Ne + c];
        for (int l = 0; l < Ne; ++l) { M[(size_t) c * Ne + l] /= d; I[(size_t) c * Ne + l] /= d; }
        for (int r = 0; r < Ne; ++r) {
            if (r == c) continue;
            const double f = M[(size_t) r * Ne + c];
            if (f == 0) continue;
            for (int l = 0; l < Ne; ++l) { M[(size_t) r * Ne + l] -= f * M[(size_t) c * Ne + l]; I[(size_t) r * Ne + l] -= f * I[(size_t) c * Ne + l]; }
        }
    }
    Minv.assign(I.begin(), I.end());
    return true;
}

// The offset of the pull for the rows `blocks` of the writer (S, the distance the stream already has, is in the error they leave): every row takes Rt_r' Minv Z of the router
// error Z those rows leave as its pull, or Rt_r' Minv c left with drift and left, the logits of the distance of the router input and what the fitted router leaves of it
std::shared_ptr<const optiq_buffer<uint16_t>> router_offsets(const inputs & in, const wtensor & w, const uint8_t * blocks, int qt, const std::vector<float> & Rt, int Ne,
                                                           const std::vector<float> & Minv, const std::shared_ptr<const optiq_buffer<uint16_t>> & S, int device,
                                                           const optiq_buffer<float> * drift, const optiq_buffer<float> * left) {
    const int64_t R = w.ne1;
    const int n = (int) w.ne0;
    optiq_mem::gate reserve((size_t) R * n * 8 + (size_t) in.T * R * 2, "router offsets");       // the rows as floats and their error, and the offsets
    optiq_buffer<float> q, E;
    dequant(blocks, R, n, q, qt);
    E.resize_uninitialized((size_t) R * n);
    float * const e = E.data();
    const float * const x = q.data(), * const W = w.data.data();
    par_for(R * n, [&](int64_t b, int64_t end) { for (int64_t i = b; i < end; ++i) e[i] = x[i] - W[i]; }, 1 << 16);
    auto out = std::make_shared<optiq_buffer<uint16_t>>();
    out->resize_uninitialized((size_t) in.T * R);
    double stats[4] = { 0, 0, 0, 0 };
    if (optiq_router_pull(in.A ? in.A->data() : nullptr, in.A16 ? in.A16->data() : nullptr, in.Ad ? in.Ad->data() : nullptr, in.T, n, W, e, R,
                          S ? S->data() : nullptr, Rt.data(), Ne, Minv.data(), drift ? drift->data() : nullptr, left ? left->data() : nullptr, out->data(), stats, device))
        throw std::runtime_error("the router pull failed on " + w.name);
    fprintf(stderr, "%s: router pull, the error energy %.4e, the part the router sees %.4e (%.3f %%)", w.name.c_str(), stats[0], stats[1], 100.0 * stats[1] / std::max(stats[0], 1e-30));
    if (drift) fprintf(stderr, "; %lld of %lld tokens have no offset, the squared cosine of the error of the writer and the distance of the others %.3f",
                       (long long) stats[2], (long long) in.T, stats[3] / std::max<double>(1.0, (double) in.T - stats[2]));
    fprintf(stderr, "\n");
    return out;
}

// the first K of the E logits z by size, in the order of the index: the set of the experts of a token;
// returns true when the K-th and (K+1)-th logits tie exactly (so the top-K boundary is ambiguous).
static bool top_set(const double * z, int E, int K, std::vector<int> & idx) {
    idx.resize((size_t) E);
    for (int i = 0; i < E; ++i) idx[(size_t) i] = i;
    const int lim = K < E ? K + 1 : K;
    std::partial_sort(idx.begin(), idx.begin() + lim, idx.end(),
                      [&](int a, int b) { return z[a] > z[b] || (z[a] == z[b] && a < b); });
    const bool tie = (K > 0 && K < E && z[idx[(size_t) K - 1]] == z[idx[(size_t) K]]);
    std::sort(idx.begin(), idx.begin() + K);
    return tie;
}

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// The router that reads the stream is a small tensor that is not rounded, and the rounding of what writes into the stream moves its input from x_v (the vanilla one) to
// x_q = x_v + d, d the distance of the input from the vanilla one. Its logits on the vanilla input are W x_v = W x_q - W d, and the router W + dW reads x_q the way W read
// x_v when  dW x_q = -W d  in the least squares over the tokens,
//     dW = -(sum_t W d_t x_qt') (sum_t x_qt x_qt')^-1,
// and what is left of the router-visible energy sum |W d|^2 is  sum |W d|^2 - tr(C G^-1 C'),  C = sum W d x_q',  G = sum x_q x_q'. The fit takes the part of d that is a linear
// function of x_q; the rest is what the writers are to answer for (the offsets of engine/router.cu, on what is left, W d + dW x_q).
// What the router is asked is the choice of the experts, and the choice of a token changes only when the error of the logits crosses the gap mu_t between the K-th and the
// (K+1)-th of the vanilla logits, so a token far from that gap asks nothing. The error of the logits that crosses it is that of the pair, delta_K - delta_(K+1), of which the
// variance sigma^2 is measured over the tokens, and the squared distance of the pair to the gap, taken in the units of what is measured, weighs a token as 1 / (mu_t^2 + sigma^2):
// the fit above has every term of the sum weighed so. K = 0: all the terms equal.
// The first tokens of the sequences are in the fit: the writers cannot be pulled on them, and the router still reads them, so what it does with them is its own.
// END mathematical exposition.
//
// dW [E][n] of the router w on the inputs `in` (Ad: d), and the report: the router-visible energy before and after (weighed, as the fit weighs it, and every token alike), and
// the tokens whose top-K set of experts is not the vanilla one, with the router as it is and fitted. drift and left, when asked, [T][E]: the logits W d and W d + dW x of every
// token. The products with the inputs and the factor of G are made on `device` (engine/router.cu); the ridge, 1e-9 of the mean diagonal of G, is the rounding of the factor only
bool router_fit(const wtensor & w, const inputs & in, int n, int K, int device, optiq_buffer<float> & dW, router_fit_report & rep, optiq_buffer<float> * drift,
                optiq_buffer<float> * left) {
    const int E = (int) w.ne1;
    const float * const W = w.data.data();
    const int64_t T = in.T;
    rep = router_fit_report{};
    if (!in.Ad || T <= 0 || w.data.empty() || (int) w.ne0 != n) return false;
    const bool gap = K > 0 && K < E;
    const float * const A = in.A ? in.A->data() : nullptr;
    const uint16_t * const A16 = in.A16 ? in.A16->data() : nullptr;
    // the host memory of the fit under one reservation: the logits W x, W d and dW x of every token, the weights of the tokens, the Gram matrix of the input, the sums and
    // the least squares, the logits asked for
    optiq_mem::gate reserve((size_t) T * E * 4 * (3 + (drift ? 1 : 0) + (left ? 1 : 0)) + (size_t) T * 8 + (size_t) n * n * 8 + (size_t) E * n * 20, "router fit");
    // [T][E] the logits of the quantized input, of its distance and of the correction dW (engine/router.cu)
    optiq_buffer<float> Wx, Wd, F;
    Wx.resize_uninitialized((size_t) T * E); Wd.resize_uninitialized((size_t) T * E); F.resize_uninitialized((size_t) T * E);
    if (optiq_router_logits(A, A16, T, n, W, E, Wx.data(), device) || optiq_router_logits(nullptr, in.Ad->data(), T, n, W, E, Wd.data(), device))
        throw std::runtime_error("the logits of the router failed on " + w.name);
    // Exact early exit when W d == 0 everywhere (C == 0 => dW == 0 solves the regularized WLS normal equations).
    // Still populates dW, optional drift/left co-fit buffers, and report fields.
    bool zero_drift = true;
    for (size_t i = 0; i < Wd.size(); ++i) {
        if (Wd[i] != 0.0f) { zero_drift = false; break; }
    }
    if (zero_drift) {
        dW.resize_uninitialized((size_t) E * n);
        std::fill_n(dW.data(), dW.size(), 0.0f);
        if (drift) { drift->resize_uninitialized((size_t) T * E); std::fill_n(drift->data(), drift->size(), 0.0f); }
        if (left)  { left->resize_uninitialized((size_t) T * E);  std::fill_n(left->data(),  left->size(),  0.0f); }
        if (gap) {
            std::mutex mu;
            par_for(T, [&](int64_t b, int64_t e) {
                std::vector<double> zv(E);
                std::vector<int> top_v;
                int64_t tv = 0;
                for (int64_t t = b; t < e; ++t) {
                    const float * const zx = Wx.data() + (size_t) t * E;
                    for (int i = 0; i < E; ++i) zv[(size_t) i] = (double) zx[i];
                    tv += top_set(zv.data(), E, K, top_v);
                }
                std::lock_guard<std::mutex> lk(mu);
                rep.ties_vanilla += tv;
            }, 256);
        }
        rep.tokens = T;
        rep.top = gap ? K : 0;
        return true;
    }
    // Fixed relative variance floor chosen prior to benchmarking:
    //   rel = 1e-6 * max_t(g[t]^2) guarantees weight ratio <= 1 + 1e6 for ANY gap distribution
    //   (well within float32 24-bit mantissa ~1.7e7 for engine/router.cu:239-270 tiles) while
    //   remaining scale-invariant in logit units. Fallback 1.0 triggers ONLY when var == 0 and
    //   g[t] == 0 for every token (uniform weights).
    static constexpr double kRouterVarFloorRel = 1e-6;
    optiq_buffer<float> sw((size_t) T, 1.0f);                    // the square roots of the weights of the tokens
    optiq_buffer<float> gaps;
    double var_eff = 0.0;
    if (gap) {
        gaps.resize_uninitialized((size_t) T);
        float * const g = gaps.data();
        std::mutex mu;
        double var = 0, g_max2 = 0;
        par_for(T, [&](int64_t b, int64_t e) {
            std::vector<double> zv(E);
            std::vector<int> idx((size_t) E);
            double s2 = 0, local_max2 = 0;
            for (int64_t t = b; t < e; ++t) {
                const float * const zx = Wx.data() + (size_t) t * E, * const zd = Wd.data() + (size_t) t * E;
                for (int i = 0; i < E; ++i) { zv[(size_t) i] = (double) zx[i] - zd[i]; idx[(size_t) i] = i; }
                std::partial_sort(idx.begin(), idx.begin() + K + 1, idx.end(),
                                  [&](int a, int c) { return zv[(size_t) a] > zv[(size_t) c] || (zv[(size_t) a] == zv[(size_t) c] && a < c); });
                const double gt = zv[(size_t) idx[(size_t) K - 1]] - zv[(size_t) idx[(size_t) K]];
                g[t] = (float) gt;
                const double g2t = (double) g[t] * g[t];
                if (g2t > local_max2) local_max2 = g2t;
                const double pair = (double) zd[idx[(size_t) K - 1]] - zd[idx[(size_t) K]];
                s2 += pair * pair;
            }
            std::lock_guard<std::mutex> lk(mu);
            var += s2;
            if (local_max2 > g_max2) g_max2 = local_max2;
        }, 256);
        var /= (double) T;
        // Order: (1) scale-invariant variance floor first (fallback 1.0 only if var == 0 and max(g^2) == 0),
        // then (2) always-on max-1 weight normalization so 0 < s[t] <= 1 (exact normal-equation invariance
        // follows from the trace-proportional ridge on G).
        var_eff = std::max(var, kRouterVarFloorRel * g_max2);
        if (var_eff == 0.0) var_eff = 1.0;
        double m_min = std::numeric_limits<double>::infinity();
        for (int64_t t = 0; t < T; ++t) {
            const double d = (double) g[t] * g[t] + var_eff;
            if (d < m_min) m_min = d;
        }
        float * const s = sw.data();
        for (int64_t t = 0; t < T; ++t) s[t] = (float) std::sqrt(m_min / ((double) g[t] * g[t] + var_eff));
    }
    // the least squares (engine/router.cu): G = sum s^2 x x' with the ridge, C = sum s^2 W d x', dW = -C G^-1
    const float * const s = sw.data();
    optiq_buffer<double> G((size_t) n * n), C((size_t) E * n), dW0((size_t) E * n);
    if (optiq_router_gram(A, A16, T, n, s, Wd.data(), E, G.data(), C.data(), device)) throw std::runtime_error("the Gram matrix of the router input failed on " + w.name);
    double tr = 0;
    for (int i = 0; i < n; ++i) tr += G[(size_t) i * n + i];
    for (int i = 0; i < n; ++i) G[(size_t) i * n + i] += 1e-9 * tr / n;
    for (auto & v : C) v = -v;
    const int ls = optiq_router_solve(G.data(), n, C.data(), E, dW0.data(), device);
    if (ls < 0) throw std::runtime_error("the least squares of the router failed on " + w.name);
    if (ls > 0) { fprintf(stderr, "%s: the Gram matrix of the input is not positive\n", w.name.c_str()); return false; }
    dW.resize_uninitialized((size_t) E * n);
    float * const dw = dW.data();
    for (size_t i = 0; i < dW.size(); ++i) dw[i] = (float) dW0[i];
    if (optiq_router_logits(A, A16, T, n, dw, E, F.data(), device)) throw std::runtime_error("the logits of the router failed on " + w.name);
    // what the fit does to every token: the energy, the set of the experts, and the logits when they are asked for
    float * const dr = drift ? (drift->resize_uninitialized((size_t) T * E), drift->data()) : nullptr;
    float * const lf = left ? (left->resize_uninitialized((size_t) T * E), left->data()) : nullptr;
    std::mutex mu;
    par_for(T, [&](int64_t b, int64_t e) {
        std::vector<double> zq(E), zv(E), zf(E);
        std::vector<int> top_v, top_q, top_f;
        double wb = 0, pb = 0, pa = 0, wa = 0;
        int64_t fb = 0, fa = 0, tv = 0;
        const float * const g_ptr = gap ? gaps.data() : nullptr;
        for (int64_t t = b; t < e; ++t) {
            const double wt = gap ? (1.0 / ((double) g_ptr[t] * g_ptr[t] + var_eff)) : 1.0;
            for (int i = 0; i < E; ++i) {
                const double q = Wx[(size_t) t * E + i], g = Wd[(size_t) t * E + i], f = F[(size_t) t * E + i];
                zq[(size_t) i] = q; zv[(size_t) i] = q - g; zf[(size_t) i] = q + f;
                wb += wt * g * g; pb += g * g; pa += (g + f) * (g + f); wa += wt * (g + f) * (g + f);
                if (dr) dr[(size_t) t * E + i] = (float) g;
                if (lf) lf[(size_t) t * E + i] = (float) (g + f);
            }
            if (gap) {
                if (top_set(zv.data(), E, K, top_v)) {
                    ++tv;
                } else {
                    top_set(zq.data(), E, K, top_q);
                    top_set(zf.data(), E, K, top_f);
                    fb += !std::equal(top_v.begin(), top_v.begin() + K, top_q.begin());
                    fa += !std::equal(top_v.begin(), top_v.begin() + K, top_f.begin());
                }
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        rep.before += wb; rep.plain_before += pb; rep.plain_after += pa; rep.after += wa;
        rep.flips_before += fb; rep.flips_after += fa; rep.ties_vanilla += tv;
    }, 256);
    rep.tokens = T;
    rep.top = gap ? K : 0;
    return true;
}
