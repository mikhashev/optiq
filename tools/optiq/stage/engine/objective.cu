// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The objective of a row over its tokens (the two saddle points of the tail), the tilted weights, statistics of the group outside the slice, row norms.

#include "common.cuh"

namespace oqe {

// ---------------------------------------------------------------- objective over tokens, one block per row

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// tilted sums of z = D (side 0) and z = -D (side 1) at s[k] for the sides with run[k], in one pass over the slice tokens D[0, T) and, in group mode, over
// the tokens of the output the slice does not reach (mask == 0) of the group row G[0, TA): K(s) = M + ln(S0 / TO), K' = S1 / S0, K'' = S2 / S0 - K'^2
// (shift M = s max z); the sides without run[k] keep their K, K1, K2
// END mathematical exposition.
template <int NT>
__device__ void tilt2(const float * D, int64_t T, const float * G, int64_t TA, const uint8_t * mask, int64_t TO, const bool run[2], const double s[2],
                      const float zmax[2], ff * sh, double K[2], double K1[2], double K2[2]) {
    ff a[2] = { {0, 0}, {0, 0} }, b[2] = { {0, 0}, {0, 0} }, c[2] = { {0, 0}, {0, 0} };
    for (int64_t t = threadIdx.x; t < T; t += NT) {
        const float v = D[t];
        for (int k = 0; k < 2; ++k) {
            if (!run[k]) continue;
            const float z = k ? -v : v;
            const float w = __expf((float) (s[k] * (z - zmax[k])));
            ff_add(a[k], w); ff_add(b[k], w * z); ff_add(c[k], w * z * z);
        }
    }
    if (G) {
        for (int64_t t = threadIdx.x; t < TA; t += NT) {
            if (mask[t]) continue;
            const float v = G[t];
            for (int k = 0; k < 2; ++k) {
                if (!run[k]) continue;
                const float z = k ? -v : v;
                const float w = __expf((float) (s[k] * (z - zmax[k])));
                ff_add(a[k], w); ff_add(b[k], w * z); ff_add(c[k], w * z * z);
            }
        }
    }
    for (int k = 0; k < 2; ++k) {
        if (!run[k]) continue;
        double S0, S1, S2;
        block_red3<NT>(a[k], b[k], c[k], sh, S0, S1, S2);
        K[k] = s[k] * zmax[k] + log(S0 / (double) TO);
        K1[k] = S1 / S0;
        K2[k] = fmax(S2 / S0 - K1[k] * K1[k], 0.0);
    }
}

// D: [rows of this launch][T], the slice tokens; G: the group [R][TA] (NULL without a group) with the outside statistics
// omaxp / omaxn / osq / osum / ocount of its rows; row r of the launch is group row rowmap[r] (or row0 + r). kappa2 is the energy of D; a pull adds its
// part after this (k_pull_k2). seed [R][2] or NULL: the saddle point of each side of the row where it was found last in this call (0: none). Newton starts from it (the root is the
// same, only fewer passes over the tokens); write_seed: this launch stores the points it finds there (only a launch in which no row appears twice)
template <int NT>
__global__ void k_objective(const float * D, int64_t T, int64_t TO, const float * tvec, robj * out, const float * G, int64_t TA,
                            const uint8_t * mask, const float * omaxp, const float * omaxn, const double * osq, const double * osum,
                            const double * ocount, float * seed, int write_seed, const int * rowmap, int64_t row0) {
    constexpr int NW = NT / 32;
    __shared__ ff sh[3 * NW];
    __shared__ float shm[NW];
    const int row = rowmap ? rowmap[blockIdx.x] : (int) (row0 + blockIdx.x);
    const float * d = D + (size_t) blockIdx.x * T;
    const float * g = G ? G + (size_t) row * TA : nullptr;
    const double t = tvec[row];
    // max of both signs, the sum of squares and the sum of D
    float mp = -INFINITY, mn = -INFINITY;
    ff q2 = {0, 0}, q1 = {0, 0}, z0 = {0, 0};
    for (int64_t i = threadIdx.x; i < T; i += NT) { const float v = d[i]; mp = fmaxf(mp, v); mn = fmaxf(mn, -v); ff_add(q2, v * v); ff_add(q1, v); }
    mp = block_max<NT>(mp, shm);
    mn = block_max<NT>(mn, shm);
    double s2, s1, dummy;
    block_red3<NT>(q2, q1, z0, sh, s2, s1, dummy);
    double n0 = (double) T;
    if (g) { mp = fmaxf(mp, omaxp[row]); mn = fmaxf(mn, omaxn[row]); s2 += osq[row]; s1 += osum[row]; n0 += ocount[row]; }
    const double k2 = s2 / (double) TO;
    double lp[2] = { -INFINITY, -INFINITY };
    float sv[2] = { 0, 0 }, kv[2] = { 0, 0 };
    int on[2] = { 0, 0 };
    const float zm[2] = { mp, mn };
    // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
    // the tilt at s = 0 is these sums (S0 = n0, S1 = +-s1, S2 = s2): no pass over the tokens. Then a safeguarded Newton on K'(s) = t for every side that
    // has a token beyond t, both sides in one pass per iteration: K' increases with s (K'' is a variance), so the root is the one of the bracket, from
    // whatever start; the step that leaves the bracket bisects it, or doubles s while no point beyond the root is known
    // END mathematical exposition.
    double K[2] = { 0, 0 }, K1[2] = { 0, 0 }, K2[2] = { 0, 0 }, r[2] = { 0, 0 }, lo[2] = { 0, 0 }, hi[2] = { INFINITY, INFINITY };
    bool run[2] = { false, false };
    for (int k = 0; k < 2; ++k) {
        if (!(zm[k] > t)) continue;                 // no token beyond t on this side
        K[k] = log(n0 / (double) TO);
        K1[k] = (k ? -s1 : s1) / n0;
        K2[k] = fmax(s2 / n0 - K1[k] * K1[k], 0.0);
        on[k] = 1;
        if (K1[k] >= t) { lp[k] = 0; kv[k] = (float) K[k]; continue; }
        const float from = seed ? seed[(size_t) row * 2 + k] : 0.0f;
        r[k] = from > 0 && isfinite(from) ? (double) from : (t - K1[k]) / fmax(K2[k], 1e-300);
        run[k] = true;
    }
    const bool solved[2] = { run[0], run[1] };
    for (int it = 0; it < 100 && (run[0] || run[1]); ++it) {
        tilt2<NT>(d, T, g, TA, mask, TO, run, r, zm, sh, K, K1, K2);
        for (int k = 0; k < 2; ++k) {
            if (!run[k]) continue;
            const double f = K1[k] - t;
            if (f > 0) hi[k] = r[k]; else lo[k] = r[k];
            double rn = K2[k] > 0 ? r[k] - f / K2[k] : -1.0;
            if (!(rn > lo[k] && rn < hi[k])) rn = hi[k] < INFINITY ? 0.5 * (lo[k] + hi[k]) : 2.0 * r[k];
            if (fabs(rn - r[k]) <= 1e-7 * r[k]) run[k] = false;           // converged: K, K1, K2 are those of r
            else r[k] = rn;
        }
    }
    if (run[0] || run[1]) tilt2<NT>(d, T, g, TA, mask, TO, run, r, zm, sh, K, K1, K2);       // (the iterations ran out: the objective at the last point)
    for (int k = 0; k < 2; ++k) {
        if (!solved[k]) continue;
        sv[k] = (float) (k ? -r[k] : r[k]); lp[k] = K[k] - r[k] * t; kv[k] = (float) K[k];
        if (seed && write_seed && threadIdx.x == 0) seed[(size_t) row * 2 + k] = (float) r[k];
    }
    if (threadIdx.x == 0) {
        robj o;
        o.k2 = k2; o.zmax[0] = zm[0]; o.zmax[1] = zm[1]; o.K[0] = kv[0]; o.K[1] = kv[1];
        o.dmax = (float) (fmaxf(mp, mn) / t);
        if (!on[0] && !on[1]) {
            o.J = -INFINITY; o.s[0] = o.s[1] = 0; o.pi[0] = o.pi[1] = 0;
        } else {
            const double mx = on[0] && on[1] ? fmax(lp[0], lp[1]) : (on[0] ? lp[0] : lp[1]);
            double z = 0;
            for (int k = 0; k < 2; ++k) z += on[k] ? exp(lp[k] - mx) : 0;
            o.J = mx + log(z);
            for (int k = 0; k < 2; ++k) { o.pi[k] = on[k] ? (float) exp(lp[k] - o.J) : 0.0f; o.s[k] = sv[k]; }
        }
        out[blockIdx.x] = o;
    }
}

// Only the slice's squared excess can change within a member. The peak and
// mean squared error include the fixed tokens outside it.
__global__ void k_repair_objective(const float * D, int64_t T, int64_t TO, const float * bounds, robj * out,
                                  const float * omaxp, const float * omaxn, const double * osq, const int * rows, int64_t row0) {
    constexpr int NT = 256;
    __shared__ ff sh[3 * (NT / 32)];
    __shared__ float shm[NT / 32];
    const int64_t row = rows ? rows[blockIdx.x] : row0 + blockIdx.x;
    const float bound = bounds[row];
    const float * d = D + size_t(blockIdx.x) * T;
    ff energy = {0, 0}, excess = {0, 0}, zero = {0, 0};
    float peak = 0;
    for (int64_t i = threadIdx.x; i < T; i += NT) {
        const float value = fabsf(d[i]);
        const float over = fmaxf(value - bound, 0.0f);
        peak = fmaxf(peak, value);
        ff_add(energy, value * value);
        ff_add(excess, over * over);
    }
    peak = fmaxf(block_max<NT>(peak, shm), fmaxf(omaxp[row], omaxn[row]));
    double e, h, unused;
    block_red3<NT>(energy, excess, zero, sh, e, h, unused);
    if (threadIdx.x == 0) {
        robj result{};
        result.J = peak > bound ? h / (double) TO : -INFINITY;
        result.k2 = (e + osq[row]) / (double) TO;
        result.dmax = peak / bound;
        out[blockIdx.x] = result;
    }
}

__global__ void k_repair_weights(const float * D, int64_t T, int64_t TO, const float * bounds, const int * rows,
                                float * W1, float * W2, int64_t stride, int64_t first, float energy_weight) {
    const int r = blockIdx.y;
    const float bound = bounds[rows[r]], inv = 1.0f / (float) TO;
    for (int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < T; t += int64_t(gridDim.x) * blockDim.x) {
        const float v = D[size_t(r) * stride + first + t];
        const float over = fmaxf(fabsf(v) - bound, 0.0f);
        // Rank moves with the squared excess plus the full energy. The energy
        // term steers proposals toward the feasible side of the acceptance guard.
        W1[size_t(r) * T + t] = 2.0f * inv * (copysignf(over, v) + energy_weight * v);
        W2[size_t(r) * T + t] = 2.0f * inv * (float(over > 0) + energy_weight);
    }
}

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// tilted weights of the rows with J > -inf, over the slice tokens: in terms of D, side k tilts by exp(s_k D_t) with
// s_+ > 0 and s_- < 0, and the tilted probability of token t is w_kt = exp(s_k D_t - K_k) / TO; the linearised change
// of J along dD is sum_k pi_k (s_k sum_t w_kt dD_t + 1/2 s_k^2 sum_t w_kt dD_t^2), so W1_t = sum_k pi_k s_k w_kt,
// W2_t = sum_k pi_k s_k^2 w_kt
// END mathematical exposition.
__global__ void k_tilt_weights(const float * D, int64_t T, int64_t TO, const robj * O, float * W1, float * W2, int64_t stride, int64_t first) {
    const int ri = blockIdx.y;
    const robj o = O[ri];
    for (int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; t < T; t += (int64_t) gridDim.x * blockDim.x) {
        float a = 0, b = 0;
        const float d = D[(size_t) ri * stride + first + t];
        for (int k = 0; k < 2; ++k) {
            if (!(o.pi[k] > 0)) continue;
            const float w = __expf(o.s[k] * d - o.K[k]) / (float) TO;
            a += o.pi[k] * o.s[k] * w;
            b += o.pi[k] * o.s[k] * o.s[k] * w;
        }
        W1[(size_t) ri * T + t] = a;
        W2[(size_t) ri * T + t] = b;
    }
}

// what the group holds on the tokens outside the mask: largest value of both signs, the sum of squares, the sum and the number of the tokens, per row
template <int NT>
__global__ void k_out_stats(const float * G, int64_t TA, const uint8_t * mask, float * omaxp, float * omaxn, double * osq, double * osum, double * ocount) {
    __shared__ ff sh[3 * (NT / 32)];
    __shared__ float shm[NT / 32];
    const int row = blockIdx.x;
    const float * g = G + (size_t) row * TA;
    float mp = -INFINITY, mn = -INFINITY;
    ff q = {0, 0}, q1 = {0, 0}, cnt = {0, 0};
    for (int64_t t = threadIdx.x; t < TA; t += NT) {
        if (mask && mask[t]) continue;
        const float v = g[t];
        mp = fmaxf(mp, v); mn = fmaxf(mn, -v); ff_add(q, v * v); ff_add(q1, v); ff_add(cnt, 1.0f);
    }
    mp = block_max<NT>(mp, shm);
    mn = block_max<NT>(mn, shm);
    double s2, s1, c;
    block_red3<NT>(q, q1, cnt, sh, s2, s1, c);
    if (threadIdx.x == 0) { omaxp[row] = mp; omaxn[row] = mn; osq[row] = s2; osum[row] = s1; ocount[row] = c; }
}

// sum of squares of the rows of D [rows][T]
template <int NT>
__global__ void k_row_sumsq(const float * D, int64_t T, double * out) {
    __shared__ ff sh[3 * (NT / 32)];
    const float * d = D + (size_t) blockIdx.x * T;
    ff q = {0, 0}, z0 = {0, 0};
    for (int64_t t = threadIdx.x; t < T; t += NT) ff_add(q, d[t] * d[t]);
    double s2, d1, d2;
    block_red3<NT>(q, z0, z0, sh, s2, d1, d2);
    if (threadIdx.x == 0) out[blockIdx.x] = s2;
}

__global__ void k_sigma(const double * s2, float * t, int64_t R, double T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) t[i] = (float) sqrt(s2[i] / T);
}

// l1[t] = c_t sum_l |a_tl|
__global__ void k_l1(const float * A, int64_t T, int n, const float * c, float * l1) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    double s = 0;
    for (int l = 0; l < n; ++l) s += fabsf(A[t * n + l]);
    l1[t] = (float) (s * (c ? fabsf(c[t]) : 1.0f));
}

// the size of the output of a row cannot count below the error that no representation avoids
__global__ void k_floor(float * t, int64_t R, float floor_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) t[i] = fmaxf(t[i], floor_t);
}

// instantiated here, launched from other files (see descent.cu)
void oq_instantiate_objective() {
    static const void * const kernels[] = { (const void *) k_objective<256>, (const void *) k_out_stats<256>, (const void *) k_row_sumsq<256> };
    (void) kernels;
}

}  // namespace oqe
