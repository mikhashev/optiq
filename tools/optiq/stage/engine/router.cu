// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The pull of a router: what the writers of the stream owe to the router that reads the stream after them.

#include "common.cuh"

#include <cuda_bf16.h>

#include <vector>

namespace oqe {

static __global__ void k_widen_bf16(const uint16_t * s, float * d, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __uint_as_float((uint32_t) s[i] << 16);
}

// G [R][tc] <- G + S[t * R + r] (S the tile [tc][R] of the chunk): the error of the output channel r of the stream at the token t
static __global__ void k_router_error(float * G, int64_t R, int tc, const uint16_t * S) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * tc) return;
    const int64_t r = i / tc, t = i % tc;
    if (S) G[i] += __uint_as_float((uint32_t) S[t * R + r] << 16);
}

static __global__ void k_sum_squares(const float * x, int64_t n, double * out) {
    double s = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) s += (double) x[i] * x[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, s);
}

// out [tc][R] bf16 <- Y: the offset of the pull of the row r at the token t, Y = Rt' mu
static __global__ void k_router_offset(const float * Y, int64_t R, int tc, uint16_t * out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * tc) return;
    const int64_t t = i / R, r = i % R;
    const __nv_bfloat16 b = __float2bfloat16_rn(Y[r * tc + t]);
    out[i] = *reinterpret_cast<const uint16_t *>(&b);
}

// RS [Ne][tc] <- c_t left_t with c_t = |Z_t| / |drift_t|, the scale of the token between the logits of the error of the writer (Z, in the units of its stream) and the logits of the
// distance of the router input (drift): what the writer has to change in Z to change the distance by -left. The router reads the stream through its norm, so the two differ by a
// scale of the token that the norm makes and that is not known; the ratio of their norms is that scale, whatever noise the two have apart (a regression of the one on the other
// takes the cosine into the scale, from one side or the other). Zero where the two do not agree in sign, <drift_t, Z_t> <= 0. drift and left are the tiles [tc][Ne] of the chunk.
// stat[0]: the tokens left out so, stat[1]: the sum of the squared cosines of the others
static __global__ void k_cofit_residual(const float * Z, int Ne, int tc, const float * drift, const float * left, float * RS, double * stat) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tc) return;
    double zz = 0, dz = 0, dd = 0;
    for (int i = 0; i < Ne; ++i) {
        const double z = Z[(size_t) i * tc + t], d = drift[(size_t) t * Ne + i];
        zz += z * z; dz += z * d; dd += d * d;
    }
    const double c = dd > 0 && zz > 0 && dz > 0 ? sqrt(zz / dd) : 0.0;
    for (int i = 0; i < Ne; ++i) RS[(size_t) i * tc + t] = (float) (c * (double) left[(size_t) t * Ne + i]);
    if (c <= 0) atomicAdd(stat, 1.0);
    else atomicAdd(stat + 1, dz * dz / (zz * dd));
}

// X [rows][n] *= s[row]
static __global__ void k_scale_rows(float * X, const float * s, int64_t rows, int n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < rows * n; i += (int64_t) gridDim.x * blockDim.x) X[i] *= s[i / n];
}

static __global__ void k_add_to_double(double * dst, const float * src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) dst[i] += (double) src[i];
}

// the rows [t0, t0 + tc) of X [T][n] (A float or A16 bf16) into dX [tc][n] float (dX16 the bf16 staging)
static int load_rows(const float * A, const uint16_t * A16, int64_t t0, int tc, int n, float * dX, uint16_t * dX16) {
    if (A) CK(cudaMemcpy(dX, A + size_t(t0) * n, size_t(tc) * n * 4, cudaMemcpyHostToDevice));
    else {
        CK(cudaMemcpy(dX16, A16 + size_t(t0) * n, size_t(tc) * n * 2, cudaMemcpyHostToDevice));
        k_widen_bf16<<<nblk(int64_t(tc) * n), 256>>>(dX16, dX, int64_t(tc) * n);
    }
    return 0;
}

// The factor of the symmetric positive A [n][n] on the device, in place: A = U' U with U upper in the column-major order of cuBLAS (for a symmetric A the
// row-major lower factor). Right-looking by blocks of 256: the diagonal block on the host, the panel and the trailing matrix with cuBLAS. 1: A is not positive
static int potrf_upper(double * dA, int n) {
    const int B = 256;
    std::vector<double> h((size_t) B * B);
    const double one = 1.0, mone = -1.0;
    for (int k = 0; k < n; k += B) {
        const int kb = std::min(B, n - k), rest = n - k - kb;
        double * const dkk = dA + k + (size_t) k * n;
        CK(cudaMemcpy2D(h.data(), size_t(kb) * 8, dkk, size_t(n) * 8, size_t(kb) * 8, kb, cudaMemcpyDeviceToHost));
        for (int j = 0; j < kb; ++j) {                   // U(p, j) at h[p + j kb], p <= j
            double s = h[j + (size_t) j * kb];
            for (int p = 0; p < j; ++p) s -= h[p + (size_t) j * kb] * h[p + (size_t) j * kb];
            if (!(s > 0)) return 1;
            const double d = std::sqrt(s);
            h[j + (size_t) j * kb] = d;
            for (int i = j + 1; i < kb; ++i) {
                double v = h[j + (size_t) i * kb];
                for (int p = 0; p < j; ++p) v -= h[p + (size_t) j * kb] * h[p + (size_t) i * kb];
                h[j + (size_t) i * kb] = v / d;
            }
        }
        CK(cudaMemcpy2D(dkk, size_t(n) * 8, h.data(), size_t(kb) * 8, size_t(kb) * 8, kb, cudaMemcpyHostToDevice));
        if (rest > 0) {
            double * const dkr = dA + k + (size_t) (k + kb) * n, * const drr = dA + (k + kb) + (size_t) (k + kb) * n;
            CB(cublasDtrsm(blas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, kb, rest, &one, dkk, n, dkr, n));
            CB(cublasDsyrk(blas(), CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, rest, kb, &mone, dkr, n, &one, drr, n));
        }
    }
    return 0;
}

// Z = A^-1 Z for the factor U of A [n][n] (potrf_upper) and k columns Z [n][k] (column major)
static int potrs_upper(const double * dU, int n, double * dZ, int k) {
    const double one = 1.0;
    CB(cublasDtrsm(blas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, k, &one, dU, n, dZ, n));
    CB(cublasDtrsm(blas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, &one, dU, n, dZ, n));
    return 0;
}

}  // namespace oqe

using namespace oqe;

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// The stream error of the channel r at the token t after a writer is G_rt = E_r . A_t + W_r . Ad_t + S_rt (E the rounding error of the rows, Ad = Aq - Av the distance
// of the inputs from the vanilla ones, S the distance the stream already has). The router that reads the stream (the norm weight folded into Rt, Rt [Ne][R]) sees
// Z_t = Rt G_t, and the experts of a token change when Z crosses the margin of its top-k, so their number goes with the amplitude of Z.
// The rows are searched at the same time and each can only answer an offset u_r of its pull by moving its error by -u_r (in the span of its inputs). The offset
// u_rt = Rt_r . mu_t makes the answers of all the rows, dG_r = -Rt_r' mu, the cheapest in sum dG^2 for the move  Z -> Z - S mu,  S = Rt Rt' (Ne x Ne): the least energy that
// takes Z to Z - d is d' S^-1 d. The condition Z = 0 is met by mu = S^-1 Z, the step of Newton of the linear model, in one move; there is no weight to choose between
// the energy and Z because the rows themselves refuse what costs them more than it gives: a move of a code is taken only when the exact energy of the row with the offset
// goes down. The weights of the channels are those of the router (a channel it does not read, |Rt_r| small, is not asked for anything), which a step scaled with
// 1 / |Rt_r|^2 would do.
// Co-fit with the reader: what the writers are to answer for is not Z but what the reader (the router fitted to its input, driver/router.cpp) leaves of the distance of the
// logits, left_t = W d_t + dW x_t, d the distance of the router input. The writer changes Z where it has to change the distance by -left_t, and the two are related by a scale
// of the token that is not known (the norm in front of the router), which is the ratio of their norms, c_t = |Z_t| / |W d_t|: the offset is  Rt' Sinv c_t left_t  (k_cofit_residual),
// and a token where Z and W d do not agree in sign is asked nothing.
// END mathematical exposition.
//
// A [T][n] float or A16 bf16: the quantized inputs; Ad [T][n] bf16 or null; W [R][n] the vanilla rows and E [R][n] their rounding error (W only with Ad); S [T][R] bf16
// or null; Rt [Ne][R]; Sinv [Ne][Ne] = (Rt Rt')^-1; drift, left [T][Ne] (the logits of d, and left) or null, both or none. stats[4]: the sum G^2, the sum Z^2 of the rows E,
// and with drift and left the tokens that have no offset and the sum of the squared cosines of Z and d of the others. out [T][R] bf16 = the offset Rt' Sinv Z, or Rt' Sinv c left
// (null: only the sums); S is the distance the stream already has, in the error G, and not in the offset (the offset is not clipped with it, optiq_slice.U)
extern "C" int optiq_router_pull(const float * A, const uint16_t * A16, const uint16_t * Ad, int64_t T, int n, const float * W, const float * E, int64_t R,
                                 const uint16_t * S, const float * Rt, int Ne, const float * Sinv, const float * drift, const float * left, uint16_t * out, double * stats, int device) {
    oq_device_guard lock(device);
    oq_cuda_allocations allocations;
    if ((!A == !A16) || !E || !Rt || !Sinv || !stats || T <= 0 || n <= 0 || R <= 0 || Ne <= 0 || (Ad && !W) || (!drift != !left)) return -2;
    CK(cudaSetDevice(device)); pool_setup(device);
    allocations.limit = workspace_bytes();
    if (!allocations.limit) return -2;
    // the bytes of a token of a chunk on the device: its inputs, the error of the stream and the distance it already has, the logits, the offsets, the logits of the distance
    const int64_t per_token = (4 + (A16 ? 2 : 0) + (Ad ? 6 : 0)) * int64_t(n) + ((S ? 6 : 4) + (out ? 6 : 0)) * R + (8 + (drift ? 12 : 0)) * int64_t(Ne);
    const int64_t tc_max = std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (size_t(384) << 20) / per_token));
    float *dE, *dW = nullptr, *dRt, *dSinv, *dA, *dAd = nullptr, *dG, *dZ, *dmu, *dY = nullptr;
    uint16_t * dS16 = nullptr, * dA16 = nullptr, * dAd16 = nullptr, * dout = nullptr;
    double * dstat;
    DA(dE, size_t(R) * n * 4); DA(dRt, size_t(Ne) * R * 4); DA(dSinv, size_t(Ne) * Ne * 4); DA(dA, size_t(tc_max) * n * 4);
    DA(dG, size_t(R) * tc_max * 4); DA(dZ, size_t(Ne) * tc_max * 4); DA(dmu, size_t(Ne) * tc_max * 4); DA(dstat, 4 * sizeof(double));
    CK(cudaMemcpy(dE, E, size_t(R) * n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dRt, Rt, size_t(Ne) * R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSinv, Sinv, size_t(Ne) * Ne * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dstat, 0, 4 * sizeof(double)));
    if (Ad) { DA(dW, size_t(R) * n * 4); DA(dAd, size_t(tc_max) * n * 4); DA(dAd16, size_t(tc_max) * n * 2); CK(cudaMemcpy(dW, W, size_t(R) * n * 4, cudaMemcpyHostToDevice)); }
    if (A16) DA(dA16, size_t(tc_max) * n * 2);
    if (S) DA(dS16, size_t(tc_max) * R * 2);
    if (out) { DA(dY, size_t(R) * tc_max * 4); DA(dout, size_t(tc_max) * R * 2); }
    float *dDrift = nullptr, *dLeft = nullptr, *dRS = nullptr;
    if (drift) { DA(dDrift, size_t(tc_max) * Ne * 4); DA(dLeft, size_t(tc_max) * Ne * 4); DA(dRS, size_t(Ne) * tc_max * 4); }
    const float one = 1.0f, zero = 0.0f;
    for (int64_t t0 = 0; t0 < T; t0 += tc_max) {
        const int tc = (int) std::min<int64_t>(tc_max, T - t0);
        if (A) CK(cudaMemcpy(dA, A + size_t(t0) * n, size_t(tc) * n * 4, cudaMemcpyHostToDevice));
        else { CK(cudaMemcpy(dA16, A16 + size_t(t0) * n, size_t(tc) * n * 2, cudaMemcpyHostToDevice)); k_widen_bf16<<<nblk(int64_t(tc) * n), 256>>>(dA16, dA, int64_t(tc) * n); }
        if (gemm_D(dA, tc, n, dE, R, dG, tc)) return -1;                                 // G = E A'
        if (Ad) {
            CK(cudaMemcpy(dAd16, Ad + size_t(t0) * n, size_t(tc) * n * 2, cudaMemcpyHostToDevice));
            k_widen_bf16<<<nblk(int64_t(tc) * n), 256>>>(dAd16, dAd, int64_t(tc) * n);
            if (gemm_D(dAd, tc, n, dW, R, dG, tc, 1.0f, 1.0f)) return -1;                // + W Ad'
        }
        if (S) {
            CK(cudaMemcpy(dS16, S + size_t(t0) * R, size_t(tc) * R * 2, cudaMemcpyHostToDevice));
            k_router_error<<<nblk(R * tc), 256>>>(dG, R, tc, dS16);
        }
        // Z [Ne][tc] = Rt [Ne][R] G [R][tc]  (column major: Z' = G' Rt')
        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, tc, Ne, (int) R, &one, dG, tc, dRt, (int) R, &zero, dZ, tc));
        k_sum_squares<<<256, 256>>>(dG, R * tc, dstat);
        k_sum_squares<<<64, 256>>>(dZ, int64_t(Ne) * tc, dstat + 1);
        if (!out) continue;
        // mu [Ne][tc] = Sinv Z, or Sinv c left
        if (drift) {
            CK(cudaMemcpy(dDrift, drift + size_t(t0) * Ne, size_t(tc) * Ne * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dLeft, left + size_t(t0) * Ne, size_t(tc) * Ne * 4, cudaMemcpyHostToDevice));
            k_cofit_residual<<<nblk(tc), 256>>>(dZ, Ne, tc, dDrift, dLeft, dRS, dstat + 2);
        }
        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, tc, Ne, Ne, &one, drift ? dRS : dZ, tc, dSinv, Ne, &zero, dmu, tc));
        // Y [R][tc] = Rt' mu  (column major: Y' = mu' Rt)
        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_T, tc, (int) R, Ne, &one, dmu, tc, dRt, (int) R, &zero, dY, tc));
        k_router_offset<<<nblk(R * tc), 256>>>(dY, R, tc, dout);
        CK(cudaMemcpy(out + size_t(t0) * R, dout, size_t(tc) * R * 2, cudaMemcpyDeviceToHost));
    }
    CK(cudaGetLastError());
    CK(cudaMemcpy(stats, dstat, 4 * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

// The fit of a router (driver/router.cpp): its logits on the inputs, the Gram matrix of the inputs, and the solutions with it. X [T][n] is A float or A16 bf16.

// out [T][E] = X M' (M [E][n]), over tiles of tokens
extern "C" int optiq_router_logits(const float * A, const uint16_t * A16, int64_t T, int n, const float * M, int E, float * out, int device) {
    oq_device_guard lock(device);
    oq_cuda_allocations allocations;
    if ((!A == !A16) || !M || !out || T <= 0 || n <= 0 || E <= 0) return -2;
    CK(cudaSetDevice(device)); pool_setup(device);
    allocations.limit = workspace_bytes();
    if (!allocations.limit) return -2;
    const int64_t per_token = (4 + (A16 ? 2 : 0)) * int64_t(n) + 4 * int64_t(E);
    const int64_t tc_max = std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (size_t(256) << 20) / per_token));
    float *dM, *dX, *dZ;
    uint16_t * dX16 = nullptr;
    DA(dM, size_t(E) * n * 4); DA(dX, size_t(tc_max) * n * 4); DA(dZ, size_t(tc_max) * E * 4);
    if (A16) DA(dX16, size_t(tc_max) * n * 2);
    CK(cudaMemcpy(dM, M, size_t(E) * n * 4, cudaMemcpyHostToDevice));
    const float one = 1.0f, zero = 0.0f;
    for (int64_t t0 = 0; t0 < T; t0 += tc_max) {
        const int tc = (int) std::min<int64_t>(tc_max, T - t0);
        if (load_rows(A, A16, t0, tc, n, dX, dX16)) return -1;
        // Z [tc][E] (column major [E][tc]) = M X'
        CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, E, tc, n, &one, dM, n, dX, n, &zero, dZ, E));
        CK(cudaMemcpy(out + size_t(t0) * E, dZ, size_t(tc) * E * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

// G [n][n] = sum_t s_t^2 x_t x_t' and C [E][n] = sum_t s_t^2 Wd_t x_t' (Wd [T][E]): the sums of every tile of 4096 tokens in float, of the tiles in double
extern "C" int optiq_router_gram(const float * A, const uint16_t * A16, int64_t T, int n, const float * s, const float * Wd, int E, double * G, double * C, int device) {
    oq_device_guard lock(device);
    oq_cuda_allocations allocations;
    if ((!A == !A16) || !s || !Wd || !G || !C || T <= 0 || n <= 0 || E <= 0) return -2;
    CK(cudaSetDevice(device)); pool_setup(device);
    allocations.limit = workspace_bytes();
    if (!allocations.limit) return -2;
    const int tc_max = (int) std::min<int64_t>(T, 4096);
    float *dX, *dW, *ds, *dGt, *dCt;
    uint16_t * dX16 = nullptr;
    double *dG, *dC;
    DA(dX, size_t(tc_max) * n * 4); DA(dW, size_t(tc_max) * E * 4); DA(ds, size_t(tc_max) * 4);
    DA(dGt, size_t(n) * n * 4); DA(dCt, size_t(E) * n * 4); DA(dG, size_t(n) * n * 8); DA(dC, size_t(E) * n * 8);
    if (A16) DA(dX16, size_t(tc_max) * n * 2);
    CK(cudaMemset(dG, 0, size_t(n) * n * 8)); CK(cudaMemset(dC, 0, size_t(E) * n * 8));
    const float one = 1.0f, zero = 0.0f;
    for (int64_t t0 = 0; t0 < T; t0 += tc_max) {
        const int tc = (int) std::min<int64_t>(tc_max, T - t0);
        if (load_rows(A, A16, t0, tc, n, dX, dX16)) return -1;
        CK(cudaMemcpy(dW, Wd + size_t(t0) * E, size_t(tc) * E * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds, s + t0, size_t(tc) * 4, cudaMemcpyHostToDevice));
        k_scale_rows<<<nblk(int64_t(tc) * n), 256>>>(dX, ds, tc, n);
        k_scale_rows<<<nblk(int64_t(tc) * E), 256>>>(dW, ds, tc, E);
        // Gt [n][n] = Xs' Xs, Ct [E][n] (column major [n][E]) = Xs' Ws
        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_T, n, n, tc, &one, dX, n, dX, n, &zero, dGt, n));
        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_T, n, E, tc, &one, dX, n, dW, E, &zero, dCt, n));
        k_add_to_double<<<nblk(int64_t(n) * n), 256>>>(dG, dGt, int64_t(n) * n);
        k_add_to_double<<<nblk(int64_t(E) * n), 256>>>(dC, dCt, int64_t(E) * n);
    }
    CK(cudaGetLastError());
    CK(cudaMemcpy(G, dG, size_t(n) * n * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(C, dC, size_t(E) * n * 8, cudaMemcpyDeviceToHost));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

// Z [k][n] = B G^-1 for the rows B [k][n] and the symmetric positive G [n][n]. 1: G is not positive
extern "C" int optiq_router_solve(const double * G, int n, const double * B, int k, double * Z, int device) {
    oq_device_guard lock(device);
    oq_cuda_allocations allocations;
    if (!G || !B || !Z || n <= 0 || k <= 0) return -2;
    CK(cudaSetDevice(device)); pool_setup(device);
    allocations.limit = workspace_bytes();
    if (!allocations.limit) return -2;
    double *dG, *dZ;
    DA(dG, size_t(n) * n * 8); DA(dZ, size_t(k) * n * 8);
    CK(cudaMemcpy(dG, G, size_t(n) * n * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dZ, B, size_t(k) * n * 8, cudaMemcpyHostToDevice));
    if (const int rc = potrf_upper(dG, n)) return rc;
    if (potrs_upper(dG, n, dZ, k)) return -1;                                          // G Z' = B' (column major [n][k])
    CK(cudaMemcpy(Z, dZ, size_t(k) * n * 8, cudaMemcpyDeviceToHost));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}
