// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Small kernels on rows, tokens and the unpacked state: error rows, copies, gathers, scatters, the final D of a row chunk.

#include "common.cuh"

namespace oqe {

// e = x_hat - x, optionally packed from the global rows in rowmap
__global__ void k_err(const float * X, int n, oq_fmt F, int64_t total, stp s, float * E, const int * rowmap = nullptr) {
    const int QK = F.qk;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = rowmap ? rowmap[i / n] : i / n;
    const int l = (int) (i % n);
    const int nsb = n >> F.sbs;
    E[i] = recon(F, s.q + row * n, s.ls + row * nsb, s.lm + row * nsb, s.d + row * (n / QK), s.dm + row * (n / QK), l) - X[row * n + l];
}

// Binary Hard-Concrete gate (Louizos et al., arXiv:1712.01312). Recreate the
// same uniform draw in the forward and backward passes from the weight and step.
static __device__ float tq_hc_sigmoid(float logit, uint64_t index, int step) {
    uint32_t bits = uint32_t(index) ^ (uint32_t(index >> 32) * 0x9e3779b9u) ^ (uint32_t(step) * 0x85ebca6bu);
    bits ^= bits >> 16;
    bits *= 0x7feb352du;
    bits ^= bits >> 15;
    bits *= 0x846ca68bu;
    bits ^= bits >> 16;
    const float u = (float(bits >> 9) + 0.5f) * 0x1p-23f;
    const float s = 1.5f * (logit + logf(u) - log1pf(-u)); // temperature 2/3
    return 1.0f / (1.0f + expf(-s));
}

// Keep the sign of an active trit. An inactive trit takes the sign of its
// source weight in the coordinate system of the (possibly negative) FP16 scale.
static __device__ int tq_hc_sign(float x, uint8_t code, float scale) {
    return code == 1 ? (signbit(x) == signbit(scale) ? 1 : -1) : (code < 1 ? -1 : 1);
}

__global__ void k_tq_hc_sample(const float * x, const uint8_t * codes, const __half * scales, int64_t count, uint64_t offset,
                              int step, float * logits, float * error) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (step == 0) logits[i] = codes[i] == 1 ? -1.0f : 1.0f;
    const float scale = __half2float(scales[i / 256]);
    const float sigmoid = tq_hc_sigmoid(logits[i], offset + i, step);
    const float gate = fminf(fmaxf(1.2f * sigmoid - 0.1f, 0.0f), 1.0f);
    error[i] = (scale * tq_hc_sign(x[i], codes[i], scale)) * gate - x[i];
}

__global__ void k_tq_hc_update(const float * x, const uint8_t * codes, const __half * scales, int64_t count, uint64_t offset,
                              int step, const float * gradient, const float * pull, float * logits, float2 * moments) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float scale = __half2float(scales[i / 256]);
    const float sigmoid = tq_hc_sigmoid(logits[i], offset + i, step);
    const float stretched = 1.2f * sigmoid - 0.1f;
    const float dz = stretched > 0.0f && stretched < 1.0f ? 1.8f * sigmoid * (1.0f - sigmoid) : 0.0f;
    const float g = (gradient[i] + (pull ? pull[i] : 0.0f)) * (scale * tq_hc_sign(x[i], codes[i], scale)) * dz;
    float2 m = step == 0 ? make_float2(0.0f, 0.0f) : moments[i];
    if (!isfinite(g)) { moments[i] = m; return; }
    // RMS-normalized momentum on the gate logits.
    m.x = 0.9f * m.x + 0.1f * g;
    m.y = 0.99f * m.y + 0.01f * g * g;
    moments[i] = m;
    logits[i] = fminf(fmaxf(logits[i] - 0.2f * m.x / (sqrtf(m.y) + 1e-12f), -8.0f), 8.0f);
}

__global__ void k_tq_hc_harden(const float * x, const __half * scales, int64_t count, const float * logits, uint8_t * codes) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float scale = __half2float(scales[i / 256]);
    // The deterministic stretched sigmoid crosses 1/2 at logit zero.
    codes[i] = logits[i] > 0.0f && scale != 0.0f ? 1 + tq_hc_sign(x[i], codes[i], scale) : 1;
}

// the rows with mask[row] set are copied from src to dst: one launch instead of five copies per row
__global__ void k_copy_rows(const uint8_t * mask, int n, int nsb, int QK, stp dst, stp src) {
    const int row = blockIdx.x;
    if (!mask[row]) return;
    const int nb = n / QK;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst.q[(size_t) row * n + i] = src.q[(size_t) row * n + i];
    for (int i = threadIdx.x; i < nsb; i += blockDim.x) {
        dst.ls[(size_t) row * nsb + i] = src.ls[(size_t) row * nsb + i];
        dst.lm[(size_t) row * nsb + i] = src.lm[(size_t) row * nsb + i];
    }
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        dst.d[(size_t) row * nb + i]  = src.d[(size_t) row * nb + i];
        dst.dm[(size_t) row * nb + i] = src.dm[(size_t) row * nb + i];
    }
}

// D (rc x T, rows of one launch) <- c_t D + group[row][tok_t]; row r of the launch is group row rowmap[r] or row0 + r
__global__ void k_finish(float * D, int64_t T, int64_t rc, const float * c, const float * G, const int32_t * tok, int64_t TA,
                         const int * rowmap, int64_t row0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    float v = D[i];
    if (c) v *= c[t];
    if (G) {
        const int64_t grow = rowmap ? rowmap[r] : row0 + r;
        v += G[grow * TA + tok[t]];
    }
    D[i] = v;
}

// G[row0 + r][tok_t] += alpha c_t B[r][t]
__global__ void k_scatter_add(float * G, int64_t TA, const int32_t * tok, const float * B, int64_t T, int64_t rc, int64_t row0,
                              const float * c, float alpha) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    float v = B[i] * alpha;
    if (c) v *= c[t];
    G[(row0 + r) * TA + (tok ? tok[t] : t)] += v;
}

// dst[r][t] = G[row0 + r][tok_t]
__global__ void k_gather_grp(float * dst, const float * G, int64_t TA, const int32_t * tok, int64_t T, int64_t rc, int64_t row0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    dst[i] = G[(row0 + r) * TA + tok[t]];
}

__global__ void k_mark(uint8_t * mask, const int32_t * tok, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) mask[tok[i]] = 1;
}

__global__ void k_gather_rows(float * dst, const float * src, const int * rows, int64_t rc, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rc * n) dst[i] = src[(int64_t) rows[i / n] * n + i % n];
}

__global__ void k_scale_rows_by(float * W, int64_t T, int64_t R, const float * c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * R) return;
    W[i] *= c[i % T];
}

// flag[r] = 1 when some token of the slice has |D| above t of its row (row r of the launch is rowmap[r])
__global__ void k_slice_violators(const float * D, int64_t T, const int * rowmap, const float * tvec, uint8_t * flag) {
    __shared__ int any;
    if (threadIdx.x == 0) any = 0;
    __syncthreads();
    const float t = tvec[rowmap[blockIdx.x]];
    const float * d = D + (size_t) blockIdx.x * T;
    for (int64_t i = threadIdx.x; i < T; i += blockDim.x) if (fabsf(d[i]) > t) any = 1;
    __syncthreads();
    if (threadIdx.x == 0) flag[blockIdx.x] = (uint8_t) any;
}

__global__ void k_square(const float * a, float * b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] * a[i];
}

__global__ void k_scale_copy(float * dst, const float * src, int64_t T, int n, const float * c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * n) dst[i] = src[i] * c[i / n];
}

}  // namespace oqe
