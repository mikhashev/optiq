// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The vanilla reference of a stage and the distance of the carried stream from it where a tensor writes into the stream (the pull of the writers).
#include "internal.h"

// The vanilla reference of the stage being run (optiq_run_stage_buffered sets it, null without): the dumps of the same nodes taken on the bf16 model
// from the stream it would have without the quantization of the layers before this one, in bf16
const optiq_dumps * g_ref = nullptr;

// any dump of the reference by name (the router weights and the gate of the shared expert are small and stay in float)
std::shared_ptr<optiq_dump> ref_find(const std::string & name) {
    if (!g_ref) return nullptr;
    const auto it = g_ref->mem.find(name);
    return it == g_ref->mem.end() ? nullptr : it->second;
}

// the dump of a node of the reference in bf16 (padded to `width` like the dump it is paired with), null when the reference has none
std::shared_ptr<optiq_dump> ref_dump(const std::string & name, int64_t width) {
    auto d = ref_find(name);
    if (!d || !d->half) return nullptr;
    if (width > 0) pad_dump(*d, width);
    return d;
}

// A minus the input of the same tensor on the vanilla stream, row for row, in bf16: the difference is small against the activations, and the
// engine reads it in tiles and widens it on the device (null: no reference for it, the tensor is fitted as before)
std::shared_ptr<const optiq_buffer<uint16_t>> make_delta(const optiq_dump & dq, const std::string & name) {
    const auto dv = ref_dump(name, dq.C);
    if (!dv) return nullptr;
    if (dv->C != dq.C || dv->values() != dq.rows_values()) {
        fprintf(stderr, "%s: the vanilla reference has %zu values of width %lld, the dump %zu of width %lld: the tensor is fitted without the pull\n",
                name.c_str(), dv->values(), (long long) dv->C, dq.rows_values(), (long long) dq.C);
        return nullptr;
    }
    if (dv->delta.size() != dq.rows_values()) {
        fprintf(stderr, "%s: no complete paired FP32 input difference: the tensor is fitted without the pull\n", name.c_str());
        return nullptr;
    }
    return std::shared_ptr<const optiq_buffer<uint16_t>>(dv, &dv->delta);
}

// The distance of the carried stream from the vanilla one at the place where the tensor writes into it, [T][R] in bf16, R the output width of the
// tensor (null: the tensor does not close a block or the distance is not known there). The tensor that closes the attention (convolution) block
// writes where the stream entered the layer; the one that closes the feed-forward block (the dense down projection, the MoE group) where it was after
// the attention block, which the capture took from the graph on both streams.
// With hyper-connections the stream is hc channels sets wide and the block output y is written into every one of them with a weight w_s of its own
// after the block it is d_s + wq_s D + (wq_s-wv_s)y. Fold both the incoming drift and the injection-weight error into S so that the energy is
// W2 (D+S)^2 + const. W2's token weighting is not included in the search. `y` is the reference block output, before scatter.
template<class Get>
static std::shared_ptr<const optiq_buffer<uint16_t>> fold_streams(Get && get, int64_t C, int64_t R, int64_t T,
    const optiq_dump * w, const optiq_dump * v = nullptr, const optiq_dump * y = nullptr) {
    auto s = std::make_shared<optiq_buffer<uint16_t>>();
    s->resize_uninitialized((size_t) (T * R));
    uint16_t * o = s->data();
    if (!w) {
        par_for(T * R, [&](int64_t i0, int64_t i1) { for (int64_t i = i0; i < i1; ++i) o[i] = float_to_bf16(get(i / R, i % R)); }, 1 << 16);
        return s;
    }
    const int64_t hc = C / R;
    par_for(T, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            const float * ws = w->X.data() + t * hc;
            const float * vs = v->X.data() + t * hc;
            const optiq_residual::scatter scatter(ws, vs, hc);
            for (int64_t r = 0; r < R; ++r) {
                o[t * R + r] = float_to_bf16(scatter.correction([&](int64_t k) { return get(t, k * R + r); }, y->X[t * R + r]));
            }
        }
    }, 16);
    return s;
}

// the weights of block k (0: attention, 1: feed-forward) of the quantized model, when the streams are hc wide
static const optiq_dump * hc_weights(const optiq_dumps & D, int k, int64_t C, int64_t R, int64_t T) {
    if (C % R != 0) return nullptr;
    const auto it = D.mem.find("hc_post_w." + std::to_string(k));
    if (it == D.mem.end() || it->second->X.size() != (size_t) (T * (C / R))) return nullptr;
    return it->second.get();
}

static bool hc_reference(int k, int64_t C, int64_t R, int64_t T, const optiq_dump * & v, const optiq_dump * & y) {
    if (C == R && g_arch->hc_weight_node.empty()) return true;
    if (!g_ref) return false;
    v = hc_weights(*g_ref, k, C, R, T);
    const auto output = ref_find("hc_block_out." + std::to_string(k));
    y = output.get();
    return v && y && !y->half && y->C == R && y->X.size() == (size_t) (T * R);
}

static std::shared_ptr<const optiq_buffer<uint16_t>> drift_attn(const optiq_dumps & D, int64_t R, int64_t T, const std::string & name);

// Paired base snapshots include PLE and, for mHC, the independently evaluated
// comb matrices. Layer-entry drift alone is not in this insertion-point frame.
static std::shared_ptr<const optiq_buffer<uint16_t>> drift_hc(const optiq_dumps & D, int k, int64_t R, int64_t T) {
    if (D.hc_drift && D.hc_drift_k == k && D.hc_drift->size() == size_t(T) * size_t(R)) return D.hc_drift;       // made by groups of batches as it was captured
    const std::string name = "hc_residual." + std::to_string(k);
    const auto q = D.mem.find(name);
    const auto v = ref_find(name);
    if (R <= 0 || T <= 0 || q == D.mem.end() || q->second->half || !v || !v->half) return nullptr;
    const int64_t C = q->second->C;
    if (C < R || C % R || v->C != C || q->second->X.size() != (size_t) (T * C) || v->delta.size() != q->second->X.size()) return nullptr;
    const optiq_dump * w = hc_weights(D, k, C, R, T), * vw = nullptr, * y = nullptr;
    if (!w || !hc_reference(k, C, R, T, vw, y)) return nullptr;
    const uint16_t * b = v->delta.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

// The distance of block k for the T tokens of a group of the batches of the sample (the layer driver calls this between its captures, when no stage runs, so the
// reference global is its to set)
std::shared_ptr<const optiq_buffer<uint16_t>> optiq_hc_drift(const optiq_dumps & quantized, const optiq_dumps & vanilla, int k, int64_t R, int64_t T) {
    const optiq_dumps * const saved = g_ref;
    g_ref = &vanilla;
    struct restore { const optiq_dumps * p; ~restore() { g_ref = p; } } guard{saved};
    return drift_hc(quantized, k, R, T);
}

std::shared_ptr<const optiq_buffer<uint16_t>> drift_mid(const optiq_dumps & D, int64_t R, int64_t T, const std::string & name) {
    if (g_arch->ffn_at_entry) return drift_attn(D, R, T, name);
    if (!g_arch->hc_weight_node.empty()) return drift_hc(D, 1, R, T);
    if (!g_ref) return nullptr;
    const auto q = D.mem.find("stream_mid");
    const auto v = ref_find("stream_mid");
    if (q == D.mem.end() || q->second->half || !v || !v->half) return nullptr;
    const int64_t C = q->second->C;
    if (C < R || v->C != C || q->second->X.size() != (size_t) (T * C) || v->delta.size() != q->second->X.size()) return nullptr;
    const optiq_dump * w = hc_weights(D, 1, C, R, T);
    const optiq_dump * vw = nullptr, * y = nullptr;
    if ((C != R && !w) || !hc_reference(1, C, R, T, vw, y)) return nullptr;
    if (C == R && !w) return std::shared_ptr<const optiq_buffer<uint16_t>>(v, &v->delta);
    const uint16_t * b = v->delta.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

// the distance the stream entered the layer with (the block output is written into the stream there)
static std::shared_ptr<const optiq_buffer<uint16_t>> drift_attn(const optiq_dumps & D, int64_t R, int64_t T, const std::string & name) {
    if (!g_arch->hc_weight_node.empty()) return drift_hc(D, 0, R, T);
    if (!g_arch->entry_node.empty()) {
        // the attention writer writes onto a base of its own (the stream before the layer's mix and controls): its distance (in
        // a looped core, at the last visit: the summed output of the visits takes back what is left there). A block start has no such base (the earlier stream joins the mixed blocks and is not written onto): it
        // takes back nothing, which is known from the layer index, not from a capture that happens to be missing
        const std::shared_ptr<const optiq_dump> e = ref_find("stream_entry");
        int layer = -1;
        if (name.size() > 4 && name.compare(0, 4, "blk.") == 0) layer = atoi(name.c_str() + 4);
        const int bs = g_block_size;
        const bool block_start = layer >= 0 && bs > 0 && layer % bs == 0;
        if (e) {
            if (e->half && e->C == R && e->delta.size() == (size_t) (T * R)) return std::shared_ptr<const optiq_buffer<uint16_t>>(e, &e->delta);
            throw std::runtime_error(name + ": the attention base was captured with another shape than the tensor (" + std::to_string(e->C) + " x " +
                                     std::to_string(e->delta.size() / (size_t) std::max<int64_t>(1, e->C)) + ", the tensor " + std::to_string(R) + " x " + std::to_string(T) + ")");
        }
        if (!block_start) throw std::runtime_error(name + ": the attention base of the layer was not captured (layer " + std::to_string(layer) + ", block size " + std::to_string(bs) + ")");
        return nullptr;
    }
    const std::shared_ptr<const optiq_dump> d = ref_find("stream_drift");
    if (!d && g_ref) {
        // The first layer can have zero entry drift but already changed HC weights.
        const auto weights = D.mem.find("hc_post_w.0");
        if (weights == D.mem.end() || T <= 0 || weights->second->X.size() % T) return nullptr;
        const int64_t C = (int64_t) (weights->second->X.size() / T) * R;
        const optiq_dump * w = hc_weights(D, 0, C, R, T), * vw = nullptr, * y = nullptr;
        if (!w || !hc_reference(0, C, R, T, vw, y)) return nullptr;
        return fold_streams([](int64_t, int64_t) { return 0.0f; }, C, R, T, w, vw, y);
    }
    if (!d || !d->half || d->C < R || d->Xh.size() != (size_t) (T * d->C)) return nullptr;
    if (d->C == R) return std::shared_ptr<const optiq_buffer<uint16_t>>(d, &d->Xh);
    const optiq_dump * w = hc_weights(D, 0, d->C, R, T);
    const optiq_dump * vw = nullptr, * y = nullptr;
    if (!w || !hc_reference(0, d->C, R, T, vw, y)) return nullptr;
    const int64_t C = d->C;
    const uint16_t * b = d->Xh.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

// Express a residual-stream distance in the raw writer's output units. A constant
// residual multiplier scales the complete energy by gain^2, leaving its minimizer unchanged.
// A writer behind a causal convolution with a residual tap takes back, per channel, what the convolution spreads over
// the next K positions: the fold is the ggml convolution itself (the adjoint window), on the device of the stage
// (optiq_conv::fold); the sequences (g_seq_len tokens) are folded separately
static std::shared_ptr<const optiq_buffer<uint16_t>> fold_conv_writer(std::shared_ptr<const optiq_buffer<uint16_t>> drift,
                                                                      const optiq_dumps::conv_geometry & conv, int64_t R, int64_t T) {
    if (!drift) return nullptr;
    if (conv.K <= 0 || conv.channels != R || (int64_t) conv.taps.size() != conv.K * R || g_seq_len <= 0 || T % g_seq_len || drift->size() != size_t(T * R)) throw std::runtime_error("invalid convolution fold geometry");
    auto s = std::make_shared<optiq_buffer<uint16_t>>();
    s->resize_uninitialized((size_t) (T * R));
    const std::unique_ptr<std::remove_pointer_t<ggml_backend_t>, decltype(&ggml_backend_free)>
        backend(ggml_backend_cuda_init(std::max(0, g_device)), ggml_backend_free);
    if (!backend || !optiq_conv::fold{backend.get()}(drift->data(), conv.taps.data(), R, conv.K, g_seq_len, T, s->data())) {
        throw std::runtime_error("convolution fold failed on device " + std::to_string(g_device));
    }
    return s;
}

void require_finite_exit_drift(const optiq_buffer<uint16_t> & drift) {
    for (const uint16_t h : drift)
        if ((h & 0x7f80u) == 0x7f80u)
            throw std::runtime_error("non-finite BF16 writer drift");
}

std::shared_ptr<const optiq_buffer<uint16_t>> writer_units(std::shared_ptr<const optiq_buffer<uint16_t>> drift,
                                                               const optiq_dumps & D, const std::string & name, int64_t R, int64_t T) {
    if (drift && (R <= 0 || T <= 0 || drift->size() != size_t(R)*size_t(T))) throw std::runtime_error("writer drift geometry mismatch: " + name);
    const auto conv = D.writer_conv.find(name);
    if (drift && conv != D.writer_conv.end()) {
        drift = fold_conv_writer(drift, conv->second, R, T);
    }
    const auto gain = D.writer_gain.find(name);
    if (!drift) return nullptr;
    if (gain == D.writer_gain.end() || gain->second == 1) {
        require_finite_exit_drift(*drift);
        return drift;
    }
    if (!std::isfinite(gain->second) || gain->second == 0) return nullptr;
    auto scaled = std::make_shared<optiq_buffer<uint16_t>>(); scaled->resize_uninitialized(drift->size());
    uint16_t * out = scaled->data();
    par_for((int64_t) drift->size(), [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) out[i] = float_to_bf16(bf16_to_float((*drift)[i]) / gain->second);
    }, 1 << 16);
    require_finite_exit_drift(*scaled);
    return scaled;
}

std::shared_ptr<const optiq_buffer<uint16_t>> make_drift(const optiq_dumps & D, const std::string & name, int64_t R, int64_t T) {
    if (D.exit_drift) { if (D.exit_drift->size()!=size_t(R*T)) throw std::runtime_error("coadaptation drift shape mismatch"); return writer_units(D.exit_drift,D,name,R,T); }
    if (!g_ref) return nullptr;
    auto matches = [&](const std::vector<std::string> & writers) {
        for (const auto & w : writers) {
            const std::string suffix = "." + w + ".weight";
            if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) return true;
        }
        return false;
    };
    if (matches(g_arch->attention_writers)) return writer_units(drift_attn(D, R, T, name), D, name, R, T);
    return matches(g_arch->feedforward_writers) ? writer_units(drift_mid(D, R, T, name), D, name, R, T) : nullptr;
}

// 1 on the first token of every sequence of a dump of T tokens (the rows `rows` of it when given), null without a sequence length
std::shared_ptr<const optiq_buffer<uint8_t>> first_tokens(int64_t T, const std::vector<int64_t> * rows, int sequence_length) {
    const int seq = sequence_length ? sequence_length : g_seq_len;
    if (seq <= 0) return nullptr;
    auto f = std::make_shared<optiq_buffer<uint8_t>>(rows ? rows->size() : (size_t) T, 0);
    for (size_t i = 0; i < f->size(); ++i) (*f)[i] = ((rows ? (*rows)[i] : (int64_t) i) % seq) == 0;
    return f;
}
