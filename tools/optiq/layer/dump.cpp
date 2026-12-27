// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// A node of the graph into a dump of the stage: the rows of the inputs, the routing, the folded visits of a looped core.
#include "internal.h"

// Append canonical token/group rows. A paired half capture retains BF16(Aq-Av) only;
// an unpaired reference (including MoE inputs) retains BF16 Av for its own routing.
void dump_node(const std::string & key, const ggml_tensor * a, bool half, int64_t g2, int64_t g3, int64_t token_stride,
               int64_t width) {
    int & n_seen = C.seen[key];
    if (n_seen >= C.visits) {
        return;
    }
    ++n_seen;
    auto & d = C.D->mem[key];
    if (!d) {
        d = std::make_shared<optiq_dump>();
        d->C = width > 0 ? width : a->ne[0];
        d->ne1 = a->ne[1];
        d->half = half;
        d->segmented_reference = half && token_stride > 1 && !C.paired;
    }
    const optiq_capture_layout layout(*a, g2, g3);
    const size_t old = d->captured, elements = layout.elements();
    // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
    // a folded writer: its inputs are summed over the visits (the errors of the visits add up at the exit of the core); the base
    // it writes onto is the one of the last visit, which holds what the earlier visits left: what the summed output takes back
    // END mathematical exposition.
    const bool base = key == "stream_mid" || key == "stream_entry";
    if (C.fold_dense || (C.fold_group && base)) {
        if (d->C <= 0) throw std::runtime_error("invalid dense loop fold width: " + key);
        if (g2 != 1 || g3 != 1 || token_stride > 1 || !C.out_count || elements % C.out_count)
            throw std::runtime_error("invalid dense loop fold layout: " + key);
        const size_t per_seq = elements / C.out_count;
        if (per_seq % d->C || C.out_first > SIZE_MAX / per_seq || C.out_count > SIZE_MAX / per_seq - C.out_first)
            throw std::runtime_error("invalid dense loop fold extent: " + key);
        if (base && n_seen < C.visits) return;
        const size_t offset = C.out_first * per_seq;
        const bool first = base || n_seen == 1;
        d->captured = offset + elements;
        d->sequence_length = int(per_seq / d->C);
        // the rows of a visit (first: they start the sum of the batch) into the dump
        auto rows_into = [d, layout, offset, elements](bool first) {
            return [d, layout, offset, elements, first](const void * src) {
                if (first) {
                    if (d->X.size() != offset) throw std::runtime_error("noncontiguous dense loop fold");
                    d->X.resize_uninitialized(offset + elements);
                } else if (d->X.size() != offset + elements) throw std::runtime_error("dense loop fold visit shape changed");
                optiq_owned_array<float> packed;
                const float * v = static_cast<const float *>(src);
                if (!layout.direct) {
                    packed = optiq_owned_array<float>(elements);
                    layout.pack(packed.data(), src, 0, size_t(layout.rows()));
                    v = packed.data();
                }
                float * dst = d->X.data() + offset;
                par_range(elements, [&](size_t b, size_t e) {
                    for (size_t i = b; i < e; ++i) { if (first) dst[i] = v[i]; else dst[i] += v[i]; }
                });
            };
        };
        // the inputs of a folded writer on a GPU, as one block: summed over the visits on the device, and the sum of the batch goes
        // to the host once (not once per visit)
        const int device = !base && layout.direct && C.visits > 1 && a->type == GGML_TYPE_F32 ? tensor_device(a) : -1;
        if (device >= 0) {
            const std::string sum = key + "#" + std::to_string(reinterpret_cast<uintptr_t>(d.get()));
            C.writer->add(sum, a->data, device, ggml_nbytes(a), n_seen == 1, [&](void * acc, const void * src, cudaStream_t st) {
                if (optiq_device_accumulate(static_cast<float *>(acc), static_cast<const float *>(src), (int64_t) elements, st))
                    throw std::runtime_error("device sum of the visits of " + key);
            });
            if (n_seen == C.visits) C.writer->snapshot_sum(sum, rows_into(true));
            return;
        }
        snapshot_tensor(a, rows_into(first));
        return;
    }
    if (g2 * g3 > 1) {
        d->nu = 1;
        d->slot_routing = true;
        const size_t offset = d->ids.size();
        d->ids.resize(offset + (size_t) layout.rows());
        for (int64_t i = 0; i < layout.rows(); ++i) d->ids[offset + i] = (int32_t) (i % layout.groups());
    }
    d->token_stride = token_stride > 0 ? token_stride : layout.groups();
    if (C.out_count) {
        const int64_t tokens = layout.rows() / d->token_stride;
        const int length = tokens % C.out_count ? -1 : (int) (tokens / C.out_count);
        if (!old) d->sequence_length = length;
        else if (d->sequence_length != length) d->sequence_length = -1;
    }
    if (elements > SIZE_MAX - old) throw std::length_error("capture append overflow");
    const size_t visits = size_t(std::max(1, C.visits));
    // What a capture by groups of batches keeps only for its group (the float rows of the quantized run, which are compressed when the group is done, and the
    // streams of the hyper-connections, whose distance is made for the group) is reserved for the group; what it keeps (the vanilla rows) for the whole capture
    const size_t group = C.group_batches ? C.group_batches : C.n_batches;
    const bool hc_key = key.compare(0, 3, "hc_") == 0;
    const bool weight_input = key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0;
    const size_t batches = hc_key ? group : C.n_batches;                                                        // (the vanilla rows of what is kept)
    const size_t batches_x = hc_key || (C.compress_groups && weight_input) ? group : C.n_batches;              // (the float rows: only the group's, when it is compressed or dropped)
    if (batches > SIZE_MAX / visits || batches_x > SIZE_MAX / visits || elements > SIZE_MAX / (std::max(batches, batches_x) * visits)) throw std::length_error("capture reservation overflow");
    const size_t reserve = elements * batches * visits, reserve_x = elements * batches_x * visits;
    d->captured += elements;
    std::shared_ptr<const optiq_dump> paired;
    const auto * pairs = key == "stream_mid" || key == "stream_entry" || key.compare(0, 12, "hc_residual.") == 0 ? C.paired_stream : C.paired;
    if (half && pairs) {
        const auto it = pairs->mem.find(key);
        if (it != pairs->mem.end()) paired = it->second;
    }
    if (!old && half) d->delta_only = paired != nullptr;
    snapshot_tensor(a,
        [d, paired, layout, old, elements, reserve, reserve_x](const void * src) {
            if (d->half) {
                optiq_owned_array<float> packed;
                const float * values = static_cast<const float *>(src);
                if (!layout.direct) {
                    packed = optiq_owned_array<float>(elements);
                    layout.pack(packed.data(), src, 0, (size_t) layout.rows());
                    values = packed.data();
                }
                optiq_reference::append(*d, paired.get(), values, old, elements, reserve,
                    [](size_t count, auto && fn) { par_range(count, fn); });
                return;
            }
            const size_t rel = old - d->x_base;                   // (the rows before the group were compressed: X starts at x_base)
            if (!rel) d->X.reserve(reserve_x);
            d->X.resize_uninitialized(rel + elements);
            float * dst = d->X.data() + rel;
            if (layout.direct) optiq_parallel_copy(dst, src, elements * sizeof(float));
            else par_range((size_t) layout.rows(), [&](size_t b, size_t e) { layout.pack(dst, src, b, e); }, 256);
        });
}

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// For each physical token and expert, sum the expert input weighted by the
// routing coefficient over every visit and slot that selects that expert.
// END mathematical exposition.
// Each batch owns a sparse union of (physical token, expert) rows. No visit axis.
void fold_route(int visit, const std::string & name) {
    auto & p = C.pending.at(visit);
    if (p.x.empty() || p.c.empty()) return;
    if (!C.out_count || !C.out_tokens || C.out_count > SIZE_MAX / C.out_tokens)
        throw std::runtime_error("invalid folded batch geometry");
    const size_t nt = C.out_count * C.out_tokens;
    if (p.tokens <= 0 || size_t(p.tokens) != nt || p.slots <= 0 ||
        p.coeff_tokens != p.tokens || p.coeff_slots != p.slots ||
        size_t(p.slots) > SIZE_MAX / nt || p.ids.size() != nt * size_t(p.slots))
        throw std::runtime_error("folded routing geometry mismatch");
    if (p.ids.size() != p.c.size() || p.width <= 0 ||
        size_t(p.width) > SIZE_MAX / p.ids.size() || p.x.size() != p.ids.size() * size_t(p.width))
        throw std::runtime_error("invalid folded expert capture");
    auto & d = C.D->mem[name];
    if (!d) { d = std::make_shared<optiq_dump>(); d->C = p.width; d->nu = 1; d->slot_routing = true; }
    if (d->C != p.width) throw std::runtime_error("expert width changed");
    const size_t nu = size_t(p.slots);
    const size_t width = size_t(p.width);
    const float * x = static_cast<const optiq_buffer<float> &>(p.x).data();
    const float * c = static_cast<const optiq_buffer<float> &>(p.c).data();
    // Resolve sparse rows on the capture thread: append and mutable data()
    // may allocate or detach storage. Workers only touch stable payload pointers.
    // Keep all slots of a token together, including duplicate expert IDs.
    const size_t tile_tokens = std::max<size_t>(1, 4096 / nu);
    const size_t min_tokens = std::max<size_t>(1, (size_t(1) << 16) / (nu * width));
    std::vector<float *> destinations(std::min(nt, tile_tokens) * nu);
    for (size_t t0 = 0; t0 < nt; ) {
        const size_t count = std::min(tile_tokens, nt - t0);
        for (size_t j = 0; j < count * nu; ++j) {
            const size_t i = t0 * nu + j;
            const size_t token = C.out_first * C.out_tokens + i / nu;
            if (token > INT32_MAX || p.ids[i] < 0) throw std::runtime_error("loop routing index overflow");
            auto & expert = d->experts[p.ids[i]];
            const uint64_t key = (uint64_t(uint32_t(token)) << 32) | uint32_t(p.ids[i]);
            auto ins = C.route_rows.try_emplace(key, expert.tokens.size());
            destinations[j] = ins.second ? expert.append(int32_t(token), width) : expert.row(ins.first->second, width);
        }
        par_range(count, [&](size_t b, size_t e) {
            for (size_t j = b * nu; j < e * nu; ++j) {
                const size_t i = t0 * nu + j;
                float * dst = destinations[j];
                const float * src = x + i * width;
                const float weight = c[i];
                for (size_t k = 0; k < width; ++k) dst[k] += weight * src[k];
            }
        }, min_tokens);
        t0 += count;
    }
    C.pending.erase(visit);
}

// the router's choice of every token of the batch, compact [tokens][n_used]
void dump_ids(const std::string & key, const ggml_tensor * ids) {
    auto & d = C.D->mem[key];
    const optiq_buffer<uint8_t> b = raw(ids);
    const int64_t nu = ids->ne[0], nt = ids->ne[1];
    d->nu = nu;
    const size_t old = d->ids.size();
    d->ids.resize(old + (size_t) (nu * nt));
    for (int64_t t = 0; t < nt; ++t) {
        for (int64_t k = 0; k < nu; ++k) {
            d->ids[old + t * nu + k] = *(const int32_t *) (b.data() + t * ids->nb[1] + k * ids->nb[0]);
        }
    }
}

// the node `name` is <base>-<slot> of the layer being captured (a slot of a later loop pass has the weights of its physical layer)
