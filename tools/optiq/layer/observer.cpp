// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The callback the graph calls on every node: what a stage wants of the node, and when the graph may stop.
#include "internal.h"

static bool node_of_layer(const char * name, const std::string & base) {
    const size_t n = base.size();
    if (strncmp(name, base.c_str(), n) != 0 || name[n] != '-') {
        return false;
    }
    char * end = nullptr;
    const int slot = (int) strtol(name + n + 1, &end, 10);
    if (end == name + n + 1 || *end != '\0') {          // the name ends with the slot (not "... (view)", "... (copy)")
        return false;
    }
    const int phys = C.n_phys > 0 && slot >= C.n_phys ? C.loop_start + (slot - C.n_phys) % (C.loop_end - C.loop_start) : slot;
    return phys == C.layer;
}

static bool cb_eval_impl(ggml_tensor * t, bool ask) {
    if (!C.extra.empty() && !strncmp(t->name, "optiq_blk", 9)) {
        const auto it = C.extra.find(t->name);
        if (it != C.extra.end()) {
            if (ask) {
                return true;
            }
            if (ggml_nbytes(t) != it->second.size() * sizeof(float)) {
                LOG_ERR("the kept stream has %zu floats, the node %s of the graph %zu\n", it->second.size(), t->name, (size_t) ggml_nelements(t));
                C.error = "invalid kept layer state";
                return false;
            }
            ggml_backend_tensor_set(t, it->second.data(), 0, ggml_nbytes(t));
            return true;
        }
    }
    if (t->name == A->inject_node) {
        if (ask) {
            return C.inject != nullptr;
        }
        if (C.inject) {
            if (ggml_nbytes(t) != C.inject->size() * sizeof(float)) {
                LOG_ERR("the carried stream has %zu floats, the node %s of the graph %zu\n", C.inject->size(), t->name, (size_t) ggml_nelements(t));
                C.error = "invalid carried layer state";
                return false;
            }
            ggml_backend_tensor_set(t, C.inject->data(), 0, ggml_nbytes(t));
        }
        return true;
    }
    const std::string sfx = "-" + std::to_string(C.layer);
    if (C.want_out && t->name == A->out_node + sfx) {
        if (ask) {
            return true;
        }
        if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            const size_t elements = size_t(ggml_nelements(t));
            if (!C.out || !C.out_count || elements % (C.out_count * C.out_tokens)) {
                C.error = "invalid carried layer output shape"; return false;
            }
            auto * out = C.out;
            const size_t first = C.out_first, count = C.out_count, per_seq = elements / count;
            snapshot_tensor(t,
                [out, first, count, per_seq](const void * src) {
                    std::vector<optiq_copy_region> regions;
                    for (size_t k = 0; k < count; ++k) {
                        auto & state = (*out)[first + k];
                        state.resize_uninitialized(per_seq);
                        regions.push_back({state.data(), static_cast<const float *>(src) + k * per_seq, per_seq * sizeof(float)});
                    }
                    optiq_copies().copy(regions);
                });
            C.out_seen = true;
        }
        return true;
    }
    // the state a looped core leaves (optiq_export_out, optiq_export_blk<j>): the output of its last visit and the block
    // vector of its last pass, laid out as the carried streams (one entry per sequence of the batch)
    if (C.measure_exit && !strcmp(t->name,"optiq_export_out")) {
        if (ask) return true;
        if (++C.seen[t->name]!=1 || t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || !C.out_count || ggml_nelements(t)%C.out_count)
            throw std::runtime_error("invalid coadaptation exit");
        const size_t n=ggml_nelements(t)/C.out_count;
        const auto & v=C.export_streams.at("optiq_export_out");
        optiq_buffer<float> q(ggml_nelements(t));
        ggml_backend_tensor_get(t,q.data(),0,q.size()*sizeof(float));
        if (C.measured_drift && C.measured_drift->empty()) C.measured_drift->resize_uninitialized(v.size()*n);
        for (size_t k=0;k<C.out_count;++k) {
            const size_t j=C.out_first+k;
            if (v.at(j).size()!=n) throw std::runtime_error("coadaptation boundary mismatch");
            for (size_t i=0;i<n;++i) {
                const float d=q[k*n+i]-v[j][i];
                C.measured_loss+=double(d)*d;
                if (C.measured_drift) {
                    const uint16_t h = float_to_bf16(d);
                    // A finite FP32 difference can round to infinity in BF16.
                    if ((h & 0x7f80u) == 0x7f80u)
                        C.measured_loss = HUGE_VAL;
                    (*C.measured_drift)[j*n+i] = h;
                }
            }
        }
        return true;
    }
    if (C.export_out && !strncmp(t->name, "optiq_export_", 13)) {
        const auto it = C.export_streams.find(t->name);
        if (it == C.export_streams.end()) return false; // not needed by suffix
        if (ask) return true;
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !C.out_count ||
            ggml_nelements(t) <= 0 || size_t(ggml_nelements(t)) % C.out_count) {
            C.error = "invalid core exit shape"; return false;
        }
        if (++C.seen[t->name] != 1) { C.error = "duplicate core export"; return false; }
        auto * out = &it->second;
        const size_t first = C.out_first, count = C.out_count;
        const size_t per_seq = size_t(ggml_nelements(t)) / count;
        auto * delta = C.export_reference ? &C.export_deltas.at(t->name) : nullptr;
        const size_t total = C.export_size;
        snapshot_tensor(t,
            [out, delta, first, count, per_seq, total](const void * src) {
                const float * v = static_cast<const float *>(src);
                if (delta) {
                    delta->prepare(total, per_seq);
                    for (size_t k = 0; k < count; ++k) {
                        auto & saved_v = out->at(first + k);
                        if (saved_v.size() != per_seq) throw std::runtime_error("core export Q/V shape mismatch");
                        auto * d = delta->sequence(first + k);
                        float * state = saved_v.data();
                        const float * q = v + k * per_seq;
                        par_range(per_seq, [&](size_t b, size_t e) {
                            for (size_t i = b; i < e; ++i) {
                                d[i] = float_to_bf16(q[i] - state[i]);
                                state[i] = q[i];
                            }
                        });
                    }
                    delta->ready_sequences = first + count;
                } else {
                    for (size_t k = 0; k < count; ++k) {
                        auto & q = out->at(first + k);
                        q.resize_uninitialized(per_seq);
                        std::memcpy(q.data(), v + k * per_seq, per_seq * sizeof(float));
                    }
                }
            });
        return true;
    }
    for (const auto & direct : C.direct) {
        if (!node_of_layer(t->name, direct.node)) continue;
        if (ask) return true;
        ggml_tensor view = *t;
        int64_t groups = 1;
        if (direct.group_axis == 1) {
            groups = view.ne[1];
            std::swap(view.ne[1], view.ne[2]); std::swap(view.nb[1], view.nb[2]);
        }
        const std::string name = C.prefix + direct.weight + ".weight";
        dump_node(name, &view, C.half, groups);
        if (direct.group_axis == 1) {
            C.D->mem[name]->weight_rows = 1;
            C.D->mem[name]->weight_groups = groups;
        }
        return !stage_done();
    }

    // the values of a gated delta product (optiq-gdp.h): the weight of the value of every update on the output, and the derivative of the activation after the
    // convolution of the value channels, one row per token each, in float (the group search reads them as coefficients)
    if (C.gdp) {
        for (const char * key : { "gdp_gamma", "gdp_silu_v" }) {
            if (!node_of_layer(t->name, key)) continue;
            if (ask) return true;
            if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) dump_node(key, t);
            return !stage_done();
        }
    }
    if (C.mid) {
        for (const auto & mn : A->mid_nodes) {
            if (!node_of_layer(t->name, mn)) continue;
            if (ask) {
                return true;
            }
            // the first one of the layer (a hc graph has a second after the feed-forward block); a looped layer has one per
            // visit and every one is dumped (dump_node stops at the visits of the layer)
            if ((C.visits > 1 || C.occ[mn]++ == 0) && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
                // the rows of the dump are tokens: with hyper-connections the node is [n_embd, hc, tokens], a token is all its streams
                dump_node("stream_mid", t, C.half, 1, 1, 0, ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
            }
            return !stage_done();
        }
    }
    // the additive base the attention output of the layer is written onto (inkling2: the stream before its mix and the loop
    // controls), on every visit of the layer (a folded writer keeps the last one, dump_node); absent on a block start, where the
    // earlier stream is not written onto
    if (C.entry && node_of_layer(t->name, A->entry_node)) {
        if (ask) {
            return true;
        }
        if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            dump_node("stream_entry", t, C.half, 1, 1, 0, ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
        }
        return !stage_done();
    }
    if (C.hcw && !A->hc_weight_node.empty() && node_of_layer(t->name, A->hc_weight_node)) {
        if (ask) {
            return true;
        }
        const int k = C.occ[A->hc_weight_node]++;
        if (k < 2 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            dump_node("hc_post_w." + std::to_string(k), t); // keep both sets of injection weights in FP32
        }
        return !stage_done();
    }
    if (C.hcw && node_of_layer(t->name, "hc_block_out")) {
        if (ask) return true;
        const int k = C.occ["hc_block_out"]++;
        // only the block that the stage closes (the other one would be a vector of a token over the sample set for nothing)
        if (C.half && k < 2 && C.want.count("hc_block_out." + std::to_string(k)) && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t))
            dump_node("hc_block_out." + std::to_string(k), t);
        return !stage_done();
    }
    if (C.hcw && node_of_layer(t->name, "hc_residual")) {
        if (ask) return true;
        const int k = C.occ["hc_residual"]++;
        // only the block that the stage closes: the stream of the other one is every hc stream of a token in float, for every token of the sample set
        if (k < 2 && C.want.count("hc_residual." + std::to_string(k)) && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t))
            dump_node("hc_residual." + std::to_string(k), t, C.half, 1, 1, 0,
                ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
        return !stage_done();
    }
    const bool is_weights = C.want_moe && node_of_layer(t->name, A->moe_weights_node);
    if (is_weights || (C.want_moe && !A->shexp_gate_node.empty() && node_of_layer(t->name, A->shexp_gate_node))) {
        if (ask) {
            return true;
        }
        const bool weighted = is_weights;
        const ggml_tensor * a = weighted ? t->src[1] : t;
        if (weighted && C.fold_group) {
            // ffn_moe_weighted is MUL([channel, slot, token], [1, slot, token]).
            // Contiguity alone does not establish these axes.
            if (t->op != GGML_OP_MUL || !a || a->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(a) || a->ne[0] != 1 || a->ne[1] <= 0 ||
                a->ne[2] <= 0 || a->ne[3] != 1 || !C.out_count || !C.out_tokens ||
                C.out_count > SIZE_MAX / C.out_tokens ||
                size_t(a->ne[2]) != C.out_count * C.out_tokens ||
                t->ne[1] != a->ne[1] || t->ne[2] != a->ne[2] || t->ne[3] != 1)
                throw std::runtime_error("invalid folded routing coefficient geometry");
        }
        if (a->type == GGML_TYPE_F32 && ggml_is_contiguous(a)) {
            if (weighted && C.fold_group) {
                const int visit = C.seen["moe_weights"]++;
                if (visit >= C.visits) throw std::runtime_error("extra router visit");
                auto & p = C.pending[visit];
                p.coeff_slots = a->ne[1]; p.coeff_tokens = a->ne[2];
                p.c.resize_uninitialized(ggml_nelements(a));
                ggml_backend_tensor_get(a,p.c.data(),0,p.c.size()*sizeof(float));
                fold_route(visit,C.route_name);
                return !stage_done();
            }
            if (weighted && C.visits > 1 && C.seen["moe_weights"] < C.visits) {
                const size_t nt = C.out_count * C.out_tokens;
                const size_t first = C.out_first * C.out_tokens;
                if (!nt || first + nt > INT32_MAX || ggml_nelements(a) % nt)
                    throw std::runtime_error("invalid loop routing token layout");
                for (size_t i = 0; i < nt; ++i) C.D->loop_tokens.push_back(int32_t(first + i));
            }
            dump_node(weighted ? "moe_weights" : "shexp_gate", a);
        }
        return !stage_done();
    }
    if (C.only.empty() || (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    const ggml_tensor * w = t->src[0];
    if (!w || !C.only.count(w->name)) {
        return false;
    }
    if (ask) {
        return true;
    }
    const std::string name = w->name;
    if (C.seen.count(name) && C.seen[name] >= C.visits) {
        return true;
    }
    const ggml_tensor * a = t->src[1];
    if (a->type != GGML_TYPE_F32 && !ggml_get_type_traits(a->type)->to_float) {
        LOG_WRN("%s: unsupported activation type %s, skipped\n", name.c_str(), ggml_type_name(a->type));
        C.seen[name] = C.visits;
        return true;
    }
    const ggml_tensor * ids_t = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
    if (C.fold_group && ids_t) {
        const int visit = C.seen[name]++;
        auto & p = C.pending[visit];
        const optiq_capture_layout layout(*a,1,1);
        if (ids_t->type != GGML_TYPE_I32 || ids_t->ne[0]<=0 || ids_t->ne[1]<=0 ||
            !C.out_count || !C.out_tokens || C.out_count > SIZE_MAX / C.out_tokens ||
            size_t(ids_t->ne[1]) != C.out_count * C.out_tokens ||
            ids_t->ne[2]!=1 || ids_t->ne[3]!=1 ||
            a->ne[1]!=ids_t->ne[0] || a->ne[2]!=ids_t->ne[1] || a->ne[3]!=1)
            throw std::runtime_error("incompatible routed input geometry");
        p.width=a->ne[0]; p.slots=ids_t->ne[0]; p.tokens=ids_t->ne[1];
        p.x.resize_uninitialized(layout.elements());
        if (layout.direct) ggml_backend_tensor_get(a,p.x.data(),0,ggml_nbytes(a));
        else {
            optiq_buffer<uint8_t> bytes;
            bytes.resize_uninitialized(ggml_nbytes(a));
            ggml_backend_tensor_get(a,bytes.data(),0,bytes.size());
            layout.pack(p.x.data(),bytes.data(),0,layout.rows());
        }
        const auto ib=raw(ids_t);
        for (int64_t t=0;t<p.tokens;++t) for (int64_t k=0;k<p.slots;++k) {
            int32_t id; memcpy(&id,ib.data()+t*ids_t->nb[1]+k*ids_t->nb[0],sizeof(id)); p.ids.push_back(id);
        }
        fold_route(visit,name);
        return !stage_done();
    }
    const int64_t g2 = ids_t ? 1 : w->ne[2], g3 = ids_t ? 1 : w->ne[3];
    // Inkling2 uses inputs[0] for q/rel/sink/gate, inputs[1] for k/k_conv_proj,
    // and inputs[2] for v/v_conv_proj on EVERY pass (including controlled passes).
    // Never merge across these families: q/k/v can alias on pass zero only.
    auto family = [&](const std::string & n) {
        if (n.compare(0, C.prefix.size(), C.prefix) != 0) return 0;
        const auto base = n.substr(C.prefix.size());
        if (base == "attn_q.weight" || base == "attn_rel.weight" || base == "attn_sink_proj.weight" || base == "attn_gate.weight") return 1;
        if (base == "attn_k.weight" || base == "attn_k_conv_proj.weight") return 2;
        if (base == "attn_v.weight" || base == "attn_v_conv_proj.weight") return 3;
        return 0;
    };
    const auto ptr_key = std::make_pair(a, C.visits > 1 ? family(name) : 0);
    const auto same = C.by_ptr.find(ptr_key);
    const bool paired_alias = !C.paired || (C.paired->mem.count(name) && same != C.by_ptr.end() &&
        C.paired->mem.count(same->second.name) && C.paired->mem.at(name) == C.paired->mem.at(same->second.name));
    const int visit = C.seen[name];
    const bool same_visit = same != C.by_ptr.end() && same->second.visit == visit;
    const bool loop_alias = C.visits > 1 && family(name) != 0 && same_visit && family(name) == family(same->second.name);
    const auto existing = C.D->mem.find(name);
    const bool compatible = same_visit && same->second.ids == ids_t && paired_alias && same->second.g2 == g2 && same->second.g3 == g3;
    if ((C.visits == 1 || loop_alias) && compatible &&
        (C.visits == 1 || existing == C.D->mem.end() || existing->second == C.D->mem.at(same->second.name))) {
        C.D->mem[name] = C.D->mem.at(same->second.name);
        ++C.seen[name];
        return !stage_done();
    }
    // A shared append buffer must never receive a second, different visit.
    if (C.visits > 1 && existing != C.D->mem.end()) {
        for (const auto & kv : C.D->mem) {
            if (kv.first != name && kv.second == existing->second && C.seen[kv.first] > visit)
                throw std::runtime_error("loop capture alias topology changed: " + name);
        }
    }
    C.by_ptr[ptr_key] = { name, ids_t, g2, g3, visit };
    const auto td = std::chrono::steady_clock::now();
    const int64_t slot_stride = ids_t && a->ne[1] == ids_t->ne[0] ? ids_t->ne[0] : 0;
    dump_node(name, a, C.half, g2, g3, slot_stride);
    if (ids_t) C.D->mem[name]->slot_routing = slot_stride > 1;
    if (ids_t) {
        dump_ids(name, ids_t);
    }
    C.t_dump += std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
    return !stage_done();
}

// With a side capture both see every node, the primary first (it injects the streams). The graph goes on while either of
// them wants more of it; a capture that did not ask for the node answers with its own state. An error of either stops it
static bool cb_eval_both(ggml_tensor * t, bool ask) {
    if (ask) {
        const bool primary = cb_eval_impl(t, true);
        side_swap s;
        return cb_eval_impl(t, true) || primary;
    }
    bool go = cb_eval_impl(t, true) ? cb_eval_impl(t, false) : !stage_done();
    if (!C.error.empty()) return false;
    side_swap s;
    go = (cb_eval_impl(t, true) ? cb_eval_impl(t, false) : !stage_done()) || go;
    return go && C.error.empty();
}

bool cb_eval(ggml_tensor * t, bool ask, void *) {
    try { return side ? cb_eval_both(t, ask) : cb_eval_impl(t, ask); }
    catch (const std::exception & e) { C.error = e.what(); return false; }
    catch (...) { C.error = "capture callback failed"; return false; }
}
