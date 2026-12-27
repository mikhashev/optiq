// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The stage of plain weights: every tensor scored at its own output.
#include "internal.h"

struct item {
    std::shared_ptr<prepared> pw;
    wtensor w;
    int qt = 0;
    std::shared_ptr<dumpf> d;
    optiq_buffer<uint8_t> all_q;
};

// The writer of a layer that a router with method fit reads after, kept for the stage of the router: what it needs to search the writer again for what the reader leaves.
// The buffers are the ones of the storage (optiq-storage.h), so what is kept counts in the budget of the run; the stage of the router follows the writer in the same layer
// and takes it, and the sweep drops what is left at the start of a layer
struct cofit_writer {
    std::string name;
    std::shared_ptr<inputs> inp;
    wtensor w;
    optiq_buffer<uint8_t> rows;
    int qt = 0;
};
static std::map<std::string, cofit_writer> g_cofit;          // by the name of the router
static std::string g_cofit_redo;                             // the writer the last stage searched again (the stages run one at a time)
std::string optiq_cofit_redo() { return std::exchange(g_cofit_redo, std::string()); }
void optiq_cofit_clear() { g_cofit.clear(); g_cofit_redo.clear(); }

// Non-group stages score each tensor at its own output; matrix-bank members are independent slices.
int run_plain_stage(const std::vector<std::string> & bases, const std::string & L, const std::vector<int> & devs,
                    optiq_dumps & D, sink & out) {
    std::vector<item> items;
    for (size_t i = 0; i < bases.size(); ++i) {
        item it;
        if (!wanted(L + bases[i] + ".weight")) continue;         // left to the vanilla quantizer by the recipe
        it.pw = take_tensor(L + bases[i] + ".weight");
        if (!it.pw) {
            if (must_have(L + bases[i] + ".weight")) { fprintf(stderr, "%s%s.weight is in the model but not in the weight files (--ol-model lists every shard)\n", L.c_str(), bases[i].c_str()); return 1; }
            continue;                                          // the layer does not have this weight
        }
        it.d = get_dump(D, it.pw->w.name);
        if (!it.d) {
            // loaded but not used by the graph (the K and V projections of a shared-KV layer): nothing depends on it, it gets
            // the plain quantization
            fprintf(stderr, "%s: not used by the graph, plain quantization\n", it.pw->w.name.c_str());
            emit(out, it.pw->w.name, optiq_buffer<uint8_t>(it.pw->plain_rows()));
            continue;
        }
        it.qt = it.pw->qt;
        it.w = std::move(it.pw->w);
        if (it.d->weight_groups > 0) {
            if (it.d->weight_groups * it.d->weight_rows != it.w.ne1 * it.w.ne2) throw std::runtime_error("logical matrix-bank shape mismatch: " + it.w.name);
            it.w.ne1 = it.d->weight_rows; it.w.ne2 = it.d->weight_groups;
        }
        // Independent expert search has no group exit-drift objective. Do not
        // silently substitute the local input pull for coadaptation, including
        // logical matrix banks exposed by the dump rather than the weight shape.
        if (D.exit_drift && it.w.ne2 != 1)
            throw std::runtime_error("coadaptation requires a group solver for expert bank: " + it.w.name);
        pad_dump(*it.d, it.w.ne0);
        if (it.w.ne2 == 1) it.w.ne1 = std::min<int64_t>(it.w.ne1, optiq_env_int("OPTIQ_ROWS", it.w.ne1, 1));
        items.push_back(std::move(it));
    }
    if (items.empty()) return 0;
    // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
    // The activation after the projections of a feed-forward block (arch.h). The output of the block reads the channel r through h_r = act(g_r) u_r (a gated pair) or
    // h_r = act(u_r), so the error of a row of the gate or of the up reaches it multiplied by a factor of the row and the token (the derivative of h with respect to
    // that projection, optiq-engine.h). A tensor that has a link is scored through that factor, where its tokens open the activation, instead of at its own output; a gated
    // pair needs both of its tensors in this stage (the factor of the one reads the pre-activation of the other), and an up with no gate stands alone.
    // END mathematical exposition.
    struct act_link { optiq_act act = optiq_act::silu; int role = OQ_ROLE_ALONE; int sibling = -1; bool on = false; };
    std::vector<act_link> links(items.size());
    // off unless asked for (OPTIQ_ACT_FACTOR=1): it lowers the output error of the block at a multiple of the time of the stages of the gate and the up
    if (g_arch && optiq_env_flag("OPTIQ_ACT_FACTOR")) {
        auto base_of = [&](const item & it) { return it.w.name.substr(L.size(), it.w.name.size() - L.size() - std::strlen(".weight")); };
        for (const auto & a : g_arch->activations) {
            int iu = -1, ig = -1;
            for (size_t i = 0; i < items.size(); ++i) {
                const std::string b = base_of(items[i]);
                if (b == a.up) iu = (int) i;
                else if (!a.gate.empty() && b == a.gate) ig = (int) i;
            }
            if (iu < 0) continue;
            if (a.gate.empty()) { links[(size_t) iu] = { a.act, OQ_ROLE_ALONE, -1, true }; continue; }
            if (ig < 0 || items[(size_t) ig].w.ne0 != items[(size_t) iu].w.ne0 || items[(size_t) ig].w.ne1 != items[(size_t) iu].w.ne1 ||
                items[(size_t) ig].w.ne2 != items[(size_t) iu].w.ne2) continue;
            links[(size_t) ig] = { a.act, OQ_ROLE_GATE, iu, true };
            links[(size_t) iu] = { a.act, OQ_ROLE_UP, ig, true };
        }
    }
    auto engine_act = [](optiq_act a) {
        switch (a) {
            case optiq_act::gelu:     return (int) OQ_ACT_GELU;
            case optiq_act::gelu_erf: return (int) OQ_ACT_GELU_ERF;
            case optiq_act::relu:     return (int) OQ_ACT_RELU;
            case optiq_act::relu_sqr: return (int) OQ_ACT_RELU_SQR;
            default:                  return (int) OQ_ACT_SILU;
        }
    };
    // single tensors; the ones fed by the same dump (gate and up of the shared expert) share inputs, A and its Gram matrix
    std::map<const dumpf *, std::shared_ptr<inputs>> shared;
    for (item & it : items) {
        if (it.w.ne2 != 1) continue;
        const size_t idx = size_t(&it - items.data());
        optiq_progress tensor_progress("tensor", it.w.name, 2, true, "");
        const int n = (int) it.w.ne0;
        auto & inp = shared[it.d.get()];
        if (!inp) {
            inp = dump_inputs(it.d, n);
            inp->Ad = D.exit_drift ? nullptr : make_delta(*it.d, it.w.name);
            inp->first = first_tokens(inp->T, nullptr, it.d->sequence_length);
        }
        // Input/Gram storage can be shared by Q/K/V, but the consumer geometry and stream pull are tensor-specific.
        const auto geometry = D.pull.find(it.w.name);
        const int head = geometry != D.pull.end() ? geometry->second.head : 0;
        inp->pull_head = inp->Ad && head > 0 && it.w.ne1 % head == 0 ? head : 0;
        inp->pull_rms_eps = geometry != D.pull.end() ? geometry->second.rms_eps : 0;
        inp->pull_groups = inp->pull_head ? geometry->second.groups : std::vector<uint8_t>{};
        if (inp->pull_head && optiq_log::full()) {
            const int64_t total = it.w.ne1 / head;
            const int64_t active = inp->pull_groups.empty() ? total : std::count_if(inp->pull_groups.begin(), inp->pull_groups.begin() + total, [](uint8_t x) { return x != 0; });
            fprintf(stderr, "%s: reference-ray pull on %lld/%lld normalized groups of width %d, epsilon %.3g\n", it.w.name.c_str(),
                    (long long) active, (long long) total, head, inp->pull_rms_eps);
        }
        inp->S = (inp->Ad || D.exit_drift) ? make_drift(D, it.w.name, it.w.ne1, inp->T) : nullptr;
        if (it.qt == GGML_TYPE_F32) {            // method fit: the router refitted to the input it reads (router_fit), as float rows
            optiq_buffer<uint8_t> rows(it.pw->plain_rows());
            cofit_writer writer;                  // the writer of the layer kept for this router (name empty: none)
            if (const auto kept = g_cofit.find(it.w.name); kept != g_cofit.end()) { writer = std::move(kept->second); g_cofit.erase(kept); }
            if (!is_router_tensor(it.w.name)) fprintf(stderr, "%s: method fit is for the router of the architecture only; the tensor is kept\n", it.w.name.c_str());
            else if (!router_source_f32(it.w.name)) fprintf(stderr, "%s: method fit needs a router that is float in the model file; the tensor is kept\n", it.w.name.c_str());
            else {
                optiq_buffer<float> dW, drift, left;
                router_fit_report rep;
                const bool cofit = !writer.name.empty();
                if (router_fit(it.w, *inp, n, g_expert_used, devs[0], dW, rep, cofit ? &drift : nullptr, cofit ? &left : nullptr)) {
                    float * const f = reinterpret_cast<float *>(rows.data());
                    for (size_t i = 0; i < dW.size(); ++i) f[i] += dW[i];
                    fprintf(stderr, "%s: fitted to its quantized input, the router-visible energy %.4e -> %.4e (%.1f %%)", it.w.name.c_str(), rep.plain_before, rep.plain_after,
                            100.0 * rep.plain_after / std::max(rep.plain_before, 1e-30));
                    if (rep.top) {
                        const int64_t denom = rep.tokens - rep.ties_vanilla;
                        if (denom > 0) {
                            fprintf(stderr, ", tokens with another top-%d set of experts %.3f %% -> %.3f %%", rep.top,
                                    100.0 * (double) rep.flips_before / (double) denom,
                                    100.0 * (double) rep.flips_after / (double) denom);
                            if (rep.ties_vanilla > 0) fprintf(stderr, " (%lld vanilla ties excluded)", (long long) rep.ties_vanilla);
                        } else {
                            fprintf(stderr, ", tokens with another top-%d set of experts n/a (all %lld vanilla ties)", rep.top, (long long) rep.ties_vanilla);
                        }
                    }
                    fprintf(stderr, "\n");
                    // the writer searched again for what the reader leaves: its pull moves the logits by minus that, the rows it has are its start, and the router is fitted once
                    // more on the input it reads from the new rows (the sweep runs this stage again)
                    std::vector<float> Rt, Minv;
                    int Ne = 0;
                    if (cofit && writer.inp->T != inp->T) fprintf(stderr, "%s: not searched again, it has %lld tokens and the router %lld\n", writer.name.c_str(), (long long) writer.inp->T, (long long) inp->T);
                    else if (cofit && router_matrix(writer.name, D, writer.w.ne1, Rt, Ne) && Ne == (int) it.w.ne1 && router_metric(Rt, writer.w.ne1, Ne, Minv)) {
                        writer.inp->U = router_offsets(*writer.inp, writer.w, writer.rows.data(), writer.qt, Rt, Ne, Minv, writer.inp->S, devs[0], &drift, &left);
                        starts_t again;
                        again.plain = writer.rows.data();
                        result next;
                        double more = 0;
                        if (!run_split(writer.w.data.data(), writer.w.ne1, (int) writer.w.ne0, *writer.inp, again, next, more, devs, writer.qt, nullptr)) {
                            fprintf(stderr, "engine failed on %s\n", writer.name.c_str());
                            return 1;
                        }
                        writer.inp->U = nullptr;
                        emit(out, writer.name, std::move(next.blocks));
                        g_cofit_redo = writer.name;
                    }
                }
            }
            it.all_q = std::move(rows);
            tensor_progress.finish();
            continue;
        }
        starts_t st;
        if (it.pw->current) st.plain = it.pw->plain_rows().data();
        else st = make_starts(it.w.name, 0, it.w.ne0_orig, it.w.data.data(), it.w.ne1, n, *inp, it.pw->plain_rows().data(), it.qt);
        tensor_progress.set(1);
        if (optiq_log::full() || inp->T >= 100000) tensor_progress.stop();
        result res;
        double secs;
        // through the activation: the factor of its rows and tokens, with the rows of the other tensor of its pair (a stream drift S and a ray pull are not with it)
        optiq_factor fac{};
        optiq_buffer<float> sib_rows;
        const optiq_factor * facp = nullptr;
        if (links[idx].on && inp->T > 0 && !inp->S && inp->pull_head == 0) {
            fac.act = engine_act(links[idx].act); fac.role = links[idx].role; fac.limit = g_relu_clamp;
            if (links[idx].sibling >= 0) fac.sib = items[(size_t) links[idx].sibling].w.expert(0, sib_rows);
            facp = &fac;
        }
        if (!run_split(it.w.data.data(), it.w.ne1, n, *inp, st, res, secs, devs, it.qt, facp)) { fprintf(stderr, "engine failed on %s\n", it.w.name.c_str()); return 1; }
        // a writer that the router reads the stream after, when the recipe fits that router (and the router is float in the file): kept for the stage of the router, which
        // searches it again for what the reader leaves (router.cpp)
        if (const std::string rn = router_of_writer(it.w.name); !rn.empty() && type_for(rn) == GGML_TYPE_F32 && wanted(rn) && router_source_f32(rn) && inp->T > 0 && inp->Ad) {
            cofit_writer & k = g_cofit[rn];
            k.name = it.w.name; k.inp = inp; k.w = it.w; k.rows = res.blocks; k.qt = it.qt;
        }
        tensor_progress.finish();
        report(it.w.name, facp ? "through the activation" : "", res.rep, median_peak(res.row_dmax), it.w.ne1, secs);
        it.all_q = std::move(res.blocks);
    }
    // experts: a pool of workers, four per device; a worker takes an expert and does all the expert tensors of the stage
    // on it (gate and up see the same tokens: one gather, one upload of A, one Gram matrix)
    std::vector<int> ex;
    for (size_t i = 0; i < items.size(); ++i) if (items[i].w.ne2 > 1) ex.push_back((int) i);
    if (!ex.empty()) {
        const int64_t E = items[ex[0]].w.ne2;
        const int n = (int) items[ex[0]].w.ne0;
        std::map<const dumpf *, std::vector<std::vector<int64_t>>> erm;          // tokens of every expert, per dump
        for (int i : ex) {
            const dumpf * dp = items[i].d.get();
            if (erm.count(dp)) continue;
            auto & er = erm[dp];
            er.resize(E);
            const int64_t ntok = (int64_t) dp->rows_values() / n;
            if (dp->nu <= 0 || dp->ids.size() != (size_t) ntok * (dp->slot_routing ? 1 : dp->nu))
                throw std::runtime_error("expert input/routing shape mismatch");
            for (int64_t t = 0; t < ntok; ++t) {
                const int64_t choices = dp->slot_routing ? 1 : dp->nu;
                for (int64_t k = 0; k < choices; ++k) {
                    const int32_t e = dp->ids[t * choices + k];
                    if (e < 0 || e >= E) throw std::runtime_error("expert id outside matrix bank");
                    if (er[e].empty() || er[e].back() != t) er[e].push_back(t);
                }
            }
        }
        std::vector<uint8_t *> expert_out(items.size(), nullptr);
        for (int i : ex) {
            items[i].all_q.resize((size_t) E * items[i].w.ne1 * ggml_row_size((ggml_type) items[i].qt, n));
            expert_out[i] = items[i].all_q.data();
        }
        // the pull to the vanilla input, token rows like the dump: an expert takes the rows of its tokens from it as it does from the dump
        std::map<const dumpf *, std::shared_ptr<const optiq_buffer<uint16_t>>> edelta;
        for (int i : ex) if (!edelta.count(items[i].d.get())) edelta[items[i].d.get()] = make_delta(*items[i].d, items[i].w.name);
        std::vector<optiq_report> tot(items.size());
        std::vector<std::vector<float>> peaks(items.size());
        std::vector<double> esecs(items.size(), 0.0);
        // seconds the workers spend per phase, all workers added (OPTIQ_PROFILE)
        std::atomic<long long> ph_gather{0}, ph_inputs{0}, ph_starts{0}, ph_engine{0};
        auto us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return (long long) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count(); };
        std::mutex mu;
        std::atomic<int64_t> next{0}, done{0};
        std::atomic<bool> failed{false};
        const auto t_all = std::chrono::steady_clock::now();
        optiq_progress expert_progress("L" + L.substr(4, L.size() - 5) + "/MoE", "expert projections", E, true, "experts");
        auto work = [&](int widx) {
            const int dev = devs[widx % devs.size()];
            while (!failed) {
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); failed = true; break; }
                const int64_t e = next.fetch_add(1);
                if (e >= E) break;
                std::map<const dumpf *, std::shared_ptr<inputs>> mine;
                // one reservation for everything this expert gathers (A and what is made of it, once per dump), taken before
                // anything is gathered: a worker that held one and waited for another could wait for the others for ever
                size_t need = 0;
                {
                    std::set<const dumpf *> counted;
                    for (int i : ex) if (counted.insert(items[i].d.get()).second) need += erm[items[i].d.get()][e].size() * (size_t) n * sizeof(float) * (edelta[items[i].d.get()] ? 5 : 4) / 2;
                }
                optiq_mem::gate gate(need, "expert inputs");
                for (int i : ex) {
                    item & it = items[i];
                    const int64_t R = it.w.ne1;
                    optiq_buffer<float> xe;                     // the rows of this expert as floats, for as long as it is worked on
                    const float * x = it.w.expert(e, xe);
                    auto & inp = mine[it.d.get()];
                    if (!inp) {
                        const auto tg0 = std::chrono::steady_clock::now();
                        const auto & rows = erm[it.d.get()][e];
                        const dumpf & dump = *it.d;
                        if (!dump.Xb.empty()) {                // the rows as the capture keeps them, bf16: the engine widens them
                            auto A = std::make_shared<optiq_buffer<uint16_t>>();
                            A->reserve(rows.size() * n);
                            for (int64_t t : rows) A->insert(A->end(), dump.Xb.begin() + t * n, dump.Xb.begin() + (t + 1) * n);
                            inp = make_inputs16(A, n);
                        } else {
                            auto A = std::make_shared<optiq_buffer<float>>();
                            A->reserve(rows.size() * n);
                            for (int64_t t : rows) A->insert(A->end(), dump.X.begin() + t * n, dump.X.begin() + (t + 1) * n);
                            inp = make_inputs(A, n);
                        }
                        const auto tg1 = std::chrono::steady_clock::now();
                        if (const auto & dl = edelta[it.d.get()]) {
                            auto Ad = std::make_shared<optiq_buffer<uint16_t>>();
                            Ad->reserve(rows.size() * n);
                            for (int64_t t : rows) Ad->insert(Ad->end(), dl->begin() + t * n, dl->begin() + (t + 1) * n);
                            inp->Ad = Ad;
                            std::vector<int64_t> tokens(rows.size());
                            for (size_t i = 0; i < rows.size(); ++i) tokens[i] = rows[i] / std::max<int64_t>(1, it.d->token_stride);
                            inp->first = first_tokens(0, &tokens, it.d->sequence_length);
                        }
                        ph_gather += us(tg0, tg1); ph_inputs += us(tg1, std::chrono::steady_clock::now());
                    }
                    const auto ts0 = std::chrono::steady_clock::now();
                    const size_t rbytes = (size_t) R * ggml_row_size((ggml_type) it.qt, n);
                    starts_t st;
                    const auto * plain = it.pw->plain_rows().data() + (size_t) e * rbytes;
                    if (it.pw->current) st.plain = plain;
                    else st = make_starts(it.w.name, e, it.w.ne0_orig, x, R, n, *inp, plain, it.qt);
                    ph_starts += us(ts0, std::chrono::steady_clock::now());
                    const auto te0 = std::chrono::steady_clock::now();
                    result res;
                    double secs = 0;
                    // through the activation (the rows of this expert of the other tensor of its pair are the sibling)
                    optiq_factor fac{};
                    optiq_buffer<float> sib_rows;
                    const optiq_factor * facp = nullptr;
                    if (links[(size_t) i].on && inp->T > 0) {
                        fac.act = engine_act(links[(size_t) i].act); fac.role = links[(size_t) i].role; fac.limit = g_relu_clamp;
                        if (links[(size_t) i].sibling >= 0) fac.sib = items[(size_t) links[(size_t) i].sibling].w.expert(e, sib_rows);
                        facp = &fac;
                    }
                    if (inp->T == 0) {
                        res.blocks.assign(st.plain, st.plain + rbytes);   // an expert the sample set never reached
                    } else if (!run_slice(x, R, n, *inp, st, res, secs, dev, it.qt, facp)) {
                        fprintf(stderr, "engine failed on %s expert %lld\n", it.w.name.c_str(), (long long) e);
                        failed = true;
                        break;
                    }
                    ph_engine += us(te0, std::chrono::steady_clock::now());
                    memcpy(expert_out[i] + (size_t) e * R * ggml_row_size((ggml_type) it.qt, n), res.blocks.data(), res.blocks.size());
                    std::lock_guard<std::mutex> lk(mu);
                    if (inp->T > 0) {
                        merge_report(tot[i], res.rep);
                        peaks[i].insert(peaks[i].end(), res.row_dmax.begin(), res.row_dmax.end());
                    }
                    esecs[i] += secs;
                }
                ++done;
                expert_progress.advance();
            }
            optiq_engine_release();
        };
        std::vector<std::thread> th;
        stage_thread_join join_guard{th};
        // the CPU (starts) and the GPU (descent) are both fed by several workers per device
        const size_t per_dev = (size_t) optiq_env_int("OPTIQ_WORKERS", 4, 1, 64);
        for (size_t w = 0; w < per_dev * devs.size(); ++w) th.emplace_back([&, w] {
            try { work(int(w)); }
            catch (const std::exception & e) { fprintf(stderr, "expert worker: %s\n", e.what()); failed = true; }
            catch (...) { fprintf(stderr, "expert worker failed\n"); failed = true; }
            optiq_engine_release();
        });
        for (auto & t : th) t.join();
        if (failed) return 1;
        expert_progress.finish();
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        if (optiq_env_flag("OPTIQ_PROFILE"))
            fprintf(stderr, "experts: wall %.1f s; worker seconds: gather %.1f, moments %.1f, starts %.1f, engine call %.1f (%zu workers)\n", wall,
                    ph_gather / 1e6, ph_inputs / 1e6, ph_starts / 1e6, ph_engine / 1e6, th.size());
        for (int i : ex) report(items[i].w.name, links[(size_t) i].on ? "experts through the activation" : "experts", tot[i], median_peak(peaks[i]), items[i].w.ne1 * items[i].w.ne2, wall);
    }
    optiq_engine_release();                 // the shared A and Gram matrix of this thread
    for (item & it : items) emit(out, it.w.name, std::move(it.all_q));
    return 0;
}
