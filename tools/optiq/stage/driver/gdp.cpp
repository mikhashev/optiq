// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The values of a gated delta product, searched as an output group.
#include "internal.h"

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// The values of a gated delta product (a stage with `gdp`; the weights of src/models/optiq-gdp.h): the r updates of a token add their values into the
// state of a head, and what the layer takes from the token is, per head and channel c of the value, the sum over the updates j of
//     gamma[j][h][t] * silu'(z[j][h][c][t]) * sum_tau w[j][h][c][tau] (a_{t - tau} . e[j][h][c])
// (gamma: the weight of the update, silu' and the taps w: the activation and the convolution of the channel, a: the input of the projection, e: the error of the row).
// The updates are the members of one output group of V channels per head, as the experts of a MoE: the group is searched the same way (a pass that makes it
// of the vanilla members and one that adds the quantized ones, then two sweeps of members, each against the rest of the group), with the taps and the factor of the
// row in the engine. The errors of the updates of a channel may cancel on the output: the rows of different updates are searched against each other.
// END mathematical exposition.
int run_gdp_value_stage(const std::string & L, const optiq_stage & st, const std::vector<int> & devs, optiq_dumps & D, sink & out) {
    const std::string name = L + st.weights[0] + ".weight";
    if (!wanted(name)) return 0;
    auto pw = take_tensor(name);
    if (!pw) {
        if (must_have(name)) { fprintf(stderr, "%s is in the model but not in the weight files (--ol-model lists every shard)\n", name.c_str()); return 1; }
        return 0;
    }
    const auto & geo = D.gdp;
    const auto conv = D.writer_conv.find("ssm_conv1d");
    auto dd = get_dump(D, name);
    const auto git = D.mem.find("gdp_gamma"), sit = D.mem.find("gdp_silu_v");
    if (!dd || git == D.mem.end() || sit == D.mem.end() || conv == D.writer_conv.end() || geo.heads <= 0 || geo.updates <= 0 || geo.width <= 0) {
        fprintf(stderr, "%s: the dumps of the values of the gated delta product are missing\n", name.c_str());
        return 1;
    }
    const wtensor & w = pw->w;
    const int n = (int) w.ne0;
    pad_dump(*dd, n);
    const int64_t H = geo.heads, Rr = geo.updates, V = geo.width, RT = Rr * H * V;
    const int K = (int) conv->second.K;
    const optiq_dump & gq = *git->second, & sq = *sit->second;
    const int64_t T = (int64_t) (dd->rows_values() / (size_t) n);
    const int64_t seq = g_seq_len;
    if (w.ne1 != RT || w.ne2 != 1 || K < 1 || K > 8 || geo.first_channel + RT > conv->second.channels || int64_t(conv->second.taps.size()) != K * conv->second.channels ||
        gq.C != H * Rr || int64_t(gq.rows_values() / size_t(gq.C)) != T || sq.C != RT || int64_t(sq.rows_values() / size_t(sq.C)) != T || (seq > 0 && T % seq)) {
        fprintf(stderr, "%s: the geometry of the values of the gated delta product does not match the dumps (rows %lld, updates %lld, heads %lld, width %lld, taps %d, tokens %lld)\n",
                name.c_str(), (long long) w.ne1, (long long) Rr, (long long) H, (long long) V, K, (long long) T);
        return 1;
    }
    // The paired capture stores Aq - Av in BF16. Use it with Aq to recover the vanilla projection, with the
    // vanilla gamma and SiLU derivative applied after convolution. Also accept a stored, unpaired Av.
    const std::shared_ptr<optiq_dump> rdd = ref_dump(name, n), rg = ref_find("gdp_gamma"), rs = ref_find("gdp_silu_v");
    const size_t input_values = size_t(T) * n;
    const bool paired_ref = rdd && rdd->C == n && rdd->delta.size() == input_values;
    const bool stored_ref = rdd && rdd->C == n && !rdd->segmented_reference && rdd->Xh.size() == input_values;
    const bool ref_ok = (paired_ref || stored_ref) && rg && rs && rg->C == gq.C && rg->rows_values() == gq.rows_values() &&
                        rs->C == sq.C && rs->rows_values() == sq.rows_values();
    if (g_ref && !ref_ok) fprintf(stderr, "%s: the vanilla reference of the values does not match the dumps: fitted without the pull\n", name.c_str());
    auto at = [](const optiq_dump & d, int64_t t, int64_t c) -> float {
        const size_t i = size_t(t * d.C + c);
        return d.Xb.empty() ? static_cast<const optiq_buffer<float> &>(d.X)[i] : optiq_dump::widen(static_cast<const optiq_buffer<uint16_t> &>(d.Xb)[i]);
    };
    const float * A = dd->Xb.empty() ? static_cast<const optiq_buffer<float> &>(dd->X).data() : nullptr;
    const uint16_t * A16 = dd->Xb.empty() ? nullptr : static_cast<const optiq_buffer<uint16_t> &>(dd->Xb).data();
    const uint16_t * Ad = ref_ok && paired_ref ? std::as_const(rdd->delta).data() : nullptr;
    const uint16_t * R16 = ref_ok && !paired_ref ? std::as_const(rdd->Xh).data() : nullptr;
    const int qt = pw->qt;
    const size_t rb = ggml_row_size((ggml_type) qt, n);
    // the start of a member: the stock quantizer with the importance of the calibration text, or the second moments of the inputs
    const std::vector<float> imat = imatrix_columns(name, 0, w.ne0_orig, n);
    const std::vector<float> moments = imat.empty() ? diag_m2(A, T, n, nullptr, A16) : std::vector<float>();
    std::vector<int64_t> first;
    if (seq > 0) for (int64_t t = 0; t < T; t += seq) first.push_back(t);
    std::vector<int32_t> ident;
    ident.resize(size_t(T));
    for (int64_t t = 0; t < T; ++t) ident[(size_t) t] = (int32_t) t;
    optiq_buffer<uint8_t> all_q(pw->plain_rows().size());
    struct sweep_stat { double k2 = 0, dmax = 0; int64_t brk = 0; };
    std::array<sweep_stat, 2> agg;
    std::array<std::vector<float>, 2> peaks{std::vector<float>(H * V), std::vector<float>(H * V)};
    std::array<double, 3> worker_seconds{};
    std::mutex mu;
    std::atomic<int64_t> next_head{0};
    std::atomic<bool> failed{false};
    const std::string scope = "L" + L.substr(4, L.size() - 5) + "/GDP";
    optiq_log::write(stderr, scope, optiq_log::tone::label, "%lld heads x %lld updates x %lld channels, %d taps | %lld GPUs | build 2 passes + search 2 sweeps",
        (long long) H, (long long) Rr, (long long) V, K, (long long) devs.size());
    // progress by the unit of work, as the MoE groups: a head x an update in each of four phases (the vanilla group, the start, two sweeps), with the share of every
    // phase and the heads that are done, so that it moves with every member and not once in a few minutes
    std::array<std::atomic<int64_t>, 4> phase_done;
    for (auto & phase : phase_done) phase.store(0);
    std::atomic<int64_t> heads_done{0};
    optiq_progress heads_progress(scope, "", H * Rr * 4, true, "", 0, [&] {
        const char * names[] = { ref_ok ? "reference" : "signal", "starts", "search 1/2", "search 2/2" };
        std::string text;
        for (int i = 0; i < 4; ++i) {
            char percent[32];
            std::snprintf(percent, sizeof(percent), " %3.0f%%", 100.0 * double(phase_done[(size_t) i].load()) / double(H * Rr));
            if (i) text += " | ";
            text += names[i]; text += percent;
        }
        char heads[48];
        std::snprintf(heads, sizeof(heads), " | heads %*lld/%lld", int(std::to_string(H).size()), (long long) heads_done.load(), (long long) H);
        return text + heads;
    });
    auto visit_done = [&](int phase) { ++phase_done[(size_t) phase]; heads_progress.advance(); };
    const auto t_all = std::chrono::steady_clock::now();
    auto head_worker = [&](int device) {
        using clock = std::chrono::steady_clock;
        std::array<double, 3> elapsed{};
        struct memb {
            std::vector<float> cq, cr, tapw, rq, rv, xown;
            optiq_buffer<uint8_t> cur;
            const float * x = nullptr;
            int64_t rho0 = 0;
        };
        std::vector<memb> M;
        M.resize(size_t(Rr));
        std::vector<float> tsig;
        tsig.resize(size_t(V));
        for (;;) {
            const int64_t h = next_head++;
            if (h >= H || failed) break;
            const auto build_start = clock::now();
            for (int64_t j = 0; j < Rr; ++j) {
                memb & m = M[(size_t) j];
                m.rho0 = (j * H + h) * V;                         // the rows of the update j of the head h: contiguous
                if (!w.data.empty()) m.x = static_cast<const optiq_buffer<float> &>(w.data).data() + (size_t) m.rho0 * n;
                else { m.xown.resize((size_t) V * n); w.rows(0, m.rho0, V, m.xown.data()); m.x = m.xown.data(); }
                m.cq.resize((size_t) T); m.cr.assign(ref_ok ? (size_t) T : 0, 0.0f);
                m.rq.resize((size_t) V * T); m.rv.assign(ref_ok ? (size_t) V * T : 0, 0.0f);
                for (int64_t t = 0; t < T; ++t) {
                    m.cq[(size_t) t] = at(gq, t, j * H + h);
                    if (ref_ok) m.cr[(size_t) t] = at(*rg, t, j * H + h);
                }
                // [channel][token] from the rows of tokens, on all cores (a head is V x T values, read strided)
                par_for(V, [&](int64_t c0, int64_t c1) {
                    for (int64_t c = c0; c < c1; ++c) for (int64_t t = 0; t < T; ++t) {
                        m.rq[(size_t) (c * T + t)] = at(sq, t, m.rho0 + c);
                        if (ref_ok) m.rv[(size_t) (c * T + t)] = at(*rs, t, m.rho0 + c);
                    }
                }, 4);
                // the taps of the channel of every row: w[tau] on the token t - tau is the entry K - 1 - tau of its row of the convolution
                m.tapw.resize((size_t) V * K);
                for (int64_t c = 0; c < V; ++c) for (int k = 0; k < K; ++k)
                    m.tapw[(size_t) (c * K + k)] = conv->second.taps[(size_t) ((geo.first_channel + m.rho0 + c) * K + (K - 1 - k))];
                optiq_buffer<uint8_t> initial;
                quantize_rows(m.x, V, n, imat.empty() ? moments.data() : imat.data(), initial, qt);
                m.cur = std::move(initial);
            }
            auto taps_of = [&](memb & m, bool vanilla) { return optiq_taps{ K, m.tapw.data(), seq, vanilla ? m.rv.data() : m.rq.data() }; };
            std::unique_ptr<optiq_group, decltype(&optiq_group_free)> group(optiq_group_create(device, V, T), optiq_group_free);
            if (!group) { fprintf(stderr, "no memory for the output group (%lld x %lld)\n", (long long) V, (long long) T); failed = true; break; }
            const auto reference_start = clock::now();
            // pass 1: the group as minus the vanilla output (the vanilla members on the vanilla inputs); without a reference, as the signal of the members
            bool bad = false;
            for (int64_t j = 0; j < Rr && !bad; ++j) {
                memb & m = M[(size_t) j];
                const optiq_taps tp = taps_of(m, ref_ok);
                if (Ad) {
                    bad = optiq_group_subtract_reference_taps(group.get(), A, A16, Ad, T, n, m.x, V, m.cr.data(), &tp) != 0;
                } else {
                    bad = optiq_group_add_source_taps(group.get(), ref_ok ? nullptr : A, nullptr, ref_ok ? R16 : A16, T, n, m.x, V,
                                                     ref_ok ? m.cr.data() : m.cq.data(), ref_ok ? -1.0f : 1.0f, &tp, nullptr, nullptr, 0) != 0;
                }
                if (!bad) visit_done(0);
            }
            if (bad) { failed = true; break; }
            std::vector<double> s2, mx;
            s2.resize(size_t(V)); mx.resize(size_t(V));
            if (optiq_group_row_stats(group.get(), s2.data(), mx.data())) { failed = true; break; }
            for (int64_t r = 0; r < V; ++r) tsig[(size_t) r] = (float) std::sqrt(s2[(size_t) r] / (double) T);
            if (ref_ok) {
                if (seq > 0 && optiq_group_clear_first(group.get(), (int) seq)) { failed = true; break; }
            } else {
                group.reset(optiq_group_create(device, V, T));
                if (!group) { failed = true; break; }
            }
            const auto starts_start = clock::now();
            elapsed[1] += std::chrono::duration<double>(starts_start - reference_start).count();
            // pass 2: the quantized members of the start (their whole output with a reference, only their error without), on their own inputs
            for (int64_t j = 0; j < Rr && !bad; ++j) {
                memb & m = M[(size_t) j];
                optiq_buffer<float> xq;
                dequant(m.cur.data(), V, n, xq, qt);
                std::vector<float> err((size_t) V * n);
                for (size_t i = 0; i < err.size(); ++i) err[i] = ref_ok ? static_cast<const optiq_buffer<float> &>(xq)[i] : static_cast<const optiq_buffer<float> &>(xq)[i] - m.x[i];
                const optiq_taps tp = taps_of(m, false);
                const bool bos = ref_ok && !first.empty();
                bad = optiq_group_add_source_taps(group.get(), A, nullptr, A16, T, n, err.data(), V, m.cq.data(), 1.0f, &tp,
                                                  bos ? m.x : nullptr, bos ? first.data() : nullptr, bos ? int64_t(first.size()) : 0) != 0;
                if (!bad) visit_done(1);
            }
            if (bad) { failed = true; break; }
            const auto search_start = clock::now();
            elapsed[0] += std::chrono::duration<double>((reference_start - build_start) + (search_start - starts_start)).count();
            // two sweeps: every update against the rest of the group, the last update first
            for (int sweep = 0; sweep < 2 && !failed; ++sweep) {
                for (int64_t j = Rr - 1; j >= 0 && !failed; --j) {
                    memb & m = M[(size_t) j];
                    const optiq_taps tp = taps_of(m, false);
                    const uint8_t * plain = pw->plain_rows().data() + (size_t) m.rho0 * rb;
                    const void * starts[2] = { m.cur.data(), plain };
                    optiq_slice sl{};
                    sl.group = group.get(); sl.tok = ident.data(); sl.x = m.x; sl.nrow = V; sl.n = n; sl.A = A; sl.A16 = A16; sl.T = T;
                    sl.c = m.cq.data(); sl.t = tsig.data(); sl.starts = starts; sl.n_starts = is_iquant(qt) ? 1 : 2;
                    sl.device = device; sl.type = oq_type_of(qt); sl.taps = &tp;
                    result res;
                    res.blocks.resize(rb * (size_t) V);
                    if (optiq_engine_run(&sl, res.blocks.data(), &res.rep)) {
                        fprintf(stderr, "engine failed on the update %lld of the head %lld of %s\n", (long long) j, (long long) h, name.c_str());
                        failed = true; break;
                    }
                    memcpy(m.cur.data(), res.blocks.data(), res.blocks.size());
                    visit_done(2 + sweep);
                }
                if (failed) break;
                if (optiq_group_row_stats(group.get(), s2.data(), mx.data())) { failed = true; break; }
                std::lock_guard<std::mutex> lk(mu);
                for (int64_t r = 0; r < V; ++r) {
                    agg[(size_t) sweep].k2 += s2[(size_t) r] / (double) T / (double) (H * V);
                    agg[(size_t) sweep].brk += mx[(size_t) r] > tsig[(size_t) r];
                    const double peak = mx[r] / std::max<double>(tsig[r], 1e-30);
                    peaks[sweep][h * V + r] = float(peak);
                    agg[(size_t) sweep].dmax = std::max(agg[(size_t) sweep].dmax, peak);
                }
            }
            if (failed) break;
            elapsed[2] += std::chrono::duration<double>(clock::now() - search_start).count();
            {
                std::lock_guard<std::mutex> lk(mu);
                for (int64_t j = 0; j < Rr; ++j) memcpy(all_q.data() + (size_t) M[(size_t) j].rho0 * rb, M[(size_t) j].cur.data(), (size_t) V * rb);
            }
            ++heads_done;
        }
        optiq_engine_release();
        std::lock_guard<std::mutex> lk(mu);
        for (size_t phase = 0; phase < elapsed.size(); ++phase) worker_seconds[phase] += elapsed[phase];
    };
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    // The descent of a row is one block and sequential in its moves, and a head is only V rows: one head at a time leaves most of a device idle.
    // Several heads run at once on a device, each in its own thread with its own group; each call takes its share of the device memory
    const int per_device = (int) optiq_env_int("OPTIQ_GDP_WORKERS", 4, 1, 8);
    optiq_engine_set_device_workers(per_device);
    for (int device : devs) for (int k = 0; k < per_device; ++k) th.emplace_back([&, device] {
        try { head_worker(device); }
        catch (const std::exception & e) { fprintf(stderr, "gdp worker: %s\n", e.what()); failed = true; }
        catch (...) { fprintf(stderr, "gdp worker failed\n"); failed = true; }
    });
    for (auto & t : th) t.join();
    optiq_engine_set_device_workers(1);
    if (failed) return 1;
    heads_progress.finish();
    optiq_log::write(stderr, scope, optiq_log::tone::complete, "worker time | prepare and starts %.2fs | %s %.2fs | search %.2fs",
        worker_seconds[0], ref_ok ? "reference" : "signal", worker_seconds[1], worker_seconds[2]);
    for (int sweep = 0; sweep < 2; ++sweep) {
        const auto & st = agg[sweep];
        const auto counts = quality_counts(H * V, st.brk);
        const auto metrics = quality_metrics(st.k2, st.dmax, median_peak(peaks[sweep]));
        const std::string label = "search " + std::to_string(sweep + 1) + "/2";
        optiq_log::write(stdout, scope, optiq_log::tone::complete, "%-36s | %s\n%s", label.c_str(), counts.c_str(), metrics.c_str());
    }
    optiq_log::write(stdout, scope, optiq_log::tone::complete, "done | %.1fs", std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
    emit(out, name, std::move(all_q));
    return 0;
}
