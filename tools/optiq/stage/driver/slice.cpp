// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// One slice against its own output: the inputs and starts of a slice, its run on one or several devices, and the report line.
#include "internal.h"

double median_peak(std::vector<float> & peaks) {
    if (peaks.empty()) return 0.0;
    const auto mid = peaks.begin() + peaks.size() / 2;
    std::nth_element(peaks.begin(), mid, peaks.end());
    return peaks.size() % 2 ? *mid : (double(*mid) + *std::max_element(peaks.begin(), mid)) / 2;
}



// the devices to work on: all of them (at most OPTIQ_DEVICES) or the one asked for
std::vector<int> devices_for(int device) {
    if (device >= 0) return { device };
    int n = optiq_device_count();
    n = (int) optiq_env_int("OPTIQ_DEVICES", n, 1, std::max(n, 1));
    std::vector<int> d;
    for (int i = 0; i < std::max(n, 1); ++i) d.push_back(i);
    return d;
}

static std::atomic<uint64_t> g_share_id{0};

std::shared_ptr<inputs> make_inputs(std::shared_ptr<const optiq_buffer<float>> A, int n) {
    auto p = std::make_shared<inputs>();
    p->A = std::move(A);
    p->T = (int64_t) p->A->size() / n;
    p->id = ++g_share_id;
    return p;
}

std::shared_ptr<inputs> make_inputs16(std::shared_ptr<const optiq_buffer<uint16_t>> A16, int n) {
    auto p = std::make_shared<inputs>();
    p->A16 = std::move(A16);
    p->T = (int64_t) p->A16->size() / n;
    p->id = ++g_share_id;
    return p;
}

// the inputs of a dump as the engine takes them: its rows as they are, fp32 or bf16
std::shared_ptr<inputs> dump_inputs(const std::shared_ptr<dumpf> & d, int n) {
    if (!d->Xb.empty()) return make_inputs16(std::shared_ptr<const optiq_buffer<uint16_t>>(d, &d->Xb), n);
    return make_inputs(std::shared_ptr<const optiq_buffer<float>>(d, &d->X), n);
}

// the importance of the columns of expert `expert` (0 for a 2D weight) as llama-quantize makes it from the loaded imatrix:
// in_sum2 over the count of the expert (all ones when the expert was never routed), `width` the columns of the model tensor,
// zero on the padded channels up to n (their weights and inputs are zero). Empty when the imatrix does not have the tensor
// in that shape; that is said once per tensor, and the start falls back to E a^2 of its own inputs
std::vector<float> imatrix_columns(const std::string & name, int64_t expert, int64_t width, int n) {
    std::vector<float> v;
    if (!g_imatrix || width <= 0 || width > n || expert < 0) return v;
    const char * why = nullptr;
    const auto it = g_imatrix->entries.find(name);
    if (it == g_imatrix->entries.end()) why = "not in the importance matrix";
    else {
        const auto & e = it->second;
        const size_t base = size_t(expert) * size_t(width);
        const size_t slices = e.sums.size() / size_t(width);
        if (e.sums.empty() || e.sums.size() % size_t(width) || base + size_t(width) > e.sums.size()) why = "importance matrix rows of another shape";
        else if (e.counts.empty() || (!g_imatrix->is_legacy && e.counts.size() != slices)) why = "importance matrix counts of another shape";
        else {
            const int64_t count = g_imatrix->is_legacy ? e.counts[0] : e.counts[size_t(expert)];
            v.assign((size_t) n, 0.0f);
            for (int64_t i = 0; i < width; ++i) {
                const float s = e.sums[base + size_t(i)];
                v[(size_t) i] = count > 0 ? s / float(count) : (g_imatrix->is_legacy ? s : 1.0f);
            }
        }
    }
    if (why) {
        static std::mutex mu;
        static std::set<std::string> said;
        std::lock_guard<std::mutex> lk(mu);
        if (said.insert(name).second) fprintf(stderr, "%s: %s, the start uses E a^2 of its inputs\n", name.c_str(), why);
    }
    return v;
}

// the two starts of the search: the plain quantization, and the quantization with an importance matrix. With the imatrix of
// the calibration text loaded (--ol-imatrix) the second is the stock quantizer's own start of this tensor (in_sum2 / counts
// of the tensor, the slice of expert `expert` of a 3D weight; `width` its columns before the padding to n); without it, the
// diagonal of E a^2 of the inputs
starts_t make_starts(const std::string & name, int64_t expert, int64_t width, const float * x, int64_t R, int n, inputs & in,
                            const uint8_t * plain, int qt) {
    starts_t st;
    st.plain = plain;
    if (in.T <= 0) return st;
    const std::vector<float> imat = imatrix_columns(name, expert, width, n);
    if (!imat.empty()) quantize_rows(x, R, n, imat.data(), st.s_mse, qt);
    else {
        if (in.m2.empty()) in.m2 = in.A16 ? diag_m2(nullptr, in.T, n, nullptr, in.A16->data()) : diag_m2(in.A->data(), in.T, n);
        quantize_rows(x, R, n, in.m2.data(), st.s_mse, qt);
    }
    return st;
}

std::vector<float> diag_m2(const float * A, int64_t T, int n, const optiq_activation_source * source, const uint16_t * A16) {
    std::vector<double> s(n, 0);
    optiq_progress progress("CPU", "input moments n=" + std::to_string(n), T, size_t(T) * n * 4 >= (size_t(1) << 30), "tokens");
    std::mutex mu;
    par_for(T, [&](int64_t b, int64_t e) {
        std::vector<double> loc(n, 0);
        for (int64_t t0 = b; t0 < e; t0 += 1024) {
            const int64_t end = std::min<int64_t>(e, t0 + 1024);
            for (int64_t t = t0; t < end; ++t) {
                if (A16) {
                    const uint16_t * row = A16 + t * n;
                    for (int l = 0; l < n; ++l) { const double v = optiq_dump::widen(row[l]); loc[l] += v * v; }
                    continue;
                }
                const float * row = source ? source->row(source->context, t) : A + t * n;
                for (int l = 0; l < (source ? source->width : n); ++l) loc[l] += (double) row[l] * row[l];
            }
            progress.advance(end - t0);
        }
        std::lock_guard<std::mutex> lk(mu);
        for (int l = 0; l < n; ++l) s[l] += loc[l];
    }, 256);
    progress.finish();
    std::vector<float> d(n);
    for (int l = 0; l < n; ++l) d[l] = (float) (s[l] / std::max<int64_t>(T, 1));
    return d;
}

void merge_report(optiq_report & tot, const optiq_report & r) {
    tot.start_broken += r.start_broken; tot.end_broken += r.end_broken; tot.k2 += r.k2;
    tot.dmax = std::max(tot.dmax, r.dmax); tot.passes = std::max(tot.passes, r.passes); tot.j_iters += r.j_iters;
}

// The I-quants are made with the importance of the weights, and a start without it is not what they are for: the search starts from the imatrix
// quantization only (the plain one stays for what the search does not touch)
bool is_iquant(int qt) {
    switch ((ggml_type) qt) {
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: return true;
        case GGML_TYPE_MXFP4: return true;                 // its quantizer takes no importance: the two starts would be one
        default: return false;
    }
}

// A dense slice that does not fit the workspace of its device runs as two halves of its rows, one after the other, and each half again
// when it must: the rows are independent, the Gram matrix and the inputs stay on the device between the parts (share_id). Pull groups
// are not cut. The report of the parts is merged. A group slice or a slice of one group is not cut.
static int run_rows_fitting(const optiq_slice & sl, uint8_t * blocks, size_t rb, int64_t unit, optiq_report * rep) {
    optiq_report first{};
    const int rc = optiq_engine_run(&sl, blocks, &first);
    if (rc != OPTIQ_ENGINE_SHORT || sl.group || sl.nrow < 2 * unit) {
        *rep = first;
        return rc;
    }
    const int64_t r0 = (sl.nrow / unit / 2) * unit, r1 = sl.nrow - r0;
    fprintf(stderr, "optiq-stage: %lld rows do not fit the workspace of GPU %d, run as %lld and %lld\n", (long long) sl.nrow, sl.device, (long long) r0, (long long) r1);
    optiq_report lo{}, hi{};
    optiq_slice a = sl, b = sl;
    const void * starts_a[2] = { sl.starts[0], sl.starts[1] };
    const void * starts_b[2] = { static_cast<const uint8_t *>(sl.starts[0]) + r0 * rb, static_cast<const uint8_t *>(sl.starts[1]) + r0 * rb };
    a.nrow = r0; a.starts = starts_a;
    b.nrow = r1; b.starts = starts_b; b.x = sl.x + (size_t) r0 * sl.n;
    optiq_factor factor_b{};                          // (the rows of the sibling of a pair follow the rows of the slice)
    if (sl.factor) { factor_b = *sl.factor; if (factor_b.sib) factor_b.sib += (size_t) r0 * sl.n; b.factor = &factor_b; }
    if (sl.S) b.S = sl.S + r0;
    if (sl.U) b.U = sl.U + r0;
    if (sl.pull_groups) b.pull_groups = sl.pull_groups + r0 / unit;
    if (sl.row_dmax) b.row_dmax = sl.row_dmax + r0;
    if (sl.t) b.t = sl.t + r0;                        // (the bound t_r of every row)
    int rc_a = run_rows_fitting(a, blocks, rb, unit, &lo);
    if (rc_a) return rc_a;
    const int rc_b = run_rows_fitting(b, blocks + r0 * rb, rb, unit, &hi);
    if (rc_b) return rc_b;
    merge_report(lo, hi);
    *rep = lo;
    return 0;
}

// one slice against its own output on one device
bool run_slice(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, int device, int qt,
               const optiq_factor * factor) {
    const void * starts[2] = { st.mse(), st.plain };
    optiq_slice sl{};
    sl.factor = factor;
    sl.x = x; sl.nrow = R; sl.n = n; sl.A = in.A ? in.A->data() : nullptr; sl.A16 = in.A16 ? in.A16->data() : nullptr;
    sl.Ad = in.Ad ? in.Ad->data() : nullptr; sl.first = in.first ? in.first->data() : nullptr; sl.T = in.T;
    sl.S = in.S ? in.S->data() : nullptr; sl.S_ld = R;
    sl.U = in.U ? in.U->data() : nullptr;
    sl.pull_head = in.pull_head; sl.pull_rms_eps = in.pull_rms_eps;
    sl.pull_groups = in.pull_groups.empty() ? nullptr : in.pull_groups.data();
    sl.starts = starts; sl.n_starts = (is_iquant(qt) || st.mse() == st.plain) ? 1 : 2; sl.device = device; sl.share_id = in.id; sl.type = oq_type_of(qt);
    res.row_dmax.resize(R);
    sl.row_dmax = res.row_dmax.data();
    res.blocks.resize(ggml_row_size((ggml_type) qt, n) * R);
    auto t0 = std::chrono::steady_clock::now();
    const int rc = run_rows_fitting(sl, res.blocks.data(), ggml_row_size((ggml_type) qt, n), in.pull_head > 0 ? in.pull_head : 1, &res.rep);
    secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rc == 0;
}

// a big tensor: its rows are independent, every device takes a share of them
bool run_split(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, const std::vector<int> & devs, int qt,
               const optiq_factor * factor) {
    const int64_t unit = in.pull_head > 0 ? in.pull_head : 1;
    const int64_t nd = std::min<int64_t>(devs.size(), R / unit);
    if (nd < 2 || R < 256) return run_slice(x, R, n, in, st, res, secs, devs[0], qt, factor);
    const size_t rb = ggml_row_size((ggml_type) qt, n);
    res.blocks.resize(rb * R);
    res.row_dmax.resize(R);
    uint8_t * const blocks_ptr = res.blocks.data();
    std::vector<optiq_report> reps(nd);
    std::vector<int> rcs(nd, 0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    stage_thread_join join_guard{th};
    for (int64_t d = 0; d < nd; ++d) th.emplace_back([&, d]() {
        const int64_t r0 = (R / unit * d / nd) * unit, r1 = (R / unit * (d + 1) / nd) * unit;
        const void * starts[2] = { st.mse() + r0 * rb, st.plain + r0 * rb };
        optiq_slice sl{};
        optiq_factor part{};                                 // (the rows of the sibling of a pair follow the rows of the share)
        if (factor) { part = *factor; if (part.sib) part.sib += (size_t) r0 * n; sl.factor = &part; }
        sl.x = x + (size_t) r0 * n; sl.nrow = r1 - r0; sl.n = n; sl.A = in.A ? in.A->data() : nullptr; sl.A16 = in.A16 ? in.A16->data() : nullptr;
        sl.Ad = in.Ad ? in.Ad->data() : nullptr;
        sl.first = in.first ? in.first->data() : nullptr; sl.T = in.T;
        sl.S = in.S ? in.S->data() + r0 : nullptr; sl.S_ld = R;
        sl.U = in.U ? in.U->data() + r0 : nullptr;
        sl.pull_head = in.pull_head; sl.pull_rms_eps = in.pull_rms_eps;
        sl.pull_groups = in.pull_groups.empty() ? nullptr : in.pull_groups.data() + r0 / unit;
        sl.starts = starts; sl.n_starts = (is_iquant(qt) || st.mse() == st.plain) ? 1 : 2; sl.device = devs[d]; sl.type = oq_type_of(qt);
        sl.row_dmax = res.row_dmax.data() + r0;
        try { rcs[d] = run_rows_fitting(sl, blocks_ptr + r0 * rb, rb, unit, &reps[d]); }
        catch (const std::exception & e) { fprintf(stderr, "tensor worker: %s\n", e.what()); rcs[d] = -1; }
        catch (...) { fprintf(stderr, "tensor worker failed\n"); rcs[d] = -1; }
        optiq_engine_release();
    });
    for (auto & t : th) t.join();
    secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.rep = {};
    for (int64_t d = 0; d < nd; ++d) { if (rcs[d]) return false; merge_report(res.rep, reps[d]); }
    return true;
}

std::string quality_counts(int64_t rows, int64_t broken, int64_t start_broken) {
    char count[48];
    if (start_broken >= 0) std::snprintf(count, sizeof(count), "%lld -> %lld", (long long) start_broken, (long long) broken);
    else std::snprintf(count, sizeof(count), "%lld", (long long) broken);
    char text[96];
    std::snprintf(text, sizeof(text), "rows %8lld | broken %12s", (long long) rows, count);
    return text;
}

std::string quality_metrics(double k2, double peak, double median) {
    char text[128];
    std::snprintf(text, sizeof(text), "kappa2 %10.4e | max|D|/t %7.3f | med|D|/t %7.3f", k2, peak, median);
    return text;
}

void report(const std::string & name, const char * what, const optiq_report & r, double median, int64_t rows, double secs) {
    const std::string label = *what ? name + " / " + what : name;
    const auto counts = quality_counts(rows, r.end_broken, r.start_broken);
    const auto metrics = quality_metrics(r.k2 / std::max<int64_t>(rows, 1), r.dmax, median);
    optiq_log::write(stdout, "tensor", optiq_log::tone::complete,
        "%-36s | %s\n%s | %6.1fs | passes %3d | J %3d",
        label.c_str(), counts.c_str(), metrics.c_str(), secs, r.passes, r.j_iters);
}
