// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// One stage of a layer: the entry of the library (optiq_run_stage_buffered) and of the optiq-stage tool.
#include "internal.h"
#include "../../optiq-license.h"

static int run_stage_impl(int layer, int stage, int device, optiq_dumps & dumps, std::map<std::string, optiq_buffer<uint8_t>> * qout,
                    const std::string & out_dir, int qtype, const optiq_dumps * ref) {
    g_qtype = qtype;
    g_device = device;
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    if (!g_arch || stage < 1 || stage > (int) g_arch->stages.size()) { fprintf(stderr, "bad stage %d\n", stage); return 1; }
    const optiq_stage & st = g_arch->stages[stage - 1];
    const std::vector<int> devs = devices_for(device);
    sink out;
    out.mem = qout;
    out.dir = out_dir;
    // Declared first so workspace cleanup runs after borrowed context is cleared.
    struct workspace_guard {
        ~workspace_guard() noexcept {
            optiq_engine_set_device_workers(1);
            optiq_engine_release(); // caller-thread cache, including exceptional exits
            optiq_engine_trim();    // return unused device pool memory
        }
    } workspace;
    struct context_guard {
        context_guard(const optiq_dumps * reference, const optiq_dumps * current) noexcept {
            g_ref = reference;
            g_current = current;
        }
        ~context_guard() noexcept {
            g_ref = nullptr;
            g_current = nullptr;
        }
    } context(ref, dumps.exit_drift ? &dumps : nullptr);
    if (dumps.exit_drift) require_finite_exit_drift(*dumps.exit_drift);
    if (st.gdp && dumps.mem.count("gdp_gamma")) return run_gdp_value_stage(L, st, devs, dumps, out);      // (an attention layer has no gamma: its values are a plain stage)
    return st.group ? run_group_stage(L, st, devs, dumps, out) : run_plain_stage(st.weights, L, devs, dumps, out);
}

int optiq_run_stage_buffered(int layer, int stage, int device, optiq_dumps & dumps,
                    std::map<std::string, optiq_buffer<uint8_t>> * qout,
                    const std::string & out_dir, int qtype, const optiq_dumps * ref) {
    return run_stage_impl(layer, stage, device, dumps, qout, out_dir, qtype, ref);
}

#ifndef OPTIQ_STAGE_NO_MAIN
static int main_impl(int argc, char ** argv) {
    optiq_mem::init();
    int layer = 0, stage = 0, device = -1;
    std::string dump, out, baseline, imat_path, qtype = "q4_K";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--progress" || a == "--ol-progress") {
            if (++i >= argc || !optiq_log::set_level(argv[i])) {
                fprintf(stderr, "%s requires silent, full, or verbose\n", a.c_str());
                return 1;
            }
        } else if (a == "--model") g_models.push_back(argv[++i]);
        else if (a == "--layer") layer = atoi(argv[++i]);
        else if (a == "--dump") dump = argv[++i];
        else if (a == "--out") out = argv[++i];
        else if (a == "--stage") stage = atoi(argv[++i]);
        else if (a == "--baseline") baseline = argv[++i];
        else if (a == "--imatrix") imat_path = argv[++i];
        else if (a == "--device") device = atoi(argv[++i]);
        else if (a == "--qtype") qtype = argv[++i];
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    {
        const std::map<std::string, int> types = { {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
                                                    {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K} };
        auto it = types.find(qtype);
        if (it == types.end()) { fprintf(stderr, "unknown --qtype %s (q2_K q3_K q4_K q5_K q6_K)\n", qtype.c_str()); return 1; }
        g_qtype = it->second;
    }
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    g_arch = optiq_arch_of_file(g_models.empty() ? "" : g_models[0]);
    if (!g_arch) { fprintf(stderr, "the architecture of the model is not known to OptiQ (tools/optiq/arch)\n"); return 1; }
    std::vector<std::string> all;
    for (const optiq_stage & st : g_arch->stages) all.insert(all.end(), st.weights.begin(), st.weights.end());

    if (!baseline.empty()) {
        common_imatrix imx;
        if (baseline == "imat" && !common_imatrix_load(imat_path, imx)) { fprintf(stderr, "cannot load %s\n", imat_path.c_str()); return 1; }
        for (const std::string & base : all) {
            wtensor w;
            if (!load_weight(L + base + ".weight", w)) continue;                  // the layer does not have it
            optiq_buffer<uint8_t> q, all_q;
            for (int64_t e = 0; e < w.ne2; ++e) {
                const float * im = nullptr;
                std::vector<float> iv;
                if (baseline == "imat") {
                    auto it = imx.entries.find(w.name);
                    if (it != imx.entries.end() && (int64_t) it->second.sums.size() == w.ne0 * w.ne2) {
                        const auto & en = it->second;
                        iv.resize(w.ne0);
                        const float cnt = en.counts.size() > (size_t) e ? (float) en.counts[e] : (float) en.counts[0];
                        for (int64_t l = 0; l < w.ne0; ++l) iv[l] = cnt > 0 ? en.sums[e * w.ne0 + l] / cnt : 1.0f;
                        im = iv.data();
                    }
                }
                optiq_buffer<float> xe;
                quantize_rows(w.expert(e, xe), w.ne1, w.ne0, im, q, g_qtype);
                all_q.insert(all_q.end(), q.begin(), q.end());
            }
            write_file(out + "/" + w.name + ".q", all_q.data(), all_q.size());
            printf("%-34s %s %lld x %lld x %lld\n", w.name.c_str(), baseline.c_str(), (long long) w.ne2, (long long) w.ne1, (long long) w.ne0);
        }
        return 0;
    }

    optiq_dumps D;
    D.dir = dump;
    return optiq_run_stage_buffered(layer, stage, device, D, nullptr, out, g_qtype);
}
int main(int argc, char ** argv) {
    if (optiq_print_licenses(argc, argv)) {
        return 0;
    }
    int result = 1;
    try { result = main_impl(argc, argv); }
    catch (const std::exception & e) { fprintf(stderr, "optiq-stage: %s\n", e.what()); }
    catch (...) { fprintf(stderr, "optiq-stage: unknown failure\n"); }
    optiq_prefetch_clear();
    return result;
}
#endif
