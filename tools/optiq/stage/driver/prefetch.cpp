// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// What depends on the weights only is made ahead by background threads: the bf16 weights as float and their plain quantization.
#include "internal.h"

static std::mutex g_prep_mu;
static std::map<std::string, std::shared_future<std::shared_ptr<prepared>>> g_prep;
static std::vector<std::future<void>> g_prep_threads;

static std::shared_ptr<prepared> prepare_tensor(const std::string & name) {
    auto p = std::make_shared<prepared>();
    if (!load_weight(name, p->w)) return nullptr;
    p->qt = type_for(name);
    if (!p->w.data.empty()) {
        quantize_rows(p->w.data.data(), p->w.ne1 * p->w.ne2, p->w.ne0, nullptr, p->plain, p->qt);
        return p;
    }
    // a bank kept as the file has it: an expert at a time as floats, into its place in the plain rows
    const size_t rb = ggml_row_size((ggml_type) p->qt, p->w.ne0) * (size_t) p->w.ne1;
    p->plain.resize_uninitialized(rb * (size_t) p->w.ne2);
    optiq_buffer<float> x;
    optiq_buffer<uint8_t> q;
    for (int64_t e = 0; e < p->w.ne2; ++e) {
        quantize_rows(p->w.expert(e, x), p->w.ne1, p->w.ne0, nullptr, q, p->qt);
        std::memcpy(p->plain.data() + (size_t) e * rb, q.data(), rb);
    }
    return p;
}

void put_tensor(const std::string & name, std::shared_ptr<prepared> p) {
    std::promise<std::shared_ptr<prepared>> pr;
    pr.set_value(std::move(p));
    std::lock_guard<std::mutex> lk(g_prep_mu);
    g_prep[name] = pr.get_future().share();
}

static std::shared_ptr<prepared> take_tensor_original(const std::string & name) {
    std::shared_future<std::shared_ptr<prepared>> f;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        auto it = g_prep.find(name);
        if (it != g_prep.end()) { f = it->second; g_prep.erase(it); }
    }
    return f.valid() ? f.get() : prepare_tensor(name);
}

// Read only the GGUF tensor descriptor. The expansion point is the installed
// quantized tensor, not a new quantization of the original weight payload.
static bool load_weight_geometry(const std::string & name, wtensor & w) {
    const weight_location * l = locate_weight(name);
    if (!l) return false;
    w.name = name;
    w.ne0_orig = w.ne0 = l->ne[0];
    w.ne1 = l->ne[1];
    w.ne2 = l->ne[2] * l->ne[3];
    return true;
}

static std::shared_ptr<prepared> prepare_current_tensor(const std::string & name, const optiq_buffer<uint8_t> & q) {
    auto p = std::make_shared<prepared>();
    if (!load_weight_geometry(name, p->w)) throw std::runtime_error("missing current weight geometry: " + name);
    p->qt = type_for(name);
    auto & w = p->w;
    const auto type = (ggml_type) p->qt;
    const auto * tr = ggml_get_type_traits(type);
    const int64_t block = ggml_blck_size(type);
    if (!tr || !tr->to_float || block <= 0 || w.ne0 <= 0 || w.ne1 <= 0 || w.ne2 <= 0 ||
        w.ne0 > std::numeric_limits<int64_t>::max() - (block - 1) ||
        w.ne1 > std::numeric_limits<int64_t>::max() / w.ne2)
        throw std::runtime_error("invalid current weight geometry: " + name);
    w.ne0 = ((w.ne0 + block - 1) / block) * block;
    const int64_t rows = w.ne1 * w.ne2;
    const size_t rs = ggml_row_size(type, w.ne0);
    if (!rs || q.size() % rs || q.size() / rs != (size_t) rows ||
        rows > std::numeric_limits<int64_t>::max() / w.ne0 ||
        (size_t) rows > SIZE_MAX / sizeof(float) / (size_t) w.ne0)
        throw std::runtime_error("current row geometry mismatch: " + name);
    p->current = &q;
    if (w.ne2 > 1) {
        // a bank: its current rows as they are, made floats an expert at a time (as a bank of the file)
        w.raw = q;
        w.type = type;
        w.ne0_src = w.ne0;
        return p;
    }
    w.data.resize((size_t) rows * w.ne0);
    float * dst = w.data.data();
    // Each task starts at a quantized row boundary. Decode directly into the
    // final padded FP32 weight buffer, without an original-weight allocation.
    par_for(rows, [&](int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r)
            tr->to_float(q.data() + (size_t) r * rs, dst + (size_t) r * w.ne0, w.ne0);
    }, 64);
    p->current = &q;
    return p;
}

const optiq_dumps * g_current = nullptr;
std::shared_ptr<prepared> take_tensor(const std::string & name) {
    if (g_current) {
        const auto it = g_current->current_rows.find(name);
        if (it != g_current->current_rows.end()) {
            // Do not consume a prefetched original as the expansion point.
            { std::lock_guard<std::mutex> lk(g_prep_mu); g_prep.erase(name); }
            return prepare_current_tensor(name, it->second);
        }
    }
    return take_tensor_original(name);
}

void optiq_prefetch_layer(int layer, int qtype) {
    g_qtype = qtype;
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    std::vector<std::pair<std::string, std::promise<std::shared_ptr<prepared>>>> jobs;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        for (const optiq_stage & st : g_arch->stages) {
            for (const std::string & b : st.weights) {
                const std::string name = L + b + ".weight";
                if (g_prep.count(name) || !wanted(name)) continue;
                jobs.emplace_back(name, std::promise<std::shared_ptr<prepared>>());
                g_prep[name] = jobs.back().second.get_future().share();
            }
        }
    }
    {   // the threads of the earlier layers are done: join them (a finished thread keeps its stack and its allocator arena until then)
        std::lock_guard<std::mutex> lk(g_prep_mu);
        for (auto it = g_prep_threads.begin(); it != g_prep_threads.end();) {
            if (it->wait_for(std::chrono::seconds(0)) == std::future_status::ready) it = g_prep_threads.erase(it); else ++it;
        }
    }
    g_prep_threads.push_back(std::async(std::launch::async, [jobs = std::move(jobs)]() mutable {
        for (auto & j : jobs) {
            try { j.second.set_value(prepare_tensor(j.first)); } catch (...) { j.second.set_value(nullptr); }
        }
    }));
}

// Waits for the background threads and drops what they made and nobody took (the weights of a stage that was skipped). The
// buffers free into the RAM accounting of optiq-storage, which is a function-local static built after g_prep: left to the static
// destructors they would free into an accounting that is already gone
void optiq_prefetch_clear() {
    std::vector<std::future<void>> threads;
    std::map<std::string, std::shared_future<std::shared_ptr<prepared>>> left;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        threads.swap(g_prep_threads);
    }
    for (auto & t : threads) t.wait();
    threads.clear();
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        left.swap(g_prep);
    }
    left.clear();
}
