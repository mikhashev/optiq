// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The inputs of a stage: the dumps of the capture, read from files or from memory, and their padding to whole blocks.
#include "internal.h"

// the inputs of a weight with padded rows get the same zero channels (once: dumps shared by several weights are padded together)
void pad_dump(optiq_dump & d, int64_t n) {
    if (d.C >= n) return;
    if (!d.delta.empty()) {
        const size_t values = d.values();
        if (d.delta.size() == values) {
            const int64_t rows = (int64_t) values / d.C;
            optiq_buffer<uint16_t> padded((size_t) rows * n, (uint16_t) 0);
            const auto & delta = d.delta;
            for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, delta.data() + r * d.C, (size_t) d.C * 2);
            d.delta = std::move(padded);
        } else d.delta.clear();
    }
    if (d.half && d.delta_only) { d.C = n; return; }
    if (d.half && d.segmented_reference) {
        size_t remaining = d.reference_values / d.C;
        for (auto & segment : d.reference_segments) {
            optiq_buffer<uint16_t> padded(optiq_dump::reference_segment_rows * size_t(n), uint16_t(0));
            const auto & src = static_cast<const optiq_buffer<uint16_t> &>(segment);
            for (size_t r = 0; r < std::min(remaining, optiq_dump::reference_segment_rows); ++r)
                memcpy(padded.data() + r * n, src.data() + r * d.C, size_t(d.C) * 2);
            remaining -= std::min(remaining, optiq_dump::reference_segment_rows);
            segment = std::move(padded);
        }
        d.reference_values = d.reference_values / d.C * n;
        d.C = n;
        return;
    }
    if (d.half) {                                         // a dump of the vanilla reference: the rows in bf16 (a zero is a zero in both)
        const int64_t rows = (int64_t) d.Xh.size() / d.C;
        optiq_buffer<uint16_t> padded((size_t) rows * n, (uint16_t) 0);
        for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, d.Xh.data() + r * d.C, (size_t) d.C * 2);
        d.Xh = std::move(padded);
        d.C = n;
        return;
    }
    if (!d.Xb.empty()) {                                  // the compressed rows of a capture (bf16)
        const int64_t rows = (int64_t) d.Xb.size() / d.C;
        optiq_buffer<uint16_t> padded((size_t) rows * n, (uint16_t) 0);
        const uint16_t * src = static_cast<const optiq_buffer<uint16_t> &>(d.Xb).data();
        uint16_t * dst = padded.data();
        par_for(rows, [&](int64_t b, int64_t e) { for (int64_t r = b; r < e; ++r) memcpy(dst + r * n, src + r * d.C, (size_t) d.C * 2); }, 1024);
        d.Xb = std::move(padded);
        d.C = n;
        return;
    }
    const int64_t rows = (int64_t) d.X.size() / d.C;
    optiq_buffer<float> padded((size_t) rows * n, 0.0f);
    for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, d.X.data() + r * d.C, (size_t) d.C * 4);
    d.X = std::move(padded);
    d.C = n;
}

static bool load_dump(const std::string & pfx, dumpf & d) {
    std::ifstream sh(pfx + ".shape");
    if (!sh) return false;
    std::vector<std::array<int64_t, 3>> shapes;
    int64_t a, b, c;
    while (sh >> a >> b >> c) shapes.push_back({a, b, c});
    d.C = shapes[0][0]; d.ne1 = shapes[0][1];
    {
        std::ifstream f(pfx + ".f32", std::ios::binary | std::ios::ate);
        const size_t bytes = f.tellg();
        d.X.resize_uninitialized(bytes / 4);
        if (!read_par(pfx + ".f32", 0, d.X.data(), bytes)) return false;
    }
    std::ifstream is(pfx + ".idshape");
    if (is) {
        std::vector<std::pair<int64_t, int64_t>> ish;
        while (is >> a >> b) ish.push_back({a, b});
        d.nu = ish[0].first;
        const int64_t nt = ish[0].second;
        std::ifstream fi(pfx + ".ids", std::ios::binary | std::ios::ate);
        const size_t ib = fi.tellg();
        std::vector<int32_t> raw(ib / 4);
        if (!read_par(pfx + ".ids", 0, raw.data(), ib)) return false;
        const int64_t per = (int64_t) raw.size() / (int64_t) ish.size();
        const int64_t stride = nt > 1 ? (per - d.nu) / (nt - 1) : d.nu;
        d.ids.resize(ish.size() * nt * d.nu);
        par_for((int64_t) ish.size(), [&](int64_t b0, int64_t b1) {
            for (int64_t bch = b0; bch < b1; ++bch)
                for (int64_t t = 0; t < nt; ++t)
                    for (int64_t k = 0; k < d.nu; ++k) d.ids[(bch * nt + t) * d.nu + k] = raw[bch * per + t * stride + k];
        });
    }
    std::ifstream meta(pfx + ".layout");
    if (meta) meta >> d.token_stride >> d.slot_routing >> d.weight_rows >> d.weight_groups >> d.sequence_length;
    return true;
}

// weights fed by the same node of the graph (gate and up of the experts, of the shared expert) share one dump: in memory
// the same object, on disk the dump of the second is only <prefix>.alias with the prefix of the first
std::shared_ptr<dumpf> get_dump(optiq_dumps & D, const std::string & name) {
    auto it = D.mem.find(name);
    if (it != D.mem.end()) return it->second;
    std::string pfx = D.dir + name, key = pfx;
    {
        std::ifstream a(pfx + ".alias");
        std::string t;
        if (a && std::getline(a, t) && !t.empty()) key = t;
    }
    for (auto & kv : D.mem) {                        // an alias of something already loaded
        if (D.dir + kv.first == key) { D.mem[name] = kv.second; return kv.second; }
    }
    auto d = std::make_shared<dumpf>();
    if (!load_dump(key, *d)) return nullptr;
    D.mem[name] = d;
    return d;
}
