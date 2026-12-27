// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The state of a capture and what a batch must have produced for it.
#include "internal.h"

capture C;
capture * side = nullptr;
const optiq_arch * A = nullptr;

// true when the stage has everything it needs from this batch: the graph can stop
bool stage_done() {
    // a carry has what it needs once the output of its layer is taken (a stage riding on it may still want the rest of the graph)
    if (C.want_out) return C.out_seen;
    if (C.export_out || C.measure_exit || !C.pending.empty() || C.want.empty()) {
        return false;
    }
    for (const auto & k : C.want) {
        const auto it = C.seen.find(k);
        if (it == C.seen.end() || it->second < C.visits) {
            return false;
        }
    }
    return true;
}

// both captures of the decode have what they need from it
bool captures_done() {
    if (!stage_done()) return false;
    if (!side) return true;
    side_swap s;
    return stage_done();
}

// what a batch must have produced for a capture: every wanted dump on every visit, and no routed input without its
// router weights (a missing one is a wrong graph or a wrong expectation, not something to go on with)
void check_batch() {
    for (const auto & k : C.want) {
        const auto s = C.seen.find(k);
        if (s == C.seen.end() || s->second < C.visits) {
            throw std::runtime_error("layer " + std::to_string(C.layer) + " stage " + std::to_string(C.stage) + ": " + k +
                                     " was captured " + std::to_string(s == C.seen.end() ? 0 : s->second) + " of " + std::to_string(C.visits) + " times in a batch");
        }
    }
    if (!C.pending.empty()) throw std::runtime_error("unpaired loop routing capture");
    C.route_rows.clear();
}

optiq_buffer<uint8_t> raw(const ggml_tensor * t) {
    optiq_buffer<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    return b;
}

// the CUDA device a tensor of the graph is on, or -1 (host memory, another backend)
int tensor_device(const ggml_tensor * t) {
    if (!t->buffer || ggml_backend_buffer_is_host(t->buffer) || !t->data) return -1;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, t->data) != cudaSuccess) { cudaGetLastError(); return -1; }
    return attr.type == cudaMemoryTypeDevice ? attr.device : -1;
}

// analysis mode: the dumps of a stage as files <dir>/ad.<name>.f32 / .shape / .ids / .idshape, a shared dump once and
// the others as <name>.alias
void save_dumps(const optiq_dumps & D, const std::string & dir) {
    std::map<const optiq_dump *, std::string> first;
    auto put = [](const std::string & path, const void * p, size_t n, const char * mode) {
        FILE * f = fopen(path.c_str(), mode);
        if (!f) throw std::system_error(errno, std::generic_category(), path);
        const bool ok = fwrite(p, 1, n, f) == n;
        if (fclose(f) != 0 || !ok) throw std::runtime_error("cannot write " + path);
    };
    for (const auto & kv : D.mem) {
        const std::string pfx = dir + "/ad." + kv.first;
        auto it = first.find(kv.second.get());
        if (it != first.end()) {
            put(pfx + ".alias", it->second.data(), it->second.size(), "w");
            continue;
        }
        first[kv.second.get()] = pfx;
        const optiq_dump & d = *kv.second;
        put(pfx + ".f32", d.X.data(), d.X.size() * 4, "wb");
        const std::string sh = std::to_string(d.C) + " " + std::to_string(d.X.size() / std::max<int64_t>(d.C, 1)) + " 1\n";
        put(pfx + ".shape", sh.data(), sh.size(), "w");
        const std::string layout = std::to_string(d.token_stride) + " " + std::to_string(d.slot_routing) + " " +
            std::to_string(d.weight_rows) + " " + std::to_string(d.weight_groups) + " " + std::to_string(d.sequence_length) + "\n";
        put(pfx + ".layout", layout.data(), layout.size(), "w");
        if (d.nu > 0) {
            put(pfx + ".ids", d.ids.data(), d.ids.size() * 4, "wb");
            const std::string is = std::to_string(d.nu) + " " + std::to_string(d.ids.size() / d.nu) + "\n";
            put(pfx + ".idshape", is.data(), is.size(), "w");
        }
    }
}
