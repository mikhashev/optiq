// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The layers on the devices and the quantized rows of a tensor.
#include "internal.h"

void quant_shape(ggml_tensor & t, ggml_type type) {
    t.type  = type;
    t.ne[0] = (t.ne[0] + ggml_blck_size(type) - 1) / ggml_blck_size(type) * ggml_blck_size(type);
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = ggml_row_size(type, t.ne[0]);
    t.nb[2] = t.nb[1] * t.ne[1];
    t.nb[3] = t.nb[2] * t.ne[2];
}

optiq_residency g_res;
optiq_progress * g_outer_progress = nullptr;

bool set_quant(ggml_tensor * t, ggml_type type, const optiq_buffer<uint8_t> & q, bool reinstall) {
    auto * e = g_res.find(t);
    if (!e && g_res.enabled && t->buffer && ggml_backend_buffer_is_host(t->buffer))
        throw std::logic_error(std::string(t->name) + ": quantized rows for a tensor whose layer is not on the device");
    // a tensor in the buffer the model loaded it into is written over in place: the rows must fit the room it has there
    static std::map<const ggml_tensor *, size_t> in_place;
    if (!e && !in_place.count(t)) in_place[t] = ggml_backend_buffer_get_alloc_size(t->buffer, t);
    const int64_t ne0_before = t->ne[0];
    const auto ternary = [](ggml_type qt) { return qt == GGML_TYPE_TQ1_0 || qt == GGML_TYPE_TQ2_0; };
    // TQ matmuls can fall back to the CPU, so the scheduler's tensor copies belong to the graph built for that type.
    const bool tq_change = t->type != type && (ternary(t->type) || ternary(type));
    quant_shape(*t, type);
    const bool rebuild_graph = tq_change || t->ne[0] != ne0_before;
    const size_t room = e ? (e->quant ? e->quant_room : e->orig_room) : in_place.at(t);
    if (q.size() != ggml_nbytes(t) || q.size() > room)
        throw std::runtime_error(std::string(t->name) + ": " + std::to_string(q.size()) + " bytes of " + ggml_type_name(type) +
                                 " rows for a room of " + std::to_string(room) + (e ? "" : " (the source type is smaller than the target: run with layer residency)"));
    if (e) {
        t->data = e->quant ? e->quant : e->orig;
        if (e->quant) {
            if (reinstall && e->quant_type == type && e->quant_bytes == q.size()) return rebuild_graph;
            e->quant_type = type; e->quant_bytes = q.size();
        }
    }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
    return rebuild_graph;
}

int setup_residency(llama_model * model, const std::map<std::string, ggml_tensor *> & tmap, const std::map<std::string, int> & rows_types, const std::string & out) {
    if (g_res.enabled) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) g_res.devices.push_back(d);
        }
        if (g_res.devices.empty()) {
            LOG_ERR("layer residency needs a GPU: none found; run with OPTIQ_RESIDENT=0\n");
            return 1;
        }
        g_res.home = [model](int il) { return model->dev_layer(il); };
        g_res.out = out;
        if (const long long m = optiq_env_int("OPTIQ_RESIDENT_MARGIN_MB", -1, 0, 1 << 20); m >= 0) g_res.margin = size_t(m) << 20;   // the room a device keeps free
        for (const auto & kv : tmap) {
            int layer = -1;
            if (sscanf(kv.first.c_str(), "blk.%d.", &layer) != 1) continue;
            g_res.by_layer[layer].push_back(kv.second);
        }
        // the tensors that may get quantized rows: those of the stages that the search does, and those of method rows
        for (const auto & kv : tmap) {
            const auto rows = rows_types.find(kv.first);
            if (rows != rows_types.end()) { g_res.quant_types[kv.second] = ggml_type(rows->second); continue; }
            if (!optiq_wanted(kv.first)) continue;
            for (const auto & stage : A->stages) for (const auto & w : stage.weights) {
                int layer = -1;
                if (sscanf(kv.first.c_str(), "blk.%d.", &layer) == 1 && kv.first == "blk." + std::to_string(layer) + "." + w + ".weight")
                    g_res.quant_types[kv.second] = ggml_type(optiq_type_of(kv.first));
            }
        }
        LOG_INF("layer residency on %zu GPUs: the weights stay in host memory, the layers of a graph go to their devices while it is built\n",
                g_res.devices.size());
    }
    return 0;
}
