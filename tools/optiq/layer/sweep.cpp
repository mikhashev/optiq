// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The sweep: the model is loaded once and the layers go one after the other, each stage captured, searched and swapped in.
#include "internal.h"

int layer_main(int argc, char ** argv) {
    optiq_mem::init();
    std::setlocale(LC_NUMERIC, "C");
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);

    options o;
    if (const int rc = parse_options(argc, argv, o); rc >= 0) return rc;
    int & from = o.from; int & to = o.to; int & n_seqs = o.n_seqs; int & n_chunks = o.n_chunks; int & seed = o.seed; int & device = o.device; int & par = o.par;
    bool & quantize = o.quantize; bool & vanilla_ref = o.vanilla_ref;
    std::string & dir = o.dir; std::string & out = o.out; std::string & qtype_name = o.qtype_name;
    std::string & load_rows = o.load_rows; std::string & imatrix_file = o.imatrix_file;
    std::vector<char *> & args = o.args;
    ggml_type & qtype = o.qtype;
    std::map<std::string, int> & recipe_types = o.recipe_types; std::set<std::string> & recipe_skip = o.recipe_skip; std::map<std::string, int> & rows_types = o.rows_types;

    common_params params;
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    if (params.n_ctx <= 0) {
        params.n_ctx = 512;
    }
    const int seq_len = params.n_ctx;                  // tokens of a sequence, BOS included
    g_seq_len = seq_len;
    // `par` sequences per decode, a sequence id each, the whole batch in one ubatch (the sequences are of one length: the equal
    // split takes them all, in order). Every sequence has a cache of its own, as a sequence has when the model runs: its
    // attention is the flash attention of inference over its own cells (a unified cache attends over the cells of all of them
    // through a mask, as the attention over the rows of a sequence exists only for one query per sequence)
    params.n_parallel = par;
    params.kv_unified = false;
    params.n_ctx = seq_len * par;
    params.n_batch = params.n_ubatch = params.n_ctx;
    params.warmup = false;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = nullptr;
    // Layer residency (optiq_residency; OPTIQ_RESIDENT=0: the whole model on the devices, as llama places it). llama spreads the layers
    // over the GPUs as usual (the cache of a layer, the device its tensors go to first); the output head, which no graph builds, stays
    // on the host. The weights are not repacked for the CPU (the device copy is taken from the bytes as the file has them)
    g_res.enabled = optiq_env_bool("OPTIQ_RESIDENT", true);
    if (g_res.enabled) {
        if (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides.front().pattern) {
            LOG_ERR("layer residency places the tensors itself: drop -ot / --override-tensor, or run with OPTIQ_RESIDENT=0\n");
            return 1;
        }
        static const char * const host_tensors[] = { "^blk\\.", "^output\\." };
        params.tensor_buft_overrides.clear();
        for (const char * pattern : host_tensors) params.tensor_buft_overrides.push_back({ pattern, ggml_backend_cpu_buffer_type() });
        params.tensor_buft_overrides.push_back({ nullptr, nullptr });
        params.n_gpu_layers = -2;                          // every layer on a GPU: its cache and its compute
        params.fit_params = false;
        params.no_extra_bufts = true;
        params.no_op_offload = true;                       // a graph only builds resident layers: nothing to offload per op
    }

    setenv("QS_START", "0", 1);
    setenv("QS_STOP", "-1", 1);
    setenv("OPTIQ_NO_PREFETCH", "1", 0);                   // the weights are faulted in as the layers are built (OPTIQ_NO_PREFETCH=0 populates the whole file)
    llama_backend_init();
    LOG_INF("%s\n", optiq_mem::describe().c_str());
    auto init = common_init_from_params(params, true);
    llama_model * model = init->model();
    if (!model) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const llama_token bos = llama_vocab_bos(vocab);
    const int per = seq_len - (add_bos ? 1 : 0);

    std::vector<std::vector<llama_token>> chunks = make_chunks(vocab, params, per, seed, n_seqs, n_chunks);
    {   // without --ol-to the search goes to the last layer of the model
        const int n_layer = llama_model_n_layer(model);
        if (to >= n_layer) {
            LOG_WRN("--ol-to %d is past the last layer, using %d\n", to, n_layer - 1);
        }
        if (to < 0 || to >= n_layer) {
            to = n_layer - 1;
        }
    }
    LOG_INF("%zu sequences of %d tokens (%d random, rest text), %d per decode, layers %d..%d, %s\n", chunks.size(), seq_len, n_seqs, par, from, to, qtype_name.c_str());

    std::string arch_name_s;
    {
        char arch_name[64] = { 0 };
        llama_model_meta_val_str(model, "general.architecture", arch_name, sizeof(arch_name));
        A = optiq_arch_find(arch_name);
        arch_name_s = arch_name;
        if (!A) {
            LOG_ERR("the architecture '%s' is not known to OptiQ (tools/optiq/arch)\n", arch_name);
            return 1;
        }
        optiq_set_arch(A);
        optiq_set_relu_clamp(model->hparams.relu_clamp);         // (the derivative of the relu^2 of the feed-forward blocks has it)
        g_block_size = A->blocks ? (int) model->hparams.attn_res_block_size : 0;
        if (quantize && !imatrix_file.empty()) {
            // the importance matrix of the calibration text, from llama-imatrix on the same text and chunks: the start of the
            // search of every K-quant is then the stock quantizer's own start of the tensor
            static common_imatrix imatrix;
            if (!common_imatrix_load(imatrix_file, imatrix)) throw std::runtime_error("cannot load the importance matrix: " + imatrix_file);
            LOG_INF("OptiQ: importance matrix of %d chunks, %zu tensors: the search starts from the stock quantization\n", imatrix.chunk_count, imatrix.entries.size());
            optiq_set_imatrix(&imatrix);
        }
    }

    std::vector<recipe_entry> done_tensors;                     // what OptiQ quantized, for the recipe it writes
    std::map<std::string, ggml_tensor *> tmap;
    static std::set<std::string> have;
    for (const auto & kv : llama_internal_get_tensor_map(model)) {
        tmap[kv.first] = kv.second;
        have.insert(kv.first);
    }
    optiq_set_present(&have);
    std::filesystem::create_directories(out);
    // A source tensor in a type the search does that is not larger than its target (the MXFP4 experts of a native FP4 model
    // under q4_K, a q8_0 tensor under q8_0) is searched in its own type: the same size and the same kernels as the source,
    // with the search's error instead of the source's. A larger target would only be bloat over the same information
    {
        size_t native = 0;
        auto bpw = [](ggml_type t) { return double(ggml_type_size(t)) * 8.0 / double(ggml_blck_size(t)); };
        for (const auto & kv : tmap) {
            const ggml_type source = kv.second->type, target = ggml_type(optiq_type_of(kv.first));
            if (source == target || !searchable(source) || !optiq_wanted(kv.first) || rows_types.count(kv.first)) continue;
            if (kv.second->ne[0] % ggml_blck_size(source) || bpw(source) > bpw(target)) continue;
            bool staged = false;
            for (const auto & stage : A->stages) for (const auto & w : stage.weights) {
                int layer = -1;
                if (sscanf(kv.first.c_str(), "blk.%d.", &layer) == 1 && kv.first == "blk." + std::to_string(layer) + "." + w + ".weight") staged = true;
            }
            if (!staged) continue;
            recipe_types[kv.first] = source;
            ++native;
        }
        if (native) {
            optiq_set_recipe(recipe_types, recipe_skip, (int) qtype);
            LOG_INF("%zu tensors of the source are not larger than their target: they are searched in their own type\n", native);
        }
    }
    struct residency_release { ~residency_release() { g_res.release(); g_res.enabled = false; } } residency_guard;
    if (const int rc = setup_residency(model, tmap, rows_types, out)) return rc;

    // The vanilla reference needs a layer to be a function of the stream that enters it alone (and of the inputs of the block starts, which are
    // kept with their distances): not a looped model (the core layers run from the embeddings), not a layer that reads the cache of an earlier one
    bool use_ref = vanilla_ref && quantize;
    if (use_ref) {
        std::string why;
        if (A->replay_prefix) why = "the architecture requires its full prefix state (residual-only vanilla injection is not valid)";
        else for (int k = from; k <= to && why.empty(); ++k) if ((int) model->hparams.kv_source(k) < k) why = "a layer reads the cache of an earlier one";
        if (!why.empty()) {
            LOG_WRN("the vanilla reference is off: %s\n", why.c_str());
            use_ref = false;
        }
    }
    // a tensor as the model file has it (type and row widths as the graph reads them, and the bytes), and the rows it holds when it is quantized
    struct tensor_ref { ggml_type type = GGML_TYPE_F32; int64_t ne0 = 0; size_t nb[4] = { 0, 0, 0, 0 }; optiq_buffer<uint8_t> bytes; };
    struct tensor_q { ggml_type type = GGML_TYPE_F32; optiq_buffer<uint8_t> bytes; };
    uint64_t snapshot_bytes = 0, restore_bytes = 0, install_bytes = 0;   // weight traffic over the bus, for the log
    auto snapshot = [&](const ggml_tensor * t) {
        tensor_ref r;
        r.type = t->type; r.ne0 = t->ne[0];
        for (int i = 0; i < 4; ++i) r.nb[i] = t->nb[i];
        if (!g_res.dual(t)) {                              // a resident tensor with a room of its own keeps its loaded bytes on the device
            r.bytes = raw(t);
            snapshot_bytes += r.bytes.size();
        }
        return r;
    };
    // the way back to the vanilla tensor: its type and strides as they were, and its bytes: those it kept on the device, or the
    // snapshot over the quantized rows (they shared the room)
    auto restore = [&](ggml_tensor * t, const tensor_ref & r) {
        t->type = r.type; t->ne[0] = r.ne0;
        for (int i = 0; i < 4; ++i) t->nb[i] = r.nb[i];
        if (auto * e = g_res.find(t)) {
            t->data = e->orig;
            if (e->quant) return;
        }
        if (r.bytes.size() != ggml_nbytes(t)) throw std::logic_error(std::string(t->name) + ": no snapshot of the vanilla tensor");
        ggml_backend_tensor_set(t, r.bytes.data(), 0, r.bytes.size());
        restore_bytes += r.bytes.size();
    };
    // Only the current layer needs both versions for the vanilla reference.
    std::map<std::string, tensor_ref> layer_ref;
    std::map<std::string, tensor_q> layer_q;
    // the saved rows <dir>/<name>.q of a tensor into the model (their room is checked by set_quant: a resident tensor has room
    // for rows larger than its source, a tensor in place only for what it had)
    auto load_method_rows = [&](const std::string & name, ggml_type type, bool keep_reference, const std::string & dir) {
        auto * tensor = tmap.at(name);
        const int64_t width = (tensor->ne[0] + ggml_blck_size(type) - 1) / ggml_blck_size(type) * ggml_blck_size(type);
        const size_t bytes = ggml_row_size(type, width) * size_t(ggml_nelements(tensor) / tensor->ne[0]);
        const auto source = std::filesystem::path(dir) / (name + ".q");
        if (!std::filesystem::exists(source) || std::filesystem::file_size(source) != bytes)
            throw std::runtime_error("invalid saved rows: " + source.string());
        optiq_buffer<uint8_t> rows(bytes);
        std::ifstream f(source, std::ios::binary);
        if (!f.read(reinterpret_cast<char *>(rows.data()), std::streamsize(bytes)))
            throw std::runtime_error("cannot read saved rows: " + source.string());
        if (keep_reference) layer_ref[name] = snapshot(tensor);
        const bool rebuild_graph = set_quant(tensor, type, rows);
        if (keep_reference) layer_q[name] = { type, std::move(rows) };
        const auto destination = std::filesystem::path(out) / source.filename();
        if (!std::filesystem::exists(destination) || !std::filesystem::equivalent(source, destination))
            std::filesystem::copy_file(source, destination, std::filesystem::copy_options::overwrite_existing);
        done_tensors.push_back({name, ggml_type_name(type), "optiq"});
        return rebuild_graph;
    };
    // The saved rows (--ol-load-rows: the tensors of the layers below --ol-from, and the tensors of method rows on any layer) are
    // the weights of their tensors from the moment the sweep reaches their layer: every one is pending until then. A layer is
    // built with the bf16 tensors of the layers after it, as in the search, and the carry of a layer below --ol-from runs it
    // on its saved rows (and, with the vanilla reference, on its bf16 tensors from the vanilla stream)
    if (!load_rows.empty()) {
        if (from <= 0 && rows_types.empty()) throw std::runtime_error("--ol-load-rows requires --ol-from > 0 or tensors of method rows in the recipe");
        size_t below = 0;
        for (int L = 0; L < from; ++L) for (const auto & stage : A->stages) for (const auto & base : stage.weights) {
            const std::string name = "blk." + std::to_string(L) + "." + base + ".weight";
            if (!tmap.count(name) || !optiq_wanted(name) || g_res.pending.count(name)) continue;
            g_res.pending[name] = { ggml_type(optiq_type_of(name)), load_rows };
            ++below;
        }
        size_t rows = 0;
        for (const auto & kv : rows_types) {
            if (!tmap.count(kv.first)) continue;
            g_res.pending[kv.first] = { ggml_type(kv.second), load_rows };
            ++rows;
        }
        if (below) LOG_INF("saved rows: %zu tensors of layers 0..%d, installed as the sweep carries their layers\n", below, from - 1);
        if (rows) LOG_INF("method rows: %zu tensors taken from %s as they are, installed on entry to their layer\n", rows, load_rows.c_str());
    }
    // the pending rows of the layers [first, last] of a graph whose layer turn has come (layer `upto` itself with its vanilla
    // snapshot when the reference needs it); true when the graph needs to be rebuilt
    auto install_pending = [&](int first, int last, int upto, bool keep_reference) {
        bool rebuild_graph = false;
        for (auto it = g_res.pending.begin(); it != g_res.pending.end();) {
            int layer = -1;
            if (sscanf(it->first.c_str(), "blk.%d.", &layer) != 1 || layer < first || layer > last || layer > upto) { ++it; continue; }
            const auto name = it->first;
            const auto rows = it->second;
            it = g_res.pending.erase(it);
            rebuild_graph = load_method_rows(name, rows.type, keep_reference && layer == upto, rows.dir) || rebuild_graph;
        }
        return rebuild_graph;
    };
    LOG_INF("CPU pipeline: %zu copy workers, 2 pinned capture slots, up to 2 prefetched inputs\n", optiq_copies().threads());
    auto save_recipe = [&](int last) {
        const std::string path = out + "/optiq.yaml", temporary = path + ".tmp";
        std::map<std::string, recipe_entry> all;
        int first = load_rows.empty() ? from : 0;
        recipe old; std::string error;
        if (recipe_read(path, old, error)) for (const auto & e : old.tensors) {
            int L = -1;
            if (sscanf(e.name.c_str(), "blk.%d.", &L) == 1 && L < from) { all[e.name] = e; first = std::min(first, L); }
        }
        for (const auto & e : done_tensors) all[e.name] = e;
        try {
            std::ofstream f(temporary);
            f << "# Completed OptiQ layers; raw rows in <name>.q\nversion: 1\ndefault_type: " << ggml_type_name(qtype)
              << "\nlayers: " << first << "-" << last << "\nsequences: " << n_seqs << "\nchunks: " << n_chunks
              << "\nseq_len: " << seq_len << "\nseed: " << seed << "\ntensors:\n";
            for (const auto & kv : all) f << "  - {name: " << kv.second.name << ", type: " << kv.second.type << ", method: " << kv.second.method << "}\n";
            f.close();
            if (!f) throw std::runtime_error("cannot write recipe checkpoint");
            std::filesystem::rename(temporary, path);
        } catch (...) {
            std::error_code ec; std::filesystem::remove(temporary, ec); throw;
        }
    };
    C.n_batches = (chunks.size() + par - 1) / par;

    llama_context * ctx = nullptr;
    // The reference and quantized states use separate contexts when their graph widths or backend placements differ.
    llama_context * ctx_other = nullptr;
    struct context_cleanup {
        llama_context * & ctx;
        llama_context * & other;
        ~context_cleanup() { if (ctx) llama_free(ctx); if (other) llama_free(other); }
    } context_guard{ctx, ctx_other};
    auto new_ctx = [&](int start, int stop) {
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        setenv("QS_START", std::to_string(start).c_str(), 1);
        setenv("QS_STOP", std::to_string(stop).c_str(), 1);
        // the layers the graph builds go to the device (the others leave it), and those of them the sweep has passed get their
        // rows, before the graph is built on their widths
        if (g_res.enabled) {
            std::set<int> layers;
            for (int l = start; l <= stop; ++l) layers.insert(l);
            g_res.place(layers);
        }
        install_pending(start, stop, C.layer - 1, false);
        llama_context_params cp = common_context_params_to_llama(params);
        ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            LOG_ERR("failed to create a context\n");
            throw std::runtime_error("failed to create layer context");
        }
    };
    // The vanilla reference of the layer being run. The tensors of the layer are swapped into the model stage by stage; `layer_q` holds the rows of
    // those that are quantized now, `layer_ref` how each of them was (taken just before it was swapped, when it was still bf16)
    bool ctx_swapped = false;                             // ctx is the reference context, ctx_other the quantized one
    // the layer to its bf16 self, and back: the tensors that hold quantized rows get their bf16 type, strides and bytes, and the context built for that
    // state is the one in use
    auto to_vanilla = [&]() {
        for (const auto & kv : layer_q) restore(tmap.at(kv.first), layer_ref.at(kv.first));
        if (ctx_other && !ctx_swapped) { std::swap(ctx, ctx_other); ctx_swapped = true; }
    };
    auto to_quant = [&]() {
        for (const auto & kv : layer_q) {
            ggml_tensor * t = tmap.at(kv.first);
            if (!g_res.dual(t)) install_bytes += kv.second.bytes.size();
            set_quant(t, kv.second.type, kv.second.bytes, true);
        }
        if (ctx_other && ctx_swapped) { std::swap(ctx, ctx_other); ctx_swapped = false; }
    };
    // runs the whole sample set through the built layers, `par` sequences per decode; the stream entering them comes
    // from `in` (or the embeddings when null), the stream leaving layer `layer` is stored in `outs` when asked for
    const size_t seq_tokens = (size_t) (per + (add_bos ? 1 : 0));    using streams = optiq_streams;
    // consume_in: `in` is read for the last time (the pass that makes the stream of the next layer): a sequence is freed as soon as its
    // batch has been decoded, so the stream that leaves and the one that enters are not both resident
    // delta: the stream that enters is `in` minus delta (the stream of the vanilla model: `in` is the carried one, delta its distance from it).
    // extra_delta: the same for the further inputs of the layer (`optiq_blk<j>`, the inputs of the block starts): each is injected minus its own distance
    // [first_batch, end_batch): the batches of `par` sequences to run, the rest of `outs` is left as it is (the carry of a group of batches)
    auto run_all = [&](const streams * in, streams * outs, const std::map<std::string, const streams *> * extra = nullptr, bool consume_in = false,
                       const optiq_deltas * delta = nullptr, size_t first_batch = 0, size_t end_batch = SIZE_MAX,
                       const std::map<std::string, const optiq_deltas *> * extra_delta = nullptr) {
        const size_t c_begin = std::min(chunks.size(), first_batch * (size_t) par), c_end = std::min(chunks.size(), end_batch == SIZE_MAX ? chunks.size() : end_batch * (size_t) par);
        if (outs && outs->size() != chunks.size()) {
            outs->assign(chunks.size(), {});
        }
        C.want_out = outs != nullptr;
        const std::string phase = std::string(outs ? "carry" : "capture") +
                                  (C.half || delta ? " / vanilla" : "");
        // (a capture made by groups of batches has one bar of its own over all of them, not one for every group)
        optiq_progress progress(optiq_log::scope(C.layer, C.stage), phase, int64_t((c_end - c_begin + par - 1) / par), !g_outer_progress, "batches");
        optiq_capture_queue writer;
        C.writer = &writer; C.out = outs;
        if (side) {
            // (on a stage capture or on a carry: the carried output stays the primary capture's)
            if (C.export_out || C.measure_exit) throw std::logic_error("a side capture does not ride on the exit of a core");
            side->writer = &writer;
        }
        struct capture_reset {
            ~capture_reset() {
                C.writer = nullptr; C.out = nullptr; C.inject = nullptr; C.extra.clear(); C.want_out = false;
                if (side) side->writer = nullptr;
            }
        } capture_guard;
        struct prepared_input {
            optiq_owned_array<float> inject;
            std::map<std::string, optiq_owned_array<float>> extra;
        };
        auto prepare = [&](size_t index) {
            prepared_input result;
            const size_t first = c_begin + index * par, count = std::min<size_t>(par, c_end - first);
            std::vector<optiq_copy_region> regions;
            auto gather = [&](const streams & source, optiq_owned_array<float> & target) {
                size_t total = 0;
                for (size_t k = 0; k < count; ++k) {
                    if (source[first + k].size() > SIZE_MAX - total) throw std::length_error("carried stream size overflow");
                    total += source[first + k].size();
                }
                target = optiq_owned_array<float>(total);
                size_t offset = 0;
                for (size_t k = 0; k < count; ++k) {
                    const auto & state = source[first + k];
                    if (!state.empty()) regions.push_back({target.data() + offset, state.data(), state.size() * sizeof(float)});
                    offset += state.size();
                }
            };
            if (in) gather(*in, result.inject);
            if (extra) for (const auto & kv : *extra) gather(*kv.second, result.extra[kv.first]);
            optiq_copies().copy(regions);
            if (in && delta) subtract_delta(result.inject, first, count, *in, *delta);
            if (extra && extra_delta) {
                // the same for every further input that has a distance (a block start the layer mixes in: the vanilla model had its own stream there)
                for (const auto & kv : *extra_delta) {
                    const auto e = extra->find(kv.first);
                    if (e != extra->end() && result.extra.count(kv.first)) subtract_delta(result.extra[kv.first], first, count, *e->second, *kv.second);
                }
            }
            return result;
        };
        optiq_prefetch<prepared_input> prepared((c_end - c_begin + par - 1) / par, prepare, in || (extra && !extra->empty()));
        double t_build = 0, t_proc = 0;
        C.t_dump = 0;
        auto clk = [] { return std::chrono::steady_clock::now(); };
        auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        for (size_t c0 = c_begin; c0 < c_end; c0 += par) {
            const auto tb0 = clk();
            const size_t ns = std::min<size_t>(par, c_end - c0);
            common_batch batch(ctx);
            for (size_t k = 0; k < ns; ++k) {
                int pos = 0;
                if (add_bos) {
                    batch.add(bos, pos++, (llama_seq_id) k, true);
                }
                for (llama_token t : chunks[c0 + k]) {
                    batch.add(t, pos++, (llama_seq_id) k, true);
                }
            }
            optiq_mem::check_exhausted();
            auto input = prepared.next();
            C.inject = in ? &input.inject : nullptr;
            C.extra = std::move(input.extra);
            auto reset_batch = [&]() {
                C.out_first = c0; C.out_count = ns; C.out_tokens = seq_tokens; C.out_seen = false;
                C.seen.clear();
                C.pending.clear(); C.route_rows.clear();
                C.by_ptr.clear();
                C.occ.clear();
                C.error.clear();
            };
            reset_batch();
            if (side) { side_swap s; reset_batch(); }
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto tb1 = clk();
            const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (!C.error.empty()) throw std::runtime_error(C.error);
            if (side && !side->error.empty()) throw std::runtime_error("side capture: " + side->error);
            if (rc != 0 && !(rc == 2 && captures_done())) {
                throw std::runtime_error("capture decode failed: " + std::to_string(rc));
            }
            check_batch();
            if (side) { side_swap s; check_batch(); }
            if (C.measure_exit && C.seen["optiq_export_out"]!=1) throw std::runtime_error("missing coadaptation exit");
            if (C.export_out) for (const auto & kv : C.export_streams) {
                if (C.seen[kv.first] != 1) throw std::runtime_error("missing core export: " + kv.first);
            }
            const auto tb2 = clk();
            t_build += sec(tb0, tb1); t_proc += sec(tb1, tb2);
            C.inject = nullptr;
            C.extra.clear();
            if (outs && !C.out_seen) throw std::runtime_error("capture did not produce the layer output");
            if (consume_in && in) for (size_t k = 0; k < ns; ++k) const_cast<streams &>(*in)[c0 + k].clear();
            progress.advance();
            if (g_outer_progress) g_outer_progress->advance();
        }
        // Export callbacks own pointers into C.export_streams/deltas until this barrier.
        writer.drain();
        progress.finish();
        C.want_out = false;
        if (optiq_env_flag("OPTIQ_PROFILE")) LOG_INF("capture profile: batch build and cache clear %.2f s, llama_process %.2f s of which the observer copies %.2f s\n", t_build, t_proc, C.t_dump);
    };

    // A layer that reads the KV cache of an earlier layer (shared KV) needs that layer in its graph: the graph of layer L
    // starts at first_for(L), and the stream entering that layer is kept (`kept`) when the sweep passes it
    const llama_hparams & hp = model->hparams;
    auto first_for = [&](int L) {
        int s = L;
        for (int k = L; k >= s;) {
            const int src = (int) hp.kv_source(k);
            if (src < s) {
                s = src;
                k = L;
            } else {
                --k;
            }
        }
        return s;
    };
    // a looped model (the core layers [start, end) run `count` times, once per pass, with the same weights): the weights of a
    // core layer see the inputs of every pass, which depend on each other through the passes, so the graph is run whole from
    // the embeddings (the layers below are already quantized) and a core weight is dumped on every use
    bool loop_mode = false;
    int loop_start = 0, loop_end = 0, loop_count = 1;
    {
        char b[32];
        const std::string pre = std::string(arch_name_s) + ".loop.";
        if (llama_model_meta_val_str(model, (pre + "start").c_str(), b, sizeof(b)) > 0) {
            loop_start = atoi(b);
            if (llama_model_meta_val_str(model, (pre + "end").c_str(), b, sizeof(b)) > 0) loop_end = atoi(b);
            if (llama_model_meta_val_str(model, (pre + "count").c_str(), b, sizeof(b)) > 0) loop_count = atoi(b);
            loop_mode = loop_end > loop_start && loop_count > 1;
            if (loop_mode && llama_model_meta_val_str(model, (std::string(arch_name_s) + ".block_count").c_str(), b, sizeof(b)) > 0) {
                C.n_phys = atoi(b);
                C.loop_start = loop_start;
                C.loop_end = loop_end;
            }
        }
    }
    // the prefix is replayed from the embeddings only for an architecture that needs its whole state (looped models do not:
    // their prelude and the layers after the core are carried as any layer, and the core is run from the stream that enters it)
    const bool replay_prefix = A->replay_prefix;
    if (loop_mode && from > loop_start) {
        // the core starts from the stream that enters its first layer, which the prelude made: a sweep that begins inside
        // the core has no way to get it (the prelude is not run), so it begins at the core or below
        LOG_ERR("a sweep of a looped model cannot begin after core entry (layer %d, core [%d, %d)): begin at or below layer %d\n", from, loop_start, loop_end, loop_start);
        return 1;
    }
    struct ram_policy_guard {
        bool previous = optiq_storage_detail::require_ram().load();
        ~ram_policy_guard() { optiq_storage_detail::require_ram().store(previous); }
    } ram_policy;
    if (loop_mode && quantize) {
        optiq_storage_detail::require_ram().store(true);
        LOG_INF("looped OptiQ: activation storage is RAM-only; budget exhaustion stops the sweep\n");
    }
    if (loop_mode && use_ref) LOG_INF("OptiQ: local loop reference: original current layer, current weights elsewhere; carried entry distance retained\n");
    if (replay_prefix) LOG_INF("OptiQ: replaying the quantized prefix for every capture to preserve cross-layer state\n");
    const int bs = (A->blocks && !replay_prefix) ? (int) hp.attn_res_block_size : 0;   // attention residuals over blocks: the inputs of the block starts
    std::set<int> retain;
    std::map<int, int> last_use;
    auto graph_start = [&](int L) {
        return replay_prefix ? 0 : loop_mode && L >= loop_start && L < loop_end ? loop_start : first_for(L);
    };
    // A sweep that begins above layer 0 carries the layers below it first, one at a time like any layer (their saved rows, or
    // their bf16 tensors), so no graph ever holds more than the layers a stage of the sweep builds; a prefix replay builds
    // them in every graph instead
    const int sweep_from = from > 0 && !replay_prefix ? 0 : from;
    for (int L = sweep_from; !replay_prefix && L <= to; ++L) {
        const int start = graph_start(L);
        // The core entry is carried separately in stream_in, not in kept.
        if (start < L && !(loop_mode && L >= loop_start && L < loop_end)) {
            retain.insert(start);
            last_use[start] = L;
        }
        for (int j = 1; bs > 0 && j * bs < start; ++j) {
            retain.insert(j * bs);
            last_use[j * bs] = L;
        }
    }
    std::map<int, streams> kept;       // the streams entering the layers of `retain`
    std::map<int, optiq_deltas> kept_delta;   // and the distance of each from the vanilla stream (the vanilla reference: the layers below ran on bf16)
    // a looped model: the state the core starts from (the stream that enters it, the output of the prelude, and its distance),
    // taken once when the sweep reaches the core and kept until it leaves it: every core stage is run from it, and the
    // output of a core layer is not the input of the next one in every pass, so the ordinary carry does not run inside

    streams stream_in, stream_out;
    optiq_deltas delta_in;             // the distance of stream_in from the vanilla reference
    bool have_stream = false;

    if (quantize) {
        optiq_prefetch_layer(from, (int) qtype);          // the weights of the layer and their plain quantization, in the background
    }
    const auto run_start = std::chrono::steady_clock::now();
    std::vector<double> stage_sum(A->stages.size(), 0);
    std::vector<int> stage_count(A->stages.size(), 0);
    double carry_sum = 0;
    int carry_count = 0, stages_done = 0, stages_total = 0;
    int core_exit_captures = 0;     // the exit of a looped core, captured for the carry of the layers after it
    // A PLE layer (the layer of a model that reads a table of tens of GB through the page cache) takes several times as long as the
    // others, and there are few of them. It is left out of the averages of the stages (one such layer would raise the ETA of all
    // the others), and is charged by its own slowdown: the one measured on the PLE layers that are done, 4x before any is.
    // Inside a PLE layer the slowdown is that of the stages already done against the same stages of a normal layer.
    auto is_ple_layer = [&](int L) { return L >= 0 && L < LLAMA_MAX_LAYERS && hp.is_ple((uint32_t) L); };
    const double ple_guess = 4.0;
    double ple_scale_sum = 0;
    int ple_seen = 0;
    double cur_elapsed = 0, cur_normal = 0;               // the layer being run: what its done stages took, and what they take in a normal layer
    bool cur_normal_known = true;
    auto stage_exists = [&](int L, size_t si) {
        for (const auto & w : A->stages[si].weights) {
            const std::string name = "blk." + std::to_string(L) + "." + w + ".weight";
            // (a stage of method rows only is not run; nor is one whose tensors the recipe leaves to the vanilla quantizer: its capture, up to the whole
            // sample of the inputs of a tensor, would be for nothing, and the stage would then pass over every one of them)
            if (tmap.count(name) && !rows_types.count(name) && optiq_wanted(name)) return true;
        }
        return false;
    };
    for (int L = from; L <= to; ++L) for (size_t si = 0; si < A->stages.size(); ++si) stages_total += stage_exists(L, si);
    auto ple_pending = [&](int L) { for (int next = L + 1; next <= to; ++next) if (is_ple_layer(next)) return true; return false; };
    auto ple_scale = [&]() { return ple_seen ? ple_scale_sum / ple_seen : ple_guess; };
    // seconds to the end of the run from the point after stage `after` of layer L (the carry of L still to come if carry_left)
    auto estimate = [&](int L, int after, bool carry_left, bool & known) {
        known = replay_prefix || carry_count > 0;
        const double carry = !replay_prefix && carry_count ? carry_sum / carry_count : 0;
        double rest = 0;
        for (size_t k = after + 1; k < A->stages.size(); ++k) if (stage_exists(L, k)) {
            if (!stage_count[k]) known = false; else rest += stage_sum[k] / stage_count[k];
        }
        if (carry_left) rest += carry;
        double total = rest * (is_ple_layer(L) ? (cur_normal_known && cur_normal > 0 ? cur_elapsed / cur_normal : ple_scale()) : 1.0);
        for (int next = L + 1; next <= to; ++next) {
            double layer = carry;
            for (size_t k = 0; k < A->stages.size(); ++k) if (stage_exists(next, k)) {
                if (!stage_count[k]) known = false; else layer += stage_sum[k] / stage_count[k];
            }
            total += layer * (is_ple_layer(next) ? ple_scale() : 1.0);
        }
        return total;
    };
    bool coadapt = false;
    // A successful trial is also the capture of the next writer. A rejected
    // trial cannot supply that capture: its trajectory has been rolled back.
    optiq_dumps next_capture;
    int next_layer = -1, next_stage = -1;
    double next_loss = 0;
    auto stage_weights = [&](int l, size_t k) {
        std::vector<std::string> names;
        const auto prefix = "blk." + std::to_string(l) + ".";
        for (const auto & w : A->stages[k].weights)
            if (tmap.count(prefix + w + ".weight")) names.push_back(w);
        return names;
    };
    auto writer_kind = [&](int l, size_t k, const std::vector<std::string> & names, bool current) {
        if (!loop_mode || !quantize || l < loop_start || l >= loop_end || names.size() != 1) return 0;
        const auto & sd = A->stages[k];
        const auto & w = names.front();
        const auto name = "blk." + std::to_string(l) + "." + w + ".weight";
        const auto * t = tmap.at(name);
        if (!optiq_wanted(name) || !stage_exists(l,k) || !A->hc_weight_node.empty()) return 0;
        if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] != 1) return 0;
        if (current) {
            const auto qt = (ggml_type)optiq_type_of(name);
            if (t->type != qt || !ggml_get_type_traits(qt)->to_float || !ggml_is_contiguous(t) ||
                t->ne[1] != hp.n_embd || t->ne[0] % ggml_blck_size(qt)) return 0;
        }
        if (sd.group) {
            if (w != sd.weights.front() || chunks.size() > size_t(INT32_MAX) / seq_tokens) return 0;
            return 2;
        }
        if (t->ne[2] != 1) return 0;
        if (std::find(A->attention_writers.begin(), A->attention_writers.end(), w) != A->attention_writers.end() ||
            std::find(A->feedforward_writers.begin(), A->feedforward_writers.end(), w) != A->feedforward_writers.end()) return 1;
        return 0;
    };
    auto next_writer = [&](int layer, size_t after) {
        for (int l = layer; l < loop_end && l <= to; ++l)
            for (size_t k = l == layer ? after + 1 : 0; k < A->stages.size(); ++k)
                if (writer_kind(l,k,stage_weights(l,k),true)) return std::make_pair(l,int(k));
        return std::make_pair(-1,-1);
    };
    auto configure_fold = [&](int l, size_t k, int kind, optiq_dumps & dumps) {
        C.layer = l; C.stage = int(k)+1; C.visits = loop_count;
        C.prefix = "blk." + std::to_string(l) + ".";
        C.want.clear(); C.only.clear(); C.direct.clear();
        C.mid = C.entry = C.entry_required = C.hcw = false;
        C.fold_dense = kind == 1; C.fold_group = C.want_moe = kind == 2;
        C.route_name = C.prefix + stage_weights(l,k).front() + ".weight";
        C.want.insert(C.route_name); C.only.insert(C.route_name);
        if (C.fold_group) { C.want.insert("moe_weights"); dumps.folded_tokens = chunks.size()*seq_tokens; }
        for (const auto & direct : A->direct_inputs)
            if (C.only.count(C.prefix + direct.weight + ".weight")) C.direct.push_back(direct);
        C.D = &dumps;
    };
    // the side capture `s` of the vanilla inputs of the folded writer at stage k of layer l, into `dumps`: its summed inputs
    // and the base it writes onto at the last visit (the stream after the attention block for the feed-forward group, the
    // attention base for the attention writer; none on a block start)
    auto configure_side = [&](capture & s, int l, size_t k, int kind, optiq_dumps & dumps) {
        s = capture{};
        s.n_phys = C.n_phys; s.loop_start = C.loop_start; s.loop_end = C.loop_end; s.n_batches = C.n_batches;
        side = &s;
        side_swap swap;
        configure_fold(l, k, kind, dumps);
        C.half = true;
        const auto names = stage_weights(l, k);
        auto writes = [&](const std::vector<std::string> & writers) {
            return std::any_of(names.begin(), names.end(), [&](const std::string & w) { return std::find(writers.begin(), writers.end(), w) != writers.end(); });
        };
        C.mid = !A->mid_nodes.empty() && (A->stages[k].group || writes(A->feedforward_writers));
        C.entry = !A->entry_node.empty() && writes(A->attention_writers);
        C.entry_required = C.entry && !(bs > 0 && l % bs == 0);
        if (C.mid && !A->entry_node.empty()) C.want.insert("stream_mid");
        if (C.entry_required) C.want.insert("stream_entry");
    };
    // The capture of stage k of layer l (its quantized run) into `dumps`: the weights it dumps, the nodes it waits for, the
    // residual observers of the writers. The stage itself and the capture of its first stage that rides on the carry of the
    // layer before (below) are configured here alike
    struct stage_capture { bool closes_attn = false, closes_ffn = false, local_fold = false; };
    auto configure_capture = [&](int l, size_t k, int kind, optiq_dumps & dumps) {
        const optiq_stage & sd = A->stages[k];
        const auto present = stage_weights(l, k);
        stage_capture sc;
        C.layer = l;
        C.prefix = "blk." + std::to_string(l) + ".";
        C.D = &dumps;
        C.half = false;
        C.want.clear();
        C.only.clear();
        for (const auto & w : present) {
            C.want.insert(C.prefix + w + ".weight");
            C.only.insert(C.prefix + w + ".weight");
        }
        if (sd.group) {
            C.want.insert("moe_weights");
            if (!A->shexp_gate_node.empty() && present.size() > 1) {
                C.want.insert("shexp_gate");
            }
        }
        C.direct.clear();
        for (const auto & direct : A->direct_inputs)
            if (C.only.count(C.prefix + direct.weight + ".weight")) C.direct.push_back(direct);
        C.want_moe = sd.group;
        // the values of a gated delta product: only a layer that has the convolution of the state (an attention layer takes this stage as a plain one)
        C.gdp = sd.gdp && tmap.count(C.prefix + "ssm_conv1d.weight");
        if (C.gdp) {
            C.want.insert("gdp_gamma");
            C.want.insert("gdp_silu_v");
            // the taps of the convolution, [channels][K] (the tap of the current token last, as ggml_ssm_conv has them): the group search takes the rows of its values
            dumps.gdp = { (int64_t) hp.ssm_n_group, (int64_t) hp.ssm_householder_count, (int64_t) (hp.ssm_d_inner / hp.ssm_n_group),
                          (int64_t) hp.ssm_n_group * hp.ssm_d_state * (1 + hp.ssm_householder_count) };
            const ggml_tensor * cw = tmap.at(C.prefix + "ssm_conv1d.weight");
            auto & geo = dumps.writer_conv["ssm_conv1d"];
            geo.K = cw->ne[0]; geo.channels = cw->ne[1];
            geo.taps.resize(size_t(geo.K * geo.channels));
            if (cw->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(cw, geo.taps.data(), 0, geo.taps.size() * sizeof(float));
            } else {
                const auto * traits = ggml_get_type_traits(cw->type);
                if (!traits || !traits->to_float) throw std::runtime_error("the convolution of the state has a type that does not widen to f32");
                const auto bytes = raw(cw);
                traits->to_float(bytes.data(), geo.taps.data(), (int64_t) geo.taps.size());
            }
        }
        // the tensors that write into the stream are pulled also to the distance the stream already has where they write: the one that closes the
        // attention (convolution) block to the distance it entered the layer with, the one that closes the feed-forward block (the routed and shared
        // experts as a group) to the distance the stream had after the attention block, which the capture takes from the graph
        auto has = [&](const char * w) { return std::find(present.begin(), present.end(), w) != present.end(); };
        sc.closes_attn = std::any_of(A->attention_writers.begin(), A->attention_writers.end(), [&](const auto & w) { return has(w.c_str()); });
        sc.closes_ffn = sd.group || std::any_of(A->feedforward_writers.begin(), A->feedforward_writers.end(), [&](const auto & w) { return has(w.c_str()); });
        C.fold_dense = kind == 1;
        C.fold_group = kind == 2;
        C.route_name = C.prefix + present.front() + ".weight";
        sc.local_fold = kind != 0;
        if (sc.local_fold) configure_fold(l, k, kind, dumps);
        C.mid = use_ref && !coadapt && !A->mid_nodes.empty() && sc.closes_ffn;
        // the attention writer takes back the distance of the base it writes onto, which the graph shows as its own node;
        // on a block start there is no such base (the earlier stream joins the mixed blocks and is not written onto)
        const bool block_start = bs > 0 && l % bs == 0;
        C.entry_required = false;
        C.entry = use_ref && !coadapt && !A->entry_node.empty() && sc.closes_attn;
        if (C.entry) C.entry_required = !block_start;
        // the stage waits for the residual observers it needs: without them the graph would stop at the last weight
        if (C.mid && !A->entry_node.empty()) C.want.insert("stream_mid");
        if (C.entry && C.entry_required) C.want.insert("stream_entry");
        // with hyper-connections the block is written into every stream with its own weight, taken from the quantized model: the weights of the
        // block that this stage closes come after its matmul in the graph, so the stage waits for them
        C.hcw = use_ref && !A->hc_weight_node.empty() && !A->mid_nodes.empty() && (sc.closes_attn || sc.closes_ffn);
        if (C.hcw) {
            C.mid = false; // the paired post-combination base supersedes the layer-entry/midpoint drift
            C.want.erase("stream_mid");
            C.want.insert(sc.closes_attn ? "hc_post_w.0" : "hc_post_w.1");
            C.want.insert(sc.closes_attn ? "hc_residual.0" : "hc_residual.1");
        }
        return sc;
    };
    // the vanilla run of the same capture: the bf16 tensors, the dumps of the reference into `ref`, paired with the quantized ones
    auto configure_reference = [&](const stage_capture & sc, size_t k, optiq_dumps & quantized, optiq_dumps & ref) {
        C.D = &ref; C.half = true;
        C.paired = A->stages[k].group ? nullptr : &quantized;   // groups use the vanilla routing/output, not an elementwise input delta
        C.paired_stream = &quantized;
        if (C.hcw) C.want.insert(sc.closes_attn ? "hc_block_out.0" : "hc_block_out.1");
    };
    // The first stage of layer L + 1 captured on the carry of layer L: the graph of the carry goes on through L + 1, which is still
    // on its bf16 weights, so its quantized run gives the inputs of that stage as its own capture would (the same stream, the
    // same kept block starts), and its vanilla run the vanilla ones (from the vanilla output of L itself rather than from the
    // carried stream minus its bf16 distance). Two decodes of a layer fewer
    int fused_layer = -1;
    size_t fused_stage = 0;
    optiq_dumps fused_D, fused_Dv;
    for (int L = sweep_from; L <= to; ++L) {
        const auto t_layer = std::chrono::steady_clock::now();
        const bool ple_layer = is_ple_layer(L);
        const bool carried_only = L < from;                   // a layer below the sweep: its rows are saved, it is only carried
        cur_elapsed = 0; cur_normal = 0; cur_normal_known = true;
        if (quantize && !coadapt && L + 1 <= to && L + 1 >= from) {
            optiq_prefetch_layer(L + 1, (int) qtype);     // the next layer's while this one runs (the CPU is idle during captures)
        }
        C.layer = L;
        C.prefix = "blk." + std::to_string(L) + ".";
        if (retain.count(L) && (!loop_mode || L < loop_start || L >= loop_end)) {   // inside the core the kept streams come from its exit, not from the prelude
            kept[L] = stream_in;                                // empty at layer 0: the graph starts from the embeddings
            if (use_ref && !delta_in.values.empty()) kept_delta[L] = delta_in.clone();   // the block start keeps its distance too
        }
        C.visits = loop_mode && L >= loop_start && L < loop_end ? loop_count : 1;
        // a looped model: the core layers are run from the stream that enters the core (the output of the prelude, carried
        // as any layer) through every pass, in one decode; the prelude and the layers after the core are ordinary layers
        const bool in_core = loop_mode && L >= loop_start && L < loop_end;
        if (in_core && L == loop_start) snapshot_bytes = restore_bytes = install_bytes = 0;
        const int start = graph_start(L);
        const streams * enter = nullptr;   // the stream the graph of this layer starts from
        if (replay_prefix) {
            enter = nullptr;
        } else if (in_core) {
            enter = have_stream ? &stream_in : nullptr;
        } else if (start == L) {
            enter = have_stream ? &stream_in : nullptr;
        } else if (start > 0) {
            enter = &kept[start];
        }
        std::map<std::string, const streams *> blocks_in;      // the streams entering the block starts the graph of this layer injects:
        for (int j = 1; bs > 0 && j * bs < start; ++j) {        // those below the first layer it builds (inside the core: none, the core builds its own)
            blocks_in["optiq_blk" + std::to_string(j)] = &kept[j * bs];
        }
        std::map<std::string, const optiq_deltas *> blocks_delta;   // the distance of every block start that has one
        for (int j = 1; bs > 0 && j * bs < start; ++j) {
            const auto d = kept_delta.find(j * bs);
            if (d != kept_delta.end()) blocks_delta["optiq_blk" + std::to_string(j)] = &d->second;
        }
        const int stop = in_core ? loop_end - 1 : L;
        // Local loop reference: only the current physical layer is restored.
        // All other core layers keep their current weights in both replays.
        if (ctx_other) { llama_free(ctx_other); ctx_other = nullptr; }
        ctx_swapped = false;
        layer_ref.clear();
        layer_q.clear();
        new_ctx(start, stop);                                // bf16 widths, before installing this layer's saved rows
        // Save only the original core boundary, before installing any core rows.
        // The method rows of the core are pending until the entry to their layer.
        // The prelude and retained inputs are reconstructed from their carried distances.
        if (in_core && L == loop_start && use_ref && !coadapt && to >= loop_end-1) {
            C.stage = 0;
            C.want.clear(); C.only.clear(); C.direct.clear(); C.want_moe = false;
            C.mid = false; C.entry = false; C.entry_required = false; C.hcw = false;
            C.export_out = true; C.export_reference = false; C.export_size = chunks.size();
            C.export_streams.clear(); C.export_deltas.clear();
            C.export_streams["optiq_export_out"].resize(chunks.size());
            for (int j = 1; bs > 0 && j * bs < loop_end; ++j) {
                if (j * bs > loop_start && retain.count(j * bs)) C.export_streams["optiq_export_blk" + std::to_string(j)].resize(chunks.size());
            }
            run_all(enter, nullptr, &blocks_in, false, &delta_in, 0, SIZE_MAX, &blocks_delta);
            C.export_out = false;
            LOG_INF("core: original exit and retained blocks captured before quantization\n");
        }
        // the saved rows of this layer (a layer below the sweep, a tensor of method rows): its weights from now on, the vanilla
        // tensor kept for the reference
        if (!coadapt && install_pending(L, L, L, use_ref)) {
            if (use_ref) { ctx_other = ctx; ctx = nullptr; }
            new_ctx(start, stop);
        }
        streams check_v;                    // OPTIQ_CHECK: the vanilla output of the first batch before anything of the layer is swapped
        if (use_ref && !in_core && optiq_env_flag("OPTIQ_CHECK")) {
            to_vanilla();
            run_all(enter, &check_v, &blocks_in, false, &delta_in, 0, 1, &blocks_delta);
            to_quant();
        }
        // the vanilla capture of the folded writer at stage writer_v_stage, taken in the vanilla decode of the stage before it
        optiq_dumps writer_v;
        size_t writer_v_stage = SIZE_MAX;
        g_expert_used = (int) hp.n_expert_used(L);        // the experts of a token of this layer, for the fit of its router
        optiq_cofit_clear();
        size_t again_stage = SIZE_MAX;                     // the stage that runs once more (below): its second run is a part of the same stage of the layer
        for (size_t si = 0; !carried_only && si < A->stages.size(); ++si) {
            const optiq_stage & sd = A->stages[si];
            const int stage = (int) si + 1;
            const auto present = stage_weights(L, si);
            if (!stage_exists(L, si) || present.empty()) continue;
            const int kind = writer_kind(L, si, present, coadapt);
            if (coadapt && !kind) continue;
            C.stage = stage;
            bool redo = false;                                // the stage searched a writer again (the co-fit with a router): it is run once more
            const bool again = std::exchange(again_stage, SIZE_MAX) == si;
            std::atomic<int> stage_phase{0};
            optiq_progress stage_progress(optiq_log::scope(L, stage), present.front(), 3, false, "", 0, [&] {
                const char * phases[] = {"capture", "search", "install", "complete"};
                return phases[stage_phase.load()];
            });
            // the end of the previous stage: its dumps are freed; hand the allocator's leftovers back and say what the run holds
            optiq_mem::trim_heap();
            if (optiq_log::full()) LOG_INF("layer %d stage %d: %s\n", L, stage, optiq_mem::report().c_str());
            optiq_dumps D;
            const stage_capture sc = configure_capture(L, si, kind, D);
            const bool closes_attn = sc.closes_attn, local_fold = sc.local_fold;
            auto has = [&](const char * w) { return std::find(present.begin(), present.end(), w) != present.end(); };
            // its capture rode on the carry of the layer before: the quantized and the vanilla dumps are made
            const bool fused = fused_layer == L && fused_stage == si && !coadapt;
            // the same nodes on the vanilla stream: the layer on its bf16 weights (the stages before this one swapped back), from the carried
            // stream minus its distance from the vanilla one. At layer 0 before any swap the two are one run, and the reference is the capture
            optiq_dumps Dv;
            const auto t0 = std::chrono::steady_clock::now();
            if (coadapt && next_layer >= 0 && (next_layer != L || next_stage != int(si)))
                throw std::logic_error("next writer capture does not match stage schedule");
            const bool reuse = coadapt && next_layer == L && next_stage == int(si);
            bool hc_blocks_done = false;                      // the quantized and the vanilla capture were made together, by groups of batches (below)
            if (reuse) {
                D = std::move(next_capture);
                next_capture = optiq_dumps{};
                C.measured_loss = next_loss;
                C.measured_drift.reset();
                next_layer = next_stage = -1;
            } else if (fused) {
                D = std::move(fused_D);
                fused_D = optiq_dumps{};
                fused_layer = -1;
            } else {
                if (coadapt) { C.measure_exit=true; C.measured_loss=0; C.measured_drift=std::make_shared<optiq_buffer<uint16_t>>(); }
                // The sample is captured by groups of batches (whole where the model needs it: a loop, a folded writer, the analysis mode), and a group is finished before the next is begun: the vanilla run of
                // it (the distance of its inputs from the vanilla ones is taken in float), the compression of its quantized rows to bf16 (what the search reads), and for
                // the stage that closes a block of a model with hyper-connections the distance of the streams at the place it writes, after
                // which the streams of the group (every hc stream of a token, with their distance) go. What is held at any time is the group
                // and the compressed rows of the groups before it, not the float rows of the whole sample twice over
                const bool vanilla_run = use_ref && !coadapt && !(enter == nullptr && layer_q.empty());
                if (!loop_mode && !local_fold && quantize && !C.fold_dense && !C.fold_group) {
                    const size_t nb = (chunks.size() + par - 1) / par;
                    const size_t gb = std::max<size_t>(1, size_t(32768) / (size_t(par) * seq_tokens));
                    const bool hc = C.hcw && vanilla_run;
                    const int hc_k = closes_attn ? 0 : 1;
                    const int64_t Rw = tmap.at(C.prefix + present.front() + ".weight")->ne[1];
                    static const bool a16_groups = optiq_env_bool("OPTIQ_A16", true);
                    auto folded = std::make_shared<optiq_buffer<uint16_t>>();
                    if (hc) folded->reserve(size_t(chunks.size()) * seq_tokens * size_t(Rw));      // (its final size: the groups append their tokens one after another)
                    const auto want = C.want, only = C.only;
                    optiq_progress capture_progress(optiq_log::scope(L, stage), "capture", int64_t((vanilla_run ? 2 : 1) * nb), true, "batches");
                    g_outer_progress = &capture_progress;
                    struct outer_reset { ~outer_reset() { g_outer_progress = nullptr; C.group_batches = 0; C.compress_groups = false; } } outer_guard;
                    C.group_batches = gb;
                    C.compress_groups = a16_groups;
                    for (size_t b0 = 0; b0 < nb; b0 += gb) {
                        const size_t b1 = std::min(nb, b0 + gb);
                        run_all(enter, nullptr, &blocks_in, false, nullptr, b0, b1);
                        if (vanilla_run) {
                            to_vanilla();
                            configure_reference(sc, si, D, Dv);
                            run_all(enter, nullptr, &blocks_in, false, &delta_in, b0, b1, &blocks_delta);
                            C.paired = nullptr; C.paired_stream = nullptr; C.half = false; C.D = &D;
                            C.want = want; C.only = only;
                            to_quant();
                        }
                        if (hc) {
                            const int64_t tokens = int64_t(std::min(chunks.size(), b1 * (size_t) par) - b0 * (size_t) par) * seq_tokens;
                            const auto part = optiq_hc_drift(D, Dv, hc_k, Rw, tokens);
                            if (!part || part->size() != size_t(tokens) * size_t(Rw)) throw std::runtime_error("the distance of the streams of a group of batches is not known");
                            const size_t old = folded->size();
                            folded->resize_uninitialized(old + part->size());
                            memcpy(folded->data() + old, part->data(), part->size() * sizeof(uint16_t));
                            for (const char * base : { "hc_residual.", "hc_post_w." }) D.mem.erase(base + std::to_string(hc_k));
                            for (const char * base : { "hc_residual.", "hc_post_w.", "hc_block_out." }) Dv.mem.erase(base + std::to_string(hc_k));
                        }
                        // the inputs of the weights go to the search in bf16 (the same as after the whole capture, below): the group is compressed now
                        if (a16_groups) for (auto & kv : D.mem) {
                            const size_t k = kv.first.size();
                            if (kv.second && !kv.second->half && k > 7 && kv.first.compare(k - 7, 7, ".weight") == 0)
                                kv.second->compress_tail([](size_t count, auto && fn) { par_range(count, fn); }, size_t(chunks.size()) * seq_tokens * size_t(kv.second->C));
                        }
                    }
                    g_outer_progress = nullptr;
                    capture_progress.finish();
                    if (hc) { D.hc_drift = folded; D.hc_drift_k = hc_k; }
                    hc_blocks_done = vanilla_run;
                } else {
                    run_all(enter, nullptr, &blocks_in);
                }
            }
            const double baseline_loss=C.measured_loss;
            if (coadapt) {
                C.measure_exit=false; if (!reuse) D.exit_drift=std::move(C.measured_drift);
                if (!std::isfinite(baseline_loss))
                    throw std::runtime_error("non-finite coadaptation baseline or BF16 exit drift at layer " +
                        std::to_string(L) + " stage " + std::to_string(stage));
                for (const auto & w:present) { const auto name=C.prefix+w+".weight"; D.current_rows[name]=raw(tmap.at(name)); }
            }
            if (C.fold_group) D.folded_tokens=chunks.size()*seq_tokens;
            for (const auto & consumer : A->normalized_outputs) {
                const std::string name = C.prefix + consumer.projection + ".weight";
                const auto dump = D.mem.find(name);
                const auto weight = tmap.find(name);
                if (dump == D.mem.end() || weight == tmap.end()) continue;
                int64_t head = hp.n_embd_head_v(L);
                if (!consumer.norm.empty()) {
                    const auto norm = tmap.find(C.prefix + consumer.norm + ".weight");
                    if (norm == tmap.end()) continue;            // optional norm absent in this layer
                    head = norm->second->ne[0];
                }
                auto geometry = optiq_normalized_geometry(consumer.layout, weight->second->ne[1], head,
                    hp.n_head(L), hp.n_head_kv(L), consumer.epsilon >= 0 ? consumer.epsilon : hp.f_norm_rms_eps);
                if (geometry.head) D.pull[name] = std::move(geometry);
            }
            if (use_ref && !coadapt && !(enter == nullptr && layer_q.empty())) {
                if (fused) {
                    // taken in the vanilla run of the carry of the layer before, on the bf16 weights of this one
                    Dv = std::move(fused_Dv);
                    fused_Dv = optiq_dumps{};
                } else if (local_fold && writer_v_stage == si) {
                    // taken in the vanilla decode of the stage before: the layer was on its bf16 weights there as it would be here
                    Dv = std::move(writer_v);
                    writer_v = optiq_dumps{};
                    writer_v_stage = SIZE_MAX;
                } else if (hc_blocks_done) {
                    // the vanilla run was made with the quantized one, by groups of batches (above)
                } else {
                    // the next stage of the layer is a folded writer: its vanilla inputs come from this decode
                    capture next_side;
                    struct side_reset { ~side_reset() { side = nullptr; } } side_guard;
                    const size_t next = si + 1;
                    int next_kind = 0;
                    if (!local_fold && next < A->stages.size() && stage_exists(L, next)) {
                        const auto names = stage_weights(L, next);
                        if (!names.empty()) next_kind = writer_kind(L, next, names, false);
                    }
                    if (next_kind) {
                        writer_v = optiq_dumps{};
                        configure_side(next_side, L, next, next_kind, writer_v);
                    }
                    to_vanilla();
                    configure_reference(sc, si, D, Dv);
                    run_all(enter, nullptr, &blocks_in, false, &delta_in, 0, SIZE_MAX, &blocks_delta);
                    if (next_kind) writer_v_stage = next;
                    C.paired = nullptr;
                    C.paired_stream = nullptr;
                    C.half = false; C.D = &D;
                    to_quant();
                }
                if (C.fold_group) Dv.folded_tokens=chunks.size()*seq_tokens;
                if (C.fold_dense || C.fold_group) {
                    // the folded vanilla dumps become their distance from the folded Q ones: the summed inputs (the dense
                    // writer; the experts of a group keep their own vanilla routing) and the base of the last visit
                    std::set<optiq_dump *> converted;
                    for (auto & kv : Dv.mem) {
                        auto & v = *kv.second;
                        if (C.fold_group && kv.first != "stream_mid" && kv.first != "stream_entry") continue;
                        if (!converted.insert(&v).second) continue;
                        auto q = D.mem.find(kv.first);
                        if (q == D.mem.end() || v.C <= 0 || q->second->C < v.C ||
                            v.X.size() % v.C || q->second->X.size() % q->second->C ||
                            v.X.size() / v.C != q->second->X.size() / q->second->C)
                            throw std::runtime_error("invalid folded Q reference: " + kv.first);
                        optiq_buffer<float> sums = std::move(v.X);
                        v.delta_only = true;
                        optiq_reference::append(v, q->second.get(), sums.data(), 0, sums.size(), sums.size(),
                            [](size_t count, auto && fn) { par_range(count, fn); });
                    }
                }
                if (closes_attn && !delta_in.values.empty() && !in_core) {   // inside a looped core the attention takes back the distance of its own base (stream_entry) at the last visit
                    // Share the carried distance with the stage; sequence order already matches the dumps.
                    auto dd = std::make_shared<optiq_dump>();
                    dd->half = true;
                    dd->C = (int64_t) (delta_in.sequence_size / (size_t) seq_len);
                    dd->ne1 = (int64_t) (delta_in.values.size() / (size_t) dd->C);
                    dd->Xh = delta_in.values;
                    Dv.mem["stream_drift"] = dd;
                }
            }
            C.fold_dense = false; C.fold_group = false;
            // the inputs of the weights go to the search in bf16 (OPTIQ_A16=0: fp32): their distance from the vanilla inputs was
            // taken in fp32 above, and what the rounding moves is the error of a tensor by 2^-9 of itself, far below the noise of the
            // sample (the kernels of the model read the inputs no finer). Half the memory, half the bus, half the resident inputs
            static const bool a16 = optiq_env_bool("OPTIQ_A16", true);
            if (a16 && quantize) for (auto & kv : D.mem) {          // (the analysis mode writes the fp32 captures as they are)
                const size_t k = kv.first.size();
                if (kv.second && !kv.second->half && k > 7 && kv.first.compare(k - 7, 7, ".weight") == 0)
                    kv.second->compress([](size_t count, auto && fn) { par_range(count, fn); });
            }
            if (A->residual_scaled && hp.f_residual_scale != 0 && hp.f_residual_scale != 1) {
                for (const auto & w : present) {
                    if (sd.group || std::find(A->attention_writers.begin(), A->attention_writers.end(), w) != A->attention_writers.end() ||
                        std::find(A->feedforward_writers.begin(), A->feedforward_writers.end(), w) != A->feedforward_writers.end())
                        D.writer_gain[C.prefix + w + ".weight"] = hp.f_residual_scale;
                }
            }
            // a writer behind a causal convolution with a residual tap: the taps of every channel of the layer (a preserved native tensor)
            for (const auto & wc : A->writer_conv) {
                if (!has(wc.first.c_str())) continue;
                const auto t = tmap.find(C.prefix + wc.second + ".weight");
                if (t == tmap.end() || t->second->ne[0] <= 0 || t->second->ne[1] <= 0 ||
                    t->second->ne[2] != 1 || t->second->ne[3] != 1 || !ggml_is_contiguous(t->second))
                    throw std::runtime_error("invalid convolution geometry: " + C.prefix + wc.second);
                const auto * traits = ggml_get_type_traits(t->second->type);
                if (t->second->type != GGML_TYPE_F32 && (!traits->to_float || ggml_blck_size(t->second->type) != 1))
                    throw std::runtime_error("unsupported convolution tap type: " + C.prefix + wc.second);
                const int64_t K = t->second->ne[0], Cn = t->second->ne[1];
                optiq_buffer<float> src((size_t) (K * Cn));
                if (t->second->type == GGML_TYPE_F32) ggml_backend_tensor_get(t->second, src.data(), 0, src.size() * sizeof(float));
                else {
                    const auto bytes = raw(t->second);
                    traits->to_float(bytes.data(), src.data(), K * Cn);
                }
                for (float tap : src) if (!std::isfinite(tap)) throw std::runtime_error("nonfinite convolution tap");
                optiq_dumps::conv_geometry conv;
                conv.K = K; conv.channels = Cn;
                conv.taps.resize((size_t) (K * Cn));
                for (int64_t c = 0; c < Cn; ++c) for (int64_t k = 0; k < K; ++k) conv.taps[(size_t) c * K + k] = src[c * K + k];
                D.writer_conv[C.prefix + wc.first + ".weight"] = std::move(conv);
            }
            const auto t1 = std::chrono::steady_clock::now();
            stage_phase = 1;
            stage_progress.set(1); // capture complete; quantization follows
            stage_progress.stop(); // the tensor or group reports search progress
            C.only.clear();
            C.want.clear();
            C.want_moe = false;
            C.direct.clear();
            C.mid = false;
            C.entry = false;
            C.hcw = false;
            if (!quantize) {
                const std::string sdir = dir + "/L" + std::to_string(L) + ".s" + std::to_string(stage);
                std::filesystem::remove_all(sdir);
                std::filesystem::create_directories(sdir);
                save_dumps(D, sdir);
                LOG_INF("layer %d stage %d: captured in %.1f s, dumps in %s\n", L, stage, std::chrono::duration<double>(t1 - t0).count(), sdir.c_str());
                {
                    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    cur_elapsed += took;
                    if (stage_count[si]) cur_normal += stage_sum[si] / stage_count[si]; else cur_normal_known = false;
                    if (!ple_layer) { stage_sum[si] += took; ++stage_count[si]; }
                    ++stages_done;
                }
                stage_progress.finish();
                continue;
            }
            std::map<std::string, optiq_buffer<uint8_t>> q;
            D.consume_group_inputs = Dv.consume_group_inputs = true;
            // The contexts keep the compute buffers of their graphs on the devices, and the stage does not run them. They are let go of for the
            // stage and made again after it: the search of a tensor streams its inputs over the bus pass after pass when they do not fit what the device has
            // left
            const bool free_contexts = !coadapt && ctx;
            const bool had_other = ctx_other != nullptr;
            if (free_contexts) {
                llama_free(ctx); ctx = nullptr;
                if (ctx_other) { llama_free(ctx_other); ctx_other = nullptr; }
            }
            if (optiq_run_stage_buffered(L, stage, device, D, &q, coadapt ? std::string() : out, (int) qtype, coadapt ? &D : use_ref && !Dv.mem.empty() ? &Dv : nullptr) != 0) {
                LOG_ERR("layer %d stage %d failed\n", L, stage);
                return 1;
            }
            if (coadapt) {
                C.D=nullptr;
                // Verification is an output-only decode: no stale capture callbacks.
                C.want.clear(); C.only.clear(); C.direct.clear(); C.want_moe=false;
                C.mid=false; C.entry=false; C.entry_required=false; C.hcw=false;
                D.mem.clear(); Dv.mem.clear(); D.exit_drift.reset();
                for (auto it=q.begin(); it!=q.end();) {
                    // the search did not move a row of this tensor: nothing to try
                    const auto & cur = D.current_rows.at(it->first);
                    if (it->second.size() == cur.size() && (!it->second.size() || memcmp(it->second.data(), cur.data(), cur.size()) == 0)) it=q.erase(it);
                    else ++it;
                }
                if (q.empty()) { stage_progress.finish(); continue; }
                coadapt_trial trial;
                for (auto & kv : q) trial.add(tmap.at(kv.first), (ggml_type) optiq_type_of(kv.first),
                    D.current_rows.at(kv.first), kv.second, std::filesystem::path(out) / (kv.first + ".q"));
                trial.install();
                const auto next = next_writer(L, si);
                next_capture = optiq_dumps{};
                next_layer = next_stage = -1;
                C.measure_exit=true; C.measured_loss=0; C.measured_drift.reset();
                if (next.first >= 0) {
                    const int nk = writer_kind(next.first, next.second, stage_weights(next.first,next.second),true);
                    configure_fold(next.first, next.second, nk, next_capture);
                    C.measured_drift = std::make_shared<optiq_buffer<uint16_t>>();
                }
                run_all(enter,nullptr,&blocks_in);
                C.measure_exit=false;
                // BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
                // Accept a candidate only if its summed squared distance from the
                // original core exit, over the same tokens and channels, is finite
                // and at most the distance of the current rows.
                // END mathematical exposition.
                const bool accept=std::isfinite(C.measured_loss) && C.measured_loss<=baseline_loss;
                if (accept && next.first >= 0) {
                    next_layer = next.first; next_stage = next.second; next_loss = C.measured_loss;
                    next_capture.exit_drift = std::move(C.measured_drift);
                } else { next_capture = optiq_dumps{}; C.measured_drift.reset(); }
                C.D=nullptr; C.layer=L; C.stage=stage; C.prefix="blk."+std::to_string(L)+".";
                C.want.clear(); C.only.clear(); C.direct.clear(); C.want_moe=false;
                C.fold_dense=false; C.fold_group=false;
                if (accept) trial.commit(out);
                LOG_INF("core coadapt L%d S%d: %.9g -> %.9g (%s)\n",L,stage,baseline_loss,C.measured_loss,accept?"accepted":"rejected");
                stage_progress.finish(); continue;
            }
            Dv.mem.clear();
            const auto t2 = std::chrono::steady_clock::now();
            stage_phase = 2;
            stage_progress.set(2); // search complete; install the quantized rows
            bool rebuild_graph = false;
            // the tensors of the stage, and the writer that it searched again for the router (rows of its own in `q`): only that one, no other name of the output is installed
            std::vector<std::string> installed;
            for (const auto & w : present) installed.push_back(C.prefix + w + ".weight");
            const std::string rewritten = optiq_cofit_redo();
            if (!rewritten.empty() && q.count(rewritten) && tmap.count(rewritten) && std::find(installed.begin(), installed.end(), rewritten) == installed.end()) {
                installed.push_back(rewritten);
                redo = true;
            }
            for (const auto & name : installed) {
                const auto it = q.find(name);
                if (it != q.end()) {
                    const ggml_type tq = (ggml_type) optiq_type_of(name);
                    if (use_ref) {
                        if (!layer_ref.count(name)) layer_ref[name] = snapshot(tmap[name]);       // as the model file has it, before it is swapped

                        layer_q[name] = { tq, it->second };
                    }
                    rebuild_graph = set_quant(tmap[name], tq, it->second) || rebuild_graph;
                    const recipe_entry entry = { name, ggml_type_name(tq), tq == GGML_TYPE_F32 ? "fit" : "optiq" };
                    const auto done = std::find_if(done_tensors.begin(), done_tensors.end(), [&](const recipe_entry & e) { return e.name == name; });
                    if (done == done_tensors.end()) done_tensors.push_back(entry); else *done = entry;
                }
            }
            if (free_contexts) {
                // the contexts again: first the layer as the model has it (its tensors are put back for the graph), kept as the other context, then the layer
                // with the rows it has now
                if (use_ref && (had_other || rebuild_graph)) {
                    for (const auto & kv : layer_q) restore(tmap.at(kv.first), layer_ref.at(kv.first));
                    new_ctx(start, stop);
                    ctx_other = ctx; ctx = nullptr;
                    for (const auto & kv : layer_q) {
                        ggml_tensor * t = tmap.at(kv.first);
                        if (!g_res.dual(t)) install_bytes += kv.second.bytes.size();
                        set_quant(t, kv.second.type, kv.second.bytes, true);
                    }
                }
                new_ctx(start, stop);
            } else if (rebuild_graph) {
                if (use_ref && !ctx_other) { ctx_other = ctx; ctx = nullptr; }
                new_ctx(start, stop);
            }
            optiq_log::write(stderr, optiq_log::scope(L, stage), optiq_log::tone::complete, "capture %7.1fs | search %7.1fs",
                    std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
            C.D = nullptr;
            {
                const double took = std::chrono::duration<double>(t2 - t0).count();
                cur_elapsed += took;
                // (the second run of a stage adds its time to the first: the mean of the stage is what it takes in a layer)
                if (!again) { if (stage_count[si]) cur_normal += stage_sum[si] / stage_count[si]; else cur_normal_known = false; }
                if (!ple_layer) { stage_sum[si] += took; if (!again) ++stage_count[si]; }
                ++stages_done;
            }
            stage_phase = 3;
            stage_progress.finish();
            bool known = false;
            const double remaining = estimate(L, (int) si, true, known);
            if (optiq_log::bars_enabled()) optiq_log::write(stderr, "OptiQ", optiq_log::tone::progress,
                    "%s | elapsed %s | ETA %s | layer %*d/%d | stages %*d/%d",
                    optiq_bar(stages_done, stages_total).c_str(),
                    optiq_duration(std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count()).c_str(),
                    optiq_duration(known ? remaining : -1, true).c_str(), int(std::to_string(to - from + 1).size()), L - from + 1, to - from + 1,
                    int(std::to_string(stages_total).size()), stages_done, stages_total);
            if (redo) { again_stage = si; --si; --stages_done; }       // the router is captured again on the writer found now, and fitted to it
        }
        if (in_core && L == loop_end - 1 && use_ref && quantize && !coadapt) {
            coadapt=true; L=loop_start-1; continue;
        }
        if (in_core && L == loop_end - 1) {
            if (to >= loop_end) {
                const auto t_exit = std::chrono::steady_clock::now();
                C.stage = 0;
                C.want.clear(); C.only.clear(); C.direct.clear(); C.want_moe = false;
                C.mid = false; C.entry = false; C.hcw = false;
                C.export_out = true; C.export_reference = use_ref; C.export_size = chunks.size();
                C.export_deltas.clear();
                if (use_ref) {
                    if (C.export_streams.empty()) throw std::runtime_error("missing original core boundary");
                    for (const auto & kv : C.export_streams) C.export_deltas.emplace(kv.first, optiq_deltas{});
                } else {
                    C.export_streams.clear();
                    C.export_streams["optiq_export_out"].resize(chunks.size());
                    for (int j = 1; bs > 0 && j * bs < loop_end; ++j) {
                        if (j * bs > loop_start && retain.count(j * bs)) C.export_streams["optiq_export_blk" + std::to_string(j)].resize(chunks.size());
                    }
                }
                // One Q replay. The callback replaces each saved V sequence in place
                // and emits its BF16 Q-V distance. No final weight restoration.
                run_all(enter, nullptr, &blocks_in);
                C.export_out = false; C.export_reference = false;
                if (bs > 0 && loop_start > 0 && loop_start % bs == 0 && retain.count(loop_start)) {
                    kept[loop_start] = stream_in;
                    if (use_ref) kept_delta[loop_start] = delta_in.clone();
                }
                stream_in = std::move(C.export_streams.at("optiq_export_out"));
                if (use_ref) delta_in = std::move(C.export_deltas.at("optiq_export_out"));
                have_stream = true;
                for (int j = 1; bs > 0 && j * bs < loop_end; ++j) {
                    if (j * bs <= loop_start || !retain.count(j * bs)) continue;
                    const std::string name = "optiq_export_blk" + std::to_string(j);
                    kept[j * bs] = std::move(C.export_streams.at(name));
                    if (use_ref) kept_delta[j * bs] = std::move(C.export_deltas.at(name));
                }
                C.export_streams.clear(); C.export_deltas.clear();
                ++core_exit_captures;
                LOG_INF("layer %d: core exit captured in %.1f s\n", L, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exit).count());
            }
            coadapt=false;
            next_capture = optiq_dumps{}; next_layer = next_stage = -1;
            C.export_streams.clear(); C.export_deltas.clear();
            LOG_INF("core replay cumulative weight traffic: snapshot D2H %.3f GiB, restore H2D %.3f GiB, reinstall H2D %.3f GiB\n", snapshot_bytes / double(1ull << 30), restore_bytes / double(1ull << 30), install_bytes / double(1ull << 30));
        }
        if (!replay_prefix && !in_core) {                       // replay modes reconstruct all auxiliary state from the prefix; inside a
            C.stage = 0;                                         // looped core the stream that enters the next stage is the prelude again
            const auto carry_start = std::chrono::steady_clock::now();
            // the first stage of layer L + 1 rides on this carry when the graph of the carry, run on through L + 1, is the graph
            // that stage would have: an ordinary layer of the sweep that starts at itself (no cache of an earlier layer), with no
            // saved rows to install on entry, and one context for this layer (no padded rows)
            const int next = L + 1;
            size_t next_si = SIZE_MAX;
            if (quantize && !coadapt && next <= to && next >= from && !ctx_other && graph_start(next) == next &&
                !(loop_mode && next >= loop_start && next < loop_end)) {
                bool pending_rows = false;
                const std::string pfx = "blk." + std::to_string(next) + ".";
                for (const auto & kv : g_res.pending) pending_rows = pending_rows || kv.first.compare(0, pfx.size(), pfx) == 0;
                for (size_t k = 0; !pending_rows && next_si == SIZE_MAX && k < A->stages.size(); ++k)
                    if (stage_exists(next, k) && !stage_weights(next, k).empty()) next_si = k;
                if (pending_rows || (next_si != SIZE_MAX && writer_kind(next, next_si, stage_weights(next, next_si), false) != 0)) next_si = SIZE_MAX;
            }
            capture fused_q, fused_v;                             // the captures of that stage on the quantized and the vanilla carry
            struct side_reset { ~side_reset() { side = nullptr; } } fused_guard;
            const bool fusing = next_si != SIZE_MAX;
            if (fusing) {
                new_ctx(start, next);                             // the graph of the carry goes on through layer L + 1
                fused_D = optiq_dumps{}; fused_Dv = optiq_dumps{};
                for (capture * s : { &fused_q, &fused_v }) {
                    *s = capture{};
                    s->n_phys = C.n_phys; s->loop_start = C.loop_start; s->loop_end = C.loop_end; s->n_batches = C.n_batches;
                    side = s;
                    side_swap swap;
                    const stage_capture fc = configure_capture(next, next_si, 0, fused_D);
                    C.stage = (int) next_si + 1;
                    if (s == &fused_v) configure_reference(fc, next_si, fused_D, fused_Dv);
                }
                side = nullptr;
                LOG_INF("layer %d: the carry captures stage %zu of layer %d\n", L, next_si + 1, next);
            }
            if (use_ref) {
                // The carry with the reference: over a group of batches the quantized layer, then the bf16 layer from the vanilla stream, and the new
                // distance from the two outputs; replace the group's old distance in place and release its input. Only one group's vanilla
                // output and one contiguous bf16 distance are held. The group is what the memory allows
                const size_t nb = (chunks.size() + par - 1) / par;
                streams v_out;
                size_t group = 1;
                std::vector<optiq_drift::sample> rel;           // token diagnostics; first positions are retained and labelled by sequence offset
                for (size_t gb = 0; gb < nb;) {
                    const size_t ge = std::min(nb, gb + group);
                    side = fusing ? &fused_q : nullptr;
                    run_all(enter, &stream_out, &blocks_in, false, nullptr, gb, ge);
                    to_vanilla();
                    side = fusing ? &fused_v : nullptr;
                    run_all(enter, &v_out, &blocks_in, false, &delta_in, gb, ge, &blocks_delta);
                    side = nullptr;
                    to_quant();
                    const size_t c_lo = gb * par, c_hi = std::min(chunks.size(), ge * par);
                    size_t bytes = 0;
                    for (size_t i = c_lo; i < c_hi; ++i) {
                        const size_t sz = stream_out[i].size();
                        if (v_out[i].size() != sz) throw std::runtime_error("the vanilla layer and the quantized one gave outputs of different sizes");
                        bytes += sz * sizeof(float);
                        if (gb == 0 && i < c_lo + par && !check_v.empty()) {      // OPTIQ_CHECK: the bf16 layer after the swaps is the bf16 layer before them
                            const float * a = check_v[i].data(), * b = v_out[i].data();
                            double worst = 0, scale = 0;
                            for (size_t j = 0; j < sz; ++j) { worst = std::max(worst, (double) std::fabs(a[j] - b[j])); scale = std::max(scale, (double) std::fabs(a[j])); }
                            LOG_INF("OPTIQ_CHECK layer %d sequence %zu: vanilla output before and after the swaps differ by at most %.3e (largest |x| %.3e)\n", L, i, worst, scale);
                        }
                        // This group's vanilla run has consumed its old distance; replace it in place.
                        delta_in.prepare(chunks.size(), sz);
                        uint16_t * d = delta_in.sequence(i);
                        const float * qo = stream_out[i].data(), * vo = v_out[i].data();
                        // the next layer reads a token through its RMS norm: what counts is the distance of a token relative to its own size
                        const size_t width = sz / (size_t) seq_len;
                        const size_t base = rel.size();
                        rel.resize(base + (size_t) seq_len);
                        par_range((size_t) seq_len, [&](size_t b, size_t e) {
                            for (size_t t = b; t < e; ++t) {
                                double sd = 0, sx = 0, sq = 0, dot = 0;
                                for (size_t j = t * width; j < (t + 1) * width; ++j) {
                                    const float diff = qo[j] - vo[j];
                                    d[j] = float_to_bf16(diff);
                                    sd += (double) diff * diff; sx += (double) vo[j] * vo[j];
                                    sq += (double) qo[j] * qo[j]; dot += (double) vo[j] * diff;
                                }
                                rel[base + t] = optiq_drift::measure(sd, sx, sq, dot, width, hp.f_norm_rms_eps);
                            }
                        }, 64);
                        delta_in.ready_sequences = std::max(delta_in.ready_sequences, i + 1);
                        v_out[i].clear();
                        if (enter == &stream_in) stream_in[i].clear();
                    }
                    const size_t per_batch = std::max<size_t>(1, bytes / (ge - gb));
                    gb = ge;
                    const size_t avail = optiq_mem::available(), keep = optiq_mem::reserve();
                    group = std::max<size_t>(1, ((avail > keep ? avail - keep : 0) / 4) / (2 * per_batch));      // two outputs are held for a group
                }
                const auto all = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.relative; });
                const auto normalized = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.normalized; });
                const auto radial = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return std::fabs(x.radial); });
                const auto radial_signed = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.radial; });
                const auto perpendicular = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.perpendicular; });
                optiq_log::write(stderr, optiq_log::scope(L) + " drift", optiq_log::tone::complete,
                    "%-21s %12s %14s\n"
                    "%-21s %12.5g %14.5g\n"
                    "%-21s %12.5g %14.5g\n"
                    "%-21s %12.5g %14.5g\n"
                    "%-21s %12.5g %14.5g\n"
                    "First token | p50 %12.5g | p95 %12.5g | max %12.5g | share of top 0.1%% %6.2f%%\n"
                    "Signed radial | mean %12.5g | median %12.5g",
                    "Metric", "p99.9 all", "p99.9 non-BOS",
                    "Stream", all.all999, all.nonfirst999,
                    "Unit-gamma RMS", normalized.all999, normalized.nonfirst999,
                    "  |Radial|", radial.all999, radial.nonfirst999,
                    "  Perpendicular", perpendicular.all999, perpendicular.nonfirst999,
                    all.first50, all.first95, all.firstmax, 100 * optiq_drift::tail_share(all),
                    radial_signed.mean, radial_signed.all50);
                const std::string stats_path = out + "/L" + std::to_string(L) + ".drift.json";
                std::ofstream stats(stats_path);
                if (!stats) throw std::runtime_error("cannot write drift statistics: " + stats_path);
                stats << std::setprecision(9) << "{\"layer\":" << L << ",\"sequence_length\":" << seq_len
                      << ",\"rms_epsilon\":" << hp.f_norm_rms_eps << ",\"normalization\":\"unit_gamma_full_stream_RMS\",\"relative\":";
                optiq_drift::write(stats, all); stats << ",\"normalized\":"; optiq_drift::write(stats, normalized);
                stats << ",\"radial_absolute\":"; optiq_drift::write(stats, radial);
                stats << ",\"radial_signed\":"; optiq_drift::write(stats, radial_signed);
                stats << ",\"perpendicular\":"; optiq_drift::write(stats, perpendicular); stats << "}\n";
                stats.close();
                if (!stats) throw std::runtime_error("cannot finish drift statistics: " + stats_path);
            } else {
                side = fusing ? &fused_q : nullptr;
                run_all(enter, &stream_out, &blocks_in, enter == &stream_in);
                side = nullptr;
            }
            if (fusing) { fused_layer = next; fused_stage = next_si; }
            const double carried = std::chrono::duration<double>(std::chrono::steady_clock::now() - carry_start).count();
            cur_elapsed += carried;
            if (carry_count) cur_normal += carry_sum / carry_count; else cur_normal_known = false;
            if (!ple_layer) { carry_sum += carried; ++carry_count; }
            stream_in = std::move(stream_out);
            have_stream = true;
        }
        for (auto it = kept.begin(); it != kept.end();) {
            if (last_use.at(it->first) <= L && !(in_core && L < loop_end-1 && last_use.at(it->first) >= loop_start)) { kept_delta.erase(it->first); it = kept.erase(it); }
            else ++it;
        }
        layer_ref.clear();
        layer_q.clear();
        for (const auto & base : A->preserve_weights) {
            std::string name = C.prefix + base + ".weight";
            auto tensor = tmap.find(name);
            if (tensor == tmap.end()) { name = C.prefix + base; tensor = tmap.find(name); }
            if (tensor != tmap.end() && !rows_types.count(name)) done_tensors.push_back({name, ggml_type_name(tensor->second->type), "keep"});
        }
        save_recipe(L);
        optiq_mem::shed();
        if (optiq_log::full()) LOG_INF("layer %d: %s\n", L, optiq_mem::report().c_str());
        optiq_log::write(stderr, optiq_log::scope(L), optiq_log::tone::complete, "layer complete | %.1fs",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t_layer).count());
        if (carried_only) continue;
        if (ple_layer && cur_normal_known && cur_normal > 0) { ple_scale_sum += cur_elapsed / cur_normal; ++ple_seen; }
        bool layer_eta_known = false;
        const double layer_eta = estimate(L, (int) A->stages.size() - 1, false, layer_eta_known);
        if (optiq_log::bars_enabled()) optiq_log::write(stderr, "OptiQ", optiq_log::tone::complete,
                "%s | elapsed %s | ETA %s | layers %*d/%d | stages %*d/%d%s",
                optiq_bar(L - from + 1, to - from + 1, L == to).c_str(),
                optiq_duration(std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count()).c_str(),
                optiq_duration(layer_eta_known ? layer_eta : -1, true).c_str(), int(std::to_string(to - from + 1).size()), L - from + 1, to - from + 1,
                int(std::to_string(stages_total).size()), stages_done, stages_total,
                layer_eta_known && !ple_seen && ple_pending(L) ? " (a PLE layer still to come is counted at 4x)" : "");
    }
    save_recipe(to);
    LOG_INF("recipe of the run: %s/optiq.yaml\n", out.c_str());
    return 0;
}
