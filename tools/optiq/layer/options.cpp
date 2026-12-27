// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The command line of optiq-layer and the recipe it reads.
#include "internal.h"

// the types the search does: K, legacy, IQ, MXFP4 and ternary blocks
bool searchable(int t) {
    return t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q8_0 ||
           t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
           t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_MXFP4 ||
           t == GGML_TYPE_TQ1_0 || t == GGML_TYPE_TQ2_0;
}

int parse_options(int argc, char ** argv, options & o) {
    int & from = o.from; int & to = o.to; int & n_seqs = o.n_seqs; int & n_chunks = o.n_chunks; int & seed = o.seed; int & device = o.device; int & par = o.par;
    bool & quantize = o.quantize; bool & vanilla_ref = o.vanilla_ref;
    std::string & dir = o.dir; std::string & out = o.out; std::string & qtype_name = o.qtype_name; std::string & recipe_path = o.recipe_path;
    std::string & load_rows = o.load_rows; std::string & imatrix_file = o.imatrix_file;
    std::vector<char *> & args = o.args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ol-progress" || a == "--progress") {
            if (++i >= argc || !optiq_log::set_level(argv[i])) {
                fprintf(stderr, "%s requires silent, full, or verbose\n", a.c_str());
                return 1;
            }
        } else if (a == "--ol-from" && i + 1 < argc) from = atoi(argv[++i]);
        else if (a == "--ol-to" && i + 1 < argc) to = atoi(argv[++i]);
        else if (a == "--ol-seqs" && i + 1 < argc) n_seqs = atoi(argv[++i]);
        else if (a == "--ol-chunks" && i + 1 < argc) n_chunks = atoi(argv[++i]);
        else if (a == "--ol-seed" && i + 1 < argc) seed = atoi(argv[++i]);
        else if (a == "--ol-device" && i + 1 < argc) device = atoi(argv[++i]);
        else if (a == "--ol-par" && i + 1 < argc) par = std::max(1, atoi(argv[++i]));
        else if (a == "--ol-type" && i + 1 < argc) qtype_name = argv[++i];
        else if (a == "--ol-recipe" && i + 1 < argc) recipe_path = argv[++i];
        else if (a == "--ol-dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--ol-out" && i + 1 < argc) out = argv[++i];
        else if (a == "--ol-load-rows" && i + 1 < argc) load_rows = argv[++i];
        else if (a == "--ol-model" && i + 1 < argc) g_models.push_back(argv[++i]);
        else if (a == "--ol-no-quant") quantize = false;
        else if (a == "--ol-no-vanilla") vanilla_ref = false;
        else if (a == "--ol-imatrix" && i + 1 < argc) imatrix_file = argv[++i];
        else args.push_back(argv[i]);
    }
    const std::map<std::string, ggml_type> types = { {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
                                                      {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K}, {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1},
                                                      {"q5_0", GGML_TYPE_Q5_0}, {"q5_1", GGML_TYPE_Q5_1}, {"q8_0", GGML_TYPE_Q8_0},
                                                      {"iq4_nl", GGML_TYPE_IQ4_NL}, {"iq4_xs", GGML_TYPE_IQ4_XS},
                                                      {"iq2_xxs", GGML_TYPE_IQ2_XXS}, {"iq2_xs", GGML_TYPE_IQ2_XS}, {"iq2_s", GGML_TYPE_IQ2_S},
                                                      {"iq3_xxs", GGML_TYPE_IQ3_XXS}, {"iq3_s", GGML_TYPE_IQ3_S}, {"mxfp4", GGML_TYPE_MXFP4},
                                                      {"tq1_0", GGML_TYPE_TQ1_0}, {"tq2_0", GGML_TYPE_TQ2_0} };
    if (!types.count(qtype_name)) {
        fprintf(stderr, "unknown --ol-type %s (q2_K q3_K q4_K q5_K q6_K q4_0 q4_1 q5_0 q5_1 q8_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 tq1_0 tq2_0)\n", qtype_name.c_str());
        return 1;
    }
    ggml_type qtype = types.at(qtype_name);

    // the recipe (YAML): the type of every tensor it names; a tensor whose type the search does not do, or whose method is plain or keep,
    // is left to the vanilla quantizer (llama-quantize --optiq-dir), the others are searched by OptiQ with that type
    std::map<std::string, int> recipe_types;
    std::set<std::string> recipe_skip;
    std::map<std::string, int> rows_types;                  // method: rows, the rows come from --ol-load-rows as they are
    if (!recipe_path.empty()) {
        recipe rc;
        std::string err;
        if (!recipe_read(recipe_path, rc, err)) {
            fprintf(stderr, "recipe: %s\n", err.c_str());
            return 1;
        }
        auto type_by_name = [](const std::string & n) {
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                if (ggml_type_name((ggml_type) t) && n == ggml_type_name((ggml_type) t)) return t;
            }
            return -1;
        };
        auto is_k = [](int t) { return searchable(t); };
        if (!rc.default_type.empty()) {
            const int t = type_by_name(rc.default_type);
            if (t >= 0 && is_k(t)) { qtype = (ggml_type) t; }
            else { LOG_WRN("recipe: default_type %s is not a type the search does; the tensors that name no type get %s\n", rc.default_type.c_str(), ggml_type_name(qtype)); }
        }
        for (const recipe_entry & e : rc.tensors) {
            const int t = type_by_name(e.type);
            if (t < 0) {
                fprintf(stderr, "recipe: unknown type '%s' for %s\n", e.type.c_str(), e.name.c_str());
                return 1;
            }
            const std::string method = e.method.empty() ? (is_k(t) ? "optiq" : "plain") : e.method;
            if (method != "optiq" && method != "plain" && method != "keep" && method != "rows" && method != "fit") {
                fprintf(stderr, "recipe: unknown method '%s' for %s (optiq, plain, keep, rows or fit)\n", method.c_str(), e.name.c_str());
                return 1;
            }
            if (method == "fit") {            // the router of the architecture refitted to the input it reads (the rows stay float)
                if (t != GGML_TYPE_F32) {
                    fprintf(stderr, "recipe: %s is method fit: its type is f32\n", e.name.c_str());
                    return 1;
                }
                recipe_types[e.name] = t;
                continue;
            }
            if (method == "rows") {
                if (!is_k(t) || load_rows.empty()) {
                    fprintf(stderr, "recipe: %s is method rows: it needs a type the search does (K, legacy, IQ, mxfp4, tq1_0, tq2_0) and --ol-load-rows\n", e.name.c_str());
                    return 1;
                }
                rows_types[e.name] = t;
                recipe_skip.insert(e.name);
                continue;
            }
            if (method == "optiq" && !is_k(t)) {
                // the search needs a layout of the format that the engine knows (optiq-fmt.h)
                LOG_WRN("recipe: %s is %s, which the search does not do (K, legacy, IQ, mxfp4, tq1_0, tq2_0); it is left to the vanilla quantizer\n", e.name.c_str(), e.type.c_str());
            }
            if (method == "optiq" && is_k(t)) {
                recipe_types[e.name] = t;
            } else {
                recipe_skip.insert(e.name);
            }
        }
        LOG_INF("recipe %s: %zu tensors for OptiQ, %zu left to the vanilla quantizer, default %s\n", recipe_path.c_str(), recipe_types.size(), recipe_skip.size(), ggml_type_name(qtype));
    }
    optiq_set_recipe(recipe_types, recipe_skip, (int) qtype);
    o.qtype = qtype;
    o.recipe_types = std::move(recipe_types);
    o.recipe_skip = std::move(recipe_skip);
    o.rows_types = std::move(rows_types);
    return -1;
}
