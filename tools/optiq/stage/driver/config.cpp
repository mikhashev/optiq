// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The settings the drivers hand to the stage code (the model files, the architecture, the recipe, the importance matrix) and the ggml-to-engine type map.
#include "internal.h"

std::vector<std::string> g_models;
int g_seq_len = 0;
int g_expert_used = 0;
int g_block_size = 0;
int g_device = 0;

// the importance matrix of the calibration text (llama-imatrix on the same Pansophia file and the same chunks): the start
// of the search of a K-quant is the quantization with it, as the stock quantizer would make it, where the matrix has the
// tensor (a tensor it does not have starts from the diagonal of E a^2 of its own inputs)
const common_imatrix * g_imatrix = nullptr;
void optiq_set_imatrix(const void * imatrix) { g_imatrix = static_cast<const common_imatrix *>(imatrix); }

const optiq_arch * g_arch = nullptr;

void optiq_set_arch(const optiq_arch * a) { g_arch = a; }

float g_relu_clamp = 0.0f;
void optiq_set_relu_clamp(float limit) { g_relu_clamp = limit; }

// the tensors the loaded model has (the layer driver sets it): a weight of the model that the weight files do not hold is an
// error, not something to skip
static const std::set<std::string> * g_have = nullptr;

void optiq_set_present(const std::set<std::string> * have) { g_have = have; }

bool must_have(const std::string & name) { return g_have && g_have->count(name); }

// the architecture entry of a model file (general.architecture)
const optiq_arch * optiq_arch_of_file(const std::string & path) {
    gguf_init_params ip = { true, nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) return nullptr;
    const int64_t k = gguf_find_key(g, "general.architecture");
    const optiq_arch * a = k >= 0 ? optiq_arch_find(gguf_get_val_str(g, k)) : nullptr;
    gguf_free(g);
    return a;
}

int g_qtype = GGML_TYPE_Q4_K;

// the recipe: the type of a tensor, and the tensors it leaves to the vanilla quantizer (method plain or keep, or a type the
// search does not do)
static std::map<std::string, int> g_types;
static std::set<std::string> g_skip;
int type_for(const std::string & name) { const auto it = g_types.find(name); return it != g_types.end() ? it->second : g_qtype; }
bool wanted(const std::string & name) { return !g_skip.count(name); }

void optiq_set_recipe(const std::map<std::string, int> & types, const std::set<std::string> & skip, int default_type) {
    g_types = types;
    g_skip = skip;
    g_qtype = default_type;
    ggml_quantize_init((ggml_type) g_qtype);
    for (const auto & kv : g_types) ggml_quantize_init((ggml_type) kv.second);
}
int optiq_type_of(const std::string & name) { return type_for(name); }
bool optiq_wanted(const std::string & name) { return wanted(name); }

int oq_type_of(int ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_Q2_K: return OQ_Q2_K;
        case GGML_TYPE_Q3_K: return OQ_Q3_K;
        case GGML_TYPE_Q5_K: return OQ_Q5_K;
        case GGML_TYPE_Q6_K: return OQ_Q6_K;
        case GGML_TYPE_Q4_0: return OQ_Q4_0;
        case GGML_TYPE_Q4_1: return OQ_Q4_1;
        case GGML_TYPE_Q5_0: return OQ_Q5_0;
        case GGML_TYPE_Q5_1: return OQ_Q5_1;
        case GGML_TYPE_Q8_0: return OQ_Q8_0;
        case GGML_TYPE_IQ4_NL: return OQ_IQ4_NL;
        case GGML_TYPE_IQ4_XS: return OQ_IQ4_XS;
        case GGML_TYPE_MXFP4: return OQ_MXFP4;
        case GGML_TYPE_IQ2_XXS: return OQ_IQ2_XXS;
        case GGML_TYPE_IQ2_XS:  return OQ_IQ2_XS;
        case GGML_TYPE_IQ2_S:   return OQ_IQ2_S;
        case GGML_TYPE_IQ3_XXS: return OQ_IQ3_XXS;
        case GGML_TYPE_IQ3_S:   return OQ_IQ3_S;
        case GGML_TYPE_TQ1_0:   return OQ_TQ1_0;
        case GGML_TYPE_TQ2_0:   return OQ_TQ2_0;
        default:             return OQ_Q4_K;
    }
}
