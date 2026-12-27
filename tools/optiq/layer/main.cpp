// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// optiq-layer: quantizes a model layer by layer (layer_main, sweep.cpp).
#include "internal.h"
#include "../optiq-license.h"

int main(int argc, char ** argv) {
    if (optiq_print_licenses(argc, argv)) {
        return 0;
    }
    int result = 1;
    try { result = layer_main(argc, argv); }
    catch (const std::exception & e) { LOG_ERR("optiq-layer: %s\n", e.what()); }
    catch (...) { LOG_ERR("optiq-layer: unknown failure\n"); }
    optiq_prefetch_clear();
    llama_backend_free();
    return result;
}

