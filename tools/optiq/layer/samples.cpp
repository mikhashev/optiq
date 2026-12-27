// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// The sample set of the search: sequences cut from random permutations of the vocabulary, and chunks of a text.
#include "internal.h"

std::vector<std::vector<llama_token>> make_chunks(const llama_vocab * vocab, const common_params & params, int per, int seed, int & n_seqs, int n_chunks) {
    std::vector<std::vector<llama_token>> chunks;
    {
        std::vector<llama_token> usable;
        const int nv = llama_vocab_n_tokens(vocab);
        for (int t = 0; t < nv; ++t) {
            if (!llama_vocab_is_control(vocab, t) && !llama_vocab_is_eog(vocab, t)) {
                usable.push_back(t);
            }
        }
        // the random sequences are cut from a stream of random permutations of the vocabulary, so every token of it appears once
        // before any token appears twice; without --ol-seqs there are as many sequences as cover the whole vocabulary
        std::mt19937_64 rng(seed);
        if (n_seqs <= 0) {
            n_seqs = (int) ((usable.size() + per - 1) / per);
        }
        std::vector<llama_token> perm = usable;
        size_t at = perm.size();
        auto next_token = [&]() {
            if (at == perm.size()) {
                std::shuffle(perm.begin(), perm.end(), rng);
                at = 0;
            }
            return perm[at++];
        };
        for (int s = 0; s < n_seqs; ++s) {
            std::vector<llama_token> c(per);
            for (auto & t : c) {
                t = next_token();
            }
            chunks.push_back(std::move(c));
        }
        if (!params.prompt.empty() && n_chunks > 0) {
            const std::vector<llama_token> tokens = common_tokenize(vocab, params.prompt, false, true);
            const int nc = std::min(n_chunks, (int) (tokens.size() / per));
            for (int c = 0; c < nc; ++c) {
                chunks.emplace_back(tokens.begin() + (size_t) c * per, tokens.begin() + (size_t) (c + 1) * per);
            }
        }
    }
    return chunks;
}
