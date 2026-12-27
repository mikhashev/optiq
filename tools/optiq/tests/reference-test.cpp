// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/capture/optiq-reference.h"
#include "../stage/geometry/optiq-residual.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>

static void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
static auto sequential = [](size_t n, auto && fn) { fn(0, n); };

int main() {
    try {
        optiq_mem::init();
        // The exact BF16 rounding cell is the noise threshold for an unpaired
        // MoE reference. Preserve significant drift, suppress only differences
        // the stored reference cannot resolve, including a binade boundary.
        for (float actual : {1001.f, 6900.f, 1.f, 0.f, -1001.f}) {
            check(optiq_reference::within_reference_precision(actual, optiq_reference::bf16(actual)) == actual,
                  "BF16 reference precision invented upstream drift");
        }
        check(optiq_reference::within_reference_precision(1010.f, optiq_reference::bf16(1001.f)) == 1000.f,
              "significant upstream drift was hidden");
        check(optiq_reference::within_reference_precision(1.005f, optiq_reference::bf16(1.f)) == 1.f,
              "BF16 cell boundary was ignored");
        optiq_dump quant, ref;
        quant.C = ref.C = 1;
        ref.half = true;
        const std::vector<float> q = {1001.f, 1002.f, 999.f, 6900.f};
        const std::vector<float> v = {1001.f, 1001.f, 1001.f, 6900.f};
        const std::vector<uint16_t> expected = {0, 0x3f80, 0xc000, 0}; // 0, 1, -2, 0
        quant.X.assign(q.begin(), q.end());
        const auto * original = static_cast<const optiq_dump &>(quant).X.data();
        optiq_reference::append(ref, &quant, v.data(), 0, 2, v.size(), sequential);
        auto snapshot = ref.delta;
        optiq_reference::append(ref, &quant, v.data() + 2, 2, 2, v.size(), sequential);
        check(ref.delta.size() == expected.size(), "batched difference has wrong size");
        const auto & delta = ref.delta;
        for (size_t i = 0; i < expected.size(); ++i) check(delta[i] == expected[i], "difference was rounded before subtraction");
        check(snapshot.size() == 2 && snapshot[0] == 0 && snapshot[1] == 0x3f80, "append damaged an earlier snapshot");
        check(static_cast<const optiq_dump &>(quant).X.data() == original, "paired capture copied the quantized inputs");
        check(ref.X.empty() && ref.Xh.size() == v.size(), "FP32 vanilla activations were retained");

          // Stream pairing is positional even for MoE; subtract before either
          // operand is compressed, including at a BF16 rounding boundary.
          optiq_dump midq, midv;
          midq.C = midv.C = 2; midv.half = midv.delta_only = true;
          const float mq[] = {1001.5f, 1002.01f, 1001.5f, 1002.01f};
          const float mv[] = {1000.5f, 1001.99f, 1000.5f, 1001.99f};
          midq.X.assign(mq, mq + 4);
          optiq_reference::append(midv, &midq, mv, 0, 2, 4, sequential);
          optiq_reference::append(midv, &midq, mv + 2, 2, 2, 4, sequential);
          for (size_t i = 0; i < 4; ++i)
            check(midv.delta[i] == optiq_reference::bf16(mq[i] - mv[i]), "stream drift rounded before subtraction");
          check(midv.Xh.empty() && midv.X.empty() && midv.values() == 4, "delta-only reference retained activations or lost shape");
          bool missing = false;
          try { optiq_reference::append(midv, nullptr, mv, 4, 2, 6, sequential); }
          catch (const std::runtime_error &) { missing = true; }
          check(missing && midv.values() == 4, "delta-only capture accepted a missing pair");

          const float qw[] = {1.1f, 1.1f, 1.1f, 1.1f}, vw[] = {1, 1, 1, 1}, zero[] = {0, 0, 0, 0};
          const float correction = optiq_residual::scatter(qw, vw, 4).correction([](int64_t) { return 0.f; }, 100.f);
          check(std::fabs((100.f - correction) * qw[0] - 100.f) < 1e-5f, "HC injection mismatch was not compensated");
          const float drift[] = {1, -3, 5, 2};
          check(optiq_residual::scatter(vw, vw, 4).correction([&](int64_t s) { return drift[s]; }, 100.f) == 1.25f,
              "equal HC weights changed the original drift fold");
          check(optiq_residual::scatter(zero, vw, 4).correction([&](int64_t s) { return drift[s]; }, 100.f) == 0,
              "zero HC weights produced a correction");
          const float qmix[] = {0.5f, 1.25f, 1.5f, 0.25f};
          const float vmix[] = {1, 0.75f, 1.25f, 1.5f};
          const float s = optiq_residual::scatter(qmix, vmix, 4).correction([&](int64_t k) { return drift[k]; }, 37.f);
          double derivative = 0;
          for (int k = 0; k < 4; ++k) derivative += qmix[k] * (drift[k] - qmix[k] * s + (qmix[k] - vmix[k]) * 37);
          check(std::fabs(derivative) < 1e-5, "HC correction does not minimize residual energy");

        // A padded quantized input and an unpadded vanilla input must align by token, not by scalar offset.
        optiq_dump padded, narrow;
        padded.C = 4; narrow.C = 3; narrow.half = true;
        const std::vector<float> qp = {1001, 1002, 999, 0, 6900, 6901, 6898, 0};
        const std::vector<float> vn = {1001, 1001, 1001, 6900, 6900, 6900};
        padded.X.assign(qp.begin(), qp.end());
        optiq_reference::append(narrow, &padded, vn.data(), 0, 3, vn.size(), sequential);
        optiq_reference::append(narrow, &padded, vn.data() + 3, 3, 3, vn.size(), sequential);
        const auto & nd = narrow.delta;
        for (size_t i = 0; i < vn.size(); ++i) check(nd[i] == expected[i % 3], "padded inputs were paired at the wrong offset");

        // Missing/mismatched pairs must not leave a delta with an uninitialized gap that looks complete.
        optiq_dump incomplete;
        incomplete.C = 1; incomplete.half = true;
        optiq_reference::append(incomplete, nullptr, v.data(), 0, 2, v.size(), sequential);
        optiq_reference::append(incomplete, &quant, v.data() + 2, 2, 2, v.size(), sequential);
        check(incomplete.delta.empty() && incomplete.Xh.size() == v.size(), "incomplete FP32 pairing was accepted");
        bool overflow = false;
        try { optiq_reference::append(incomplete, nullptr, v.data(), SIZE_MAX, 1, 1, sequential); }
        catch (const std::length_error &) { overflow = true; }
        check(overflow, "reference append overflow was not rejected");
        // A capture by groups of batches: the float rows of a group are paired with the vanilla ones and then compressed to bf16, and the next group pairs from
        // where the compressed rows end. The distances and the compressed rows are those of the whole capture made at once, also for a padded quantized input
        for (const int64_t qc : {int64_t(3), int64_t(4)}) {
            const int64_t C = 3, rows = 9;
            std::vector<float> qa(size_t(rows) * qc), va(size_t(rows) * C);
            for (size_t i = 0; i < qa.size(); ++i) qa[i] = 1000.f + float((i * 37) % 101) * 0.37f;
            for (int64_t r = 0; r < rows; ++r) for (int64_t k = 0; k < C; ++k) va[size_t(r * C + k)] = qa[size_t(r * qc + k)] - 0.01f * float(1 + (r * 5 + k) % 7);
            optiq_dump wq, wv;
            wq.C = qc; wv.C = C; wv.half = wv.delta_only = true;
            wq.X.assign(qa.begin(), qa.end());
            optiq_reference::append(wv, &wq, va.data(), 0, va.size(), va.size(), sequential);
            optiq_dump gq, gv;
            gq.C = qc; gv.C = C; gv.half = gv.delta_only = true;
            for (const auto & group : { std::pair<int64_t, int64_t>{0, 4}, {4, 6}, {6, 9} }) {
                gq.X.assign(qa.begin() + size_t(group.first * qc), qa.begin() + size_t(group.second * qc));
                optiq_reference::append(gv, &gq, va.data() + size_t(group.first * C), size_t(group.first * C), size_t((group.second - group.first) * C), va.size(), sequential);
                gq.compress_tail(sequential, qa.size());
            }
            check(gv.delta.size() == wv.delta.size(), "the groups of a capture paired a different number of values");
            for (size_t i = 0; i < wv.delta.size(); ++i) check(gv.delta[i] == wv.delta[i], "the distance of a group differs from that of the whole capture");
            check(gq.X.empty() && gq.x_base == qa.size() && gq.Xb.size() == qa.size(), "the groups were not all compressed to where the next one starts");
            for (size_t i = 0; i < qa.size(); ++i) check(gq.Xb[i] == optiq_dump::narrow(qa[i]), "a compressed group is not the bf16 of its rows");
        }
        puts("reference: FP32 input/stream deltas, delta-only storage, routed fallback, padded batches, groups of batches, HC scatter mismatch and least-squares optimum OK");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
