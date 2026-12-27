#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

enum ggml_type { GGML_TYPE_F32 = 0 };

template <typename T>
struct optiq_buffer : std::vector<T> {
    using std::vector<T>::vector;
    void resize_uninitialized(size_t n) { this->resize(n); }
};

namespace optiq_mem {
struct gate {
    gate(size_t, const char *) {}
};
}

struct arch_info {
    std::string router;
    std::string router_norm;
    std::vector<std::string> attention_writers;
};
extern const arch_info * g_arch;

struct weight_location {
    ggml_type type = GGML_TYPE_F32;
};

struct wtensor {
    std::string name;
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;
    int64_t ne0_orig = 0;
    optiq_buffer<float> data;
    ggml_type type = GGML_TYPE_F32;
};

struct optiq_dumps {
    std::map<std::string, double> writer_gain;
};

struct inputs {
    std::shared_ptr<const optiq_buffer<float>> A;
    std::shared_ptr<const optiq_buffer<uint16_t>> A16;
    std::shared_ptr<const optiq_buffer<uint16_t>> Ad;
    int64_t T = 0;
};

struct router_fit_report {
    double before = 0, after = 0;
    double plain_before = 0, plain_after = 0;
    int64_t tokens = 0, flips_before = 0, flips_after = 0, ties_vanilla = 0;
    int top = 0;
};

template <typename Fn>
inline void par_for(int64_t n, Fn && fn, int64_t = 1) {
    fn(0, n);
}

const weight_location * locate_weight(const std::string & name);
bool load_weight(const std::string & name, wtensor & out);
void dequant(const uint8_t * blocks, int64_t R, int n, optiq_buffer<float> & q, int qt);

int optiq_router_pull(const float *, const uint16_t *, const uint16_t *, int64_t, int,
                      const float *, const float *, int64_t, const uint16_t *, const float *, int,
                      const float *, const float *, const float *, uint16_t *, double *, int);
int optiq_router_logits(const float * A, const uint16_t * A16, int64_t T, int n,
                        const float * W, int E, float * Z, int device);
int optiq_router_gram(const float * A, const uint16_t * A16, int64_t T, int n,
                      const float * s, const float * Wd, int E, double * G, double * C, int device);
int optiq_router_solve(const double * G, int n, const double * C, int E, double * dW, int device);

bool router_fit(const wtensor & w, const inputs & in, int n, int K, int device,
                optiq_buffer<float> & dW, router_fit_report & rep,
                optiq_buffer<float> * drift = nullptr, optiq_buffer<float> * left = nullptr);
