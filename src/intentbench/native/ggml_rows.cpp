// Single-thread GGML calls for the RISC-V study. Each invocation has its
// graph, weights and workspace ready before timing. Activation quantization
// remains part of each ggml_mul_mat call.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "ggml-quants.h"
#include "quants.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <random>
#include <riscv_vector.h>

extern "C" double ggml_vec_soft_max_f32(int, float *, const float *, float);

// GGML's unfused row RMSNorm is internal to the CPU backend. This row body
// follows ggml_compute_forward_rms_norm_f32 and ggml_vec_scale_f32 (MIT).
static void rms_row(int n, const float *x, float *y, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += double(x[i] * x[i]);
    const float scale = 1.0f / std::sqrt(float(sum / n) + eps);
    std::memcpy(y, x, size_t(n) * sizeof(float));
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        auto v = __riscv_vle32_v_f32m8(y + i, vl);
        __riscv_vse32_v_f32m8(y + i, __riscv_vfmul_vf_f32m8(v, scale, vl), vl);
        i += int(vl);
    }
}

struct Reference {
    ggml_context *context = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_tensor *out = nullptr;

    ~Reference() {
        if (buffer) ggml_backend_buffer_free(buffer);
        if (backend) ggml_backend_free(backend);
        if (context) ggml_free(context);
    }

    bool init(int m, int n, int k, const void *w, const void *x) {
        constexpr size_t nodes = 16;
        context = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(nodes, false),
                             nullptr, true});
        if (!context) return false;
        auto weights = ggml_new_tensor_2d(context, GGML_TYPE_Q4_K, k, n);
        auto activations = ggml_new_tensor_2d(context, GGML_TYPE_F32, k, m);
        out = ggml_mul_mat(context, weights, activations);
        backend = ggml_backend_cpu_init();
        if (!backend) return false;
        ggml_backend_cpu_set_n_threads(backend, 1);
        if (!ggml_backend_supports_op(backend, out)) return false;
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        if (!buffer) return false;
        ggml_backend_tensor_set(weights, w, 0, ggml_nbytes(weights));
        ggml_backend_tensor_set(activations, x, 0, ggml_nbytes(activations));
        graph = ggml_new_graph_custom(context, nodes, false);
        ggml_build_forward_expand(graph, out);
        return true;
    }
};

extern "C" Reference *projection(int m, int n, int k, const void *w, const void *x) {
    auto r = new Reference;
    if (r->init(m, n, k, w, x)) return r;
    delete r;
    return nullptr;
}

extern "C" void finish(Reference *r) { delete r; }

// Construct a valid encoded record, or the finite random record used for
// the original dequantization comparison. No packing runs inside the timer.
extern "C" int make_record(void *w, int seed) {
    static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q8_K) == 292);
    float values[256], importance[256];
    if (seed < 0) {
        std::mt19937 generator(0x57454654u + 8);
        std::uniform_int_distribution<unsigned> bytes(0, 255);
        for (int attempt = 0; attempt < 4096; ++attempt) {
            for (int j = 0; j < 144; ++j) static_cast<uint8_t *>(w)[j] = bytes(generator);
            dequantize_row_q4_K(static_cast<const block_q4_K *>(w), values, 256);
            if (std::all_of(values, values + 256, [](float v) { return std::isfinite(v); }))
                return 0;
        }
        return 1;
    }
    for (int j = 0; j < 256; ++j) {
        values[j] = ((j * 19 + seed * 7) % 127 - 63) / 13.0f;
        importance[j] = 1.0f;
    }
    return ggml_quantize_chunk(GGML_TYPE_Q4_K, values, w, 0, 1, 256, importance) != 144;
}

extern "C" double reference_time(Reference *r, int op, int rows, int k,
                                 const void *input, void *out, float *mass) {
    struct timespec begin, end;
    auto x = static_cast<const float *>(input);
    auto y = static_cast<float *>(out);
    clock_gettime(CLOCK_MONOTONIC, &begin);
    switch (op) {
    case 0:
        for (int i = 0; i < rows; ++i)
            mass[i] = float(ggml_vec_soft_max_f32(k, y + i*k, x + i*k, 1.25f));
        break;
    case 1:
        for (int i = 0; i < rows; ++i) rms_row(k, x + i*k, y + i*k, 1.e-5f);
        break;
    case 2:
        for (int i = 0; i < rows; ++i)
            quantize_row_q8_K(x + i*k, static_cast<block_q8_K *>(out) + i*(k/256), k);
        break;
    case 3:
        for (int i = 0; i < rows; ++i)
            dequantize_row_q4_K(static_cast<const block_q4_K *>(input) + i*(k/256), y + i*k, k);
        break;
    case 4:
        if (!r || ggml_backend_graph_compute(r->backend, r->graph) != GGML_STATUS_SUCCESS)
            return -1.0;
        break;
    default:
        return -1.0;
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    if (op == 4) ggml_backend_tensor_get(r->out, y, 0, ggml_nbytes(r->out));
    return (end.tv_sec - begin.tv_sec) * 1.e3 + (end.tv_nsec - begin.tv_nsec) * 1.e-6;
}
