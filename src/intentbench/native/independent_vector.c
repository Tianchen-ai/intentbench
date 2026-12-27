/* The submitted comparison ABI. Only the externally compiled operand
 * implementation is linked to this clock. */
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <riscv_vector.h>

size_t reference_vlen(void) { return 8 * __riscv_vsetvlmax_e8m1(); }

#if defined(REFERENCE_ROWS)
extern void gemm_bias(const int8_t *, const int8_t *, const int32_t *, int32_t *, size_t, size_t, size_t);
#elif defined(REFERENCE_LINEAR)
extern void causal_linear_attention(const float *, const float *, const float *, float *, float *,
                                    size_t, size_t, size_t, size_t);
#elif defined(REFERENCE_CAUSAL)
extern void causal_attention(const float *, const float *, const float *, float *, const float *,
                             size_t, size_t, size_t, size_t, size_t);
#elif defined(REFERENCE_Q4)
extern void production_mul_mat_q4_k(const uint8_t *, const float *, uint8_t *, float *, size_t, size_t, size_t);
#else
#error "unbound independent reference"
#endif

double reference_time(void *a, void *b, void *c, void *d, void *e) {
    struct timespec begin, end;
    clock_gettime(CLOCK_MONOTONIC, &begin);
#if defined(REFERENCE_ROWS)
    gemm_bias(a, b, c, d, REFERENCE_ROWS, 4096, 4096);
#elif defined(REFERENCE_LINEAR)
    causal_linear_attention(a, b, c, d, e, 8, 128, 32, 32);
#elif defined(REFERENCE_CAUSAL)
    causal_attention(a, b, c, d, e, 8, 128, 32, 128, 32);
#elif defined(REFERENCE_Q4)
    /* Include Q8_K allocation, activation quantization and release. */
    uint8_t *tmp = aligned_alloc(16, 16 * 292);
    if (!tmp) return -1.;
    production_mul_mat_q4_k(a, b, tmp, c, 4096, 4096, 1);
    free(tmp);
#endif
    clock_gettime(CLOCK_MONOTONIC, &end);
    return (end.tv_sec - begin.tv_sec) * 1.e3 + (end.tv_nsec - begin.tv_nsec) * 1.e-6;
}
