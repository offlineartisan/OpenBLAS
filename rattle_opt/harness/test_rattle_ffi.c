/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * Direct C FFI parity and interleaved pinned CPU-0 benchmark harness comparing
 * OpenBLAS C kernels vs proved Rattle kernels (`libopenblas_rattle.so`).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cblas.h"
#include "openblas_rattle.h"

static uint32_t f32_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static uint64_t f64_bits(double d)
{
    uint64_t u;
    memcpy(&u, &d, sizeof(u));
    return u;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(void)
{
    /* 1. Exhaustive 65,536-value parity: OpenBLAS C vs rattle-base vs rattle-opt */
    const size_t N = 65536;
    uint16_t *in = (uint16_t *)aligned_alloc(64, N * sizeof(uint16_t));
    float *c_f32 = (float *)aligned_alloc(64, N * sizeof(float));
    uint32_t *rb_f32 = (uint32_t *)aligned_alloc(64, N * sizeof(uint32_t));
    uint32_t *ro_f32 = (uint32_t *)aligned_alloc(64, N * sizeof(uint32_t));
    double *c_f64 = (double *)aligned_alloc(64, N * sizeof(double));
    uint64_t *rb_f64 = (uint64_t *)aligned_alloc(64, N * sizeof(double));
    uint64_t *ro_f64 = (uint64_t *)aligned_alloc(64, N * sizeof(double));

    for (size_t i = 0; i < N; i++) in[i] = (uint16_t)i;

    cblas_sbf16tos((blasint)N, in, 1, c_f32, 1);
    openblas_rattle_sbf16tos_base(N, in, N, rb_f32, N);
    openblas_rattle_sbf16tos_opt(N, in, N, ro_f32, N);

    cblas_dbf16tod((blasint)N, in, 1, c_f64, 1);
    openblas_rattle_dbf16tod_base(N, in, N, rb_f64, N);
    openblas_rattle_dbf16tod_opt(N, in, N, ro_f64, N);

    int f32_diff = 0, f64_diff = 0;
    for (size_t i = 0; i < N; i++) {
        uint32_t cu = f32_bits(c_f32[i]);
        if (cu != rb_f32[i] || cu != ro_f32[i]) {
            if (f32_diff < 5)
                fprintf(stderr, "FFI f32 diff b=0x%04zx: c=%08x rbase=%08x ropt=%08x\n",
                        i, cu, rb_f32[i], ro_f32[i]);
            f32_diff++;
        }
        uint64_t cd = f64_bits(c_f64[i]);
        uint64_t rbd = rb_f64[i];
        uint64_t rod = ro_f64[i];
        if (cd != rbd || cd != rod) {
            if (f64_diff < 5)
                fprintf(stderr, "FFI f64 diff b=0x%04zx: c=%016llx rbase=%016llx ropt=%016llx\n",
                        i, (unsigned long long)cd, (unsigned long long)rbd, (unsigned long long)rod);
            f64_diff++;
        }
    }
    if (f32_diff || f64_diff) {
        fprintf(stderr, "FFI EXHAUSTIVE PARITY FAIL: f32_diff=%d f64_diff=%d\n", f32_diff, f64_diff);
        return 1;
    }

    /* 2. Edge lengths 0..65 & strided (2, 3) parity */
    for (size_t n = 0; n <= 65; n++) {
        memset(c_f32, 0xA5, 80 * sizeof(float));
        memset(rb_f32, 0xA5, 80 * sizeof(uint32_t));
        memset(ro_f32, 0xA5, 80 * sizeof(uint32_t));
        cblas_sbf16tos((blasint)n, in + 32700, 1, c_f32, 1);
        openblas_rattle_sbf16tos_base(n, in + 32700, 80, rb_f32, 80);
        openblas_rattle_sbf16tos_opt(n, in + 32700, 80, ro_f32, 80);
        if (memcmp(c_f32, rb_f32, 80 * sizeof(uint32_t)) != 0 ||
            memcmp(c_f32, ro_f32, 80 * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "FFI EDGE PARITY FAIL n=%zu\n", n);
            return 1;
        }
    }
    {
        size_t n = 1000;
        memset(c_f32, 0x5A, 3 * n * sizeof(float));
        memset(rb_f32, 0x5A, 3 * n * sizeof(uint32_t));
        memset(ro_f32, 0x5A, 3 * n * sizeof(uint32_t));
        cblas_sbf16tos((blasint)n, in, 2, c_f32, 3);
        openblas_rattle_sbf16tos_strided_base(n, in, N, 2, rb_f32, 3 * n, 3);
        openblas_rattle_sbf16tos_strided_opt(n, in, N, 2, ro_f32, 3 * n, 3);
        if (memcmp(c_f32, rb_f32, 3 * n * sizeof(uint32_t)) != 0 ||
            memcmp(c_f32, ro_f32, 3 * n * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "FFI STRIDED PARITY FAIL\n");
            return 1;
        }
    }
    printf("FFI_PARITY: PASS (65536/65536 f32 & f64 exact, edges 0..65, strided 2,3)\n");

    /* 3. Interleaved multi-arm pinned CPU-0 benchmark (native vs rattle-base vs rattle-opt) */
    const int sizes[] = {1024, 16384, 262144};
    const int rounds = 31;
    double tc[31], trb[31], tro[31];
    size_t max_n = 262144;
    uint16_t *b_in = (uint16_t *)aligned_alloc(64, max_n * sizeof(uint16_t));
    float *b_out_c = (float *)aligned_alloc(64, max_n * sizeof(float));
    uint32_t *b_out_r = (uint32_t *)aligned_alloc(64, max_n * sizeof(uint32_t));
    double *bd_out_c = (double *)aligned_alloc(64, max_n * sizeof(double));
    uint64_t *bd_out_r = (uint64_t *)aligned_alloc(64, max_n * sizeof(double));
    uint32_t st = 0x12345678u;
    for (size_t i = 0; i < max_n; i++) {
        st = st * 1664525u + 1013904223u;
        uint16_t sign = (uint16_t)((st >> 31) << 15);
        uint16_t exp  = (uint16_t)(((st >> 23) % 254u + 1u) << 7);
        uint16_t mant = (uint16_t)((st >> 16) & 0x7fu);
        b_in[i] = (uint16_t)(sign | exp | mant);
    }

    for (int s = 0; s < 3; s++) {
        size_t n = (size_t)sizes[s];
        int reps = (n <= 1024) ? 4000 : (n <= 16384) ? 400 : 40;
        for (int w = 0; w < 5; w++) {
            cblas_sbf16tos((blasint)n, b_in, 1, b_out_c, 1);
            openblas_rattle_sbf16tos_base(n, b_in, n, b_out_r, n);
            openblas_rattle_sbf16tos_opt(n, b_in, n, b_out_r, n);
        }
        for (int r = 0; r < rounds; r++) {
            double t0 = now_ns();
            for (int k = 0; k < reps; k++) cblas_sbf16tos((blasint)n, b_in, 1, b_out_c, 1);
            tc[r] = (now_ns() - t0) / reps;

            t0 = now_ns();
            for (int k = 0; k < reps; k++) openblas_rattle_sbf16tos_base(n, b_in, n, b_out_r, n);
            trb[r] = (now_ns() - t0) / reps;

            t0 = now_ns();
            for (int k = 0; k < reps; k++) openblas_rattle_sbf16tos_opt(n, b_in, n, b_out_r, n);
            tro[r] = (now_ns() - t0) / reps;
        }
        qsort(tc, rounds, sizeof(double), cmp_double);
        qsort(trb, rounds, sizeof(double), cmp_double);
        qsort(tro, rounds, sizeof(double), cmp_double);
        printf("FFI_BENCH sbf16tos n=%-6zu  native=%8.1f ns  rattle-base=%8.1f ns  rattle-opt=%8.1f ns\n",
               n, tc[rounds/2], trb[rounds/2], tro[rounds/2]);

        for (int w = 0; w < 5; w++) {
            cblas_dbf16tod((blasint)n, b_in, 1, bd_out_c, 1);
            openblas_rattle_dbf16tod_base(n, b_in, n, bd_out_r, n);
            openblas_rattle_dbf16tod_opt(n, b_in, n, bd_out_r, n);
        }
        for (int r = 0; r < rounds; r++) {
            double t0 = now_ns();
            for (int k = 0; k < reps; k++) cblas_dbf16tod((blasint)n, b_in, 1, bd_out_c, 1);
            tc[r] = (now_ns() - t0) / reps;

            t0 = now_ns();
            for (int k = 0; k < reps; k++) openblas_rattle_dbf16tod_base(n, b_in, n, bd_out_r, n);
            trb[r] = (now_ns() - t0) / reps;

            t0 = now_ns();
            for (int k = 0; k < reps; k++) openblas_rattle_dbf16tod_opt(n, b_in, n, bd_out_r, n);
            tro[r] = (now_ns() - t0) / reps;
        }
        qsort(tc, rounds, sizeof(double), cmp_double);
        qsort(trb, rounds, sizeof(double), cmp_double);
        qsort(tro, rounds, sizeof(double), cmp_double);
        printf("FFI_BENCH dbf16tod n=%-6zu  native=%8.1f ns  rattle-base=%8.1f ns  rattle-opt=%8.1f ns\n",
               n, tc[rounds/2], trb[rounds/2], tro[rounds/2]);
    }

    free(in); free(c_f32); free(rb_f32); free(ro_f32);
    free(c_f64); free(rb_f64); free(ro_f64);
    free(b_in); free(b_out_c); free(b_out_r); free(bd_out_c); free(bd_out_r);
    return 0;
}
