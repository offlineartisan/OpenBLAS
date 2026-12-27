/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * Exhaustive 65,536-value oracle, compatibility/accuracy verifier, and pinned
 * benchmark harness for OpenBLAS cblas_sbf16tos / cblas_dbf16tod / sbf16tos_ / dbf16tod_.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cblas.h"
#include "common.h"

/* Independent mathematical reference (no OpenBLAS kernel code). */
static uint32_t ref_bf16_to_f32_bits(uint16_t b)
{
    uint32_t sign = (uint32_t)(b >> 15) & 1u;
    uint32_t exp  = (uint32_t)(b >> 7) & 0xffu;
    uint32_t mant = (uint32_t)(b & 0x7fu);

    if (exp == 0u) {
        return sign << 31;
    }
    if (exp == 0xffu) {
        if (mant != 0u) {
            mant |= 0x40u; /* force quiet NaN */
        }
        return (sign << 31) | (0xffu << 23) | (mant << 16);
    }
    return (sign << 31) | (exp << 23) | (mant << 16);
}

static uint64_t ref_bf16_to_f64_bits(uint16_t b)
{
    uint32_t u32 = ref_bf16_to_f32_bits(b);
    float f;
    double d;
    uint64_t u64;
    memcpy(&f, &u32, sizeof(f));
    d = (double)f;
    memcpy(&u64, &d, sizeof(u64));
    return u64;
}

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

static int verify_all(const char *dump_prefix, const char *cmp_prefix)
{
    bfloat16 *all_in = (bfloat16 *)malloc(65536 * sizeof(bfloat16));
    float *all_f32 = (float *)malloc(65536 * sizeof(float));
    double *all_f64 = (double *)malloc(65536 * sizeof(double));
    if (!all_in || !all_f32 || !all_f64) {
        fprintf(stderr, "OOM\n");
        return 1;
    }

    for (uint32_t i = 0; i < 65536; i++) {
        all_in[i] = (bfloat16)i;
    }

    /* 1. Exhaustive 65,536-value contiguous check for sbf16tos & dbf16tod */
    cblas_sbf16tos(65536, all_in, 1, all_f32, 1);
    cblas_dbf16tod(65536, all_in, 1, all_f64, 1);

    int errs_f32 = 0, errs_f64 = 0;
    for (uint32_t i = 0; i < 65536; i++) {
        uint32_t got32 = f32_bits(all_f32[i]);
        uint32_t ref32 = ref_bf16_to_f32_bits((uint16_t)i);
        if (got32 != ref32) {
            if (errs_f32 < 10)
                fprintf(stderr, "f32 MISMATCH b=0x%04x: got=0x%08x ref=0x%08x\n", i, got32, ref32);
            errs_f32++;
        }
        uint64_t got64 = f64_bits(all_f64[i]);
        uint64_t ref64 = ref_bf16_to_f64_bits((uint16_t)i);
        if (got64 != ref64) {
            if (errs_f64 < 10)
                fprintf(stderr, "f64 MISMATCH b=0x%04x: got=0x%016llx ref=0x%016llx\n",
                        i, (unsigned long long)got64, (unsigned long long)ref64);
            errs_f64++;
        }
    }
    if (errs_f32 || errs_f64) {
        fprintf(stderr, "EXHAUSTIVE FAIL: f32_errs=%d f64_errs=%d\n", errs_f32, errs_f64);
        return 1;
    }

    if (dump_prefix) {
        char path[512];
        FILE *fp;
        snprintf(path, sizeof(path), "%s_f32.bin", dump_prefix);
        fp = fopen(path, "wb");
        if (!fp || fwrite(all_f32, sizeof(float), 65536, fp) != 65536) return 2;
        fclose(fp);
        snprintf(path, sizeof(path), "%s_f64.bin", dump_prefix);
        fp = fopen(path, "wb");
        if (!fp || fwrite(all_f64, sizeof(double), 65536, fp) != 65536) return 2;
        fclose(fp);
    }
    if (cmp_prefix) {
        char path[512];
        FILE *fp;
        float *ref_f32 = (float *)malloc(65536 * sizeof(float));
        double *ref_f64 = (double *)malloc(65536 * sizeof(double));
        snprintf(path, sizeof(path), "%s_f32.bin", cmp_prefix);
        fp = fopen(path, "rb");
        if (!fp || fread(ref_f32, sizeof(float), 65536, fp) != 65536) return 3;
        fclose(fp);
        snprintf(path, sizeof(path), "%s_f64.bin", cmp_prefix);
        fp = fopen(path, "rb");
        if (!fp || fread(ref_f64, sizeof(double), 65536, fp) != 65536) return 3;
        fclose(fp);
        if (memcmp(all_f32, ref_f32, 65536 * sizeof(float)) != 0) {
            fprintf(stderr, "GOLDEN ORACLE F32 DIFF!\n");
            return 1;
        }
        if (memcmp(all_f64, ref_f64, 65536 * sizeof(double)) != 0) {
            fprintf(stderr, "GOLDEN ORACLE F64 DIFF!\n");
            return 1;
        }
        free(ref_f32);
        free(ref_f64);
    }

    /* 2. Edge lengths 0..129 with canary guards (contiguous + unaligned offsets) */
    const uint32_t canary32 = 0xDEADBEEFu;
    const uint64_t canary64 = 0xCAFEBABEDEADBEEFULL;
    bfloat16 edge_in[256];
    for (int i = 0; i < 256; i++) {
        edge_in[i] = (bfloat16)((i * 257) ^ (i < 16 ? 0x0000 : (i < 32 ? 0x8000 : (i < 48 ? 0x7f80 : 0xff80))));
    }
    for (int align = 0; align < 8; align++) {
        for (int n = 0; n <= 129; n++) {
            float buf32[256];
            double buf64[256];
            for (int i = 0; i < 256; i++) {
                memcpy(&buf32[i], &canary32, sizeof(float));
                memcpy(&buf64[i], &canary64, sizeof(double));
            }
            cblas_sbf16tos(n, edge_in + align, 1, buf32 + 16 + align, 1);
            cblas_dbf16tod(n, edge_in + align, 1, buf64 + 16 + align, 1);
            for (int i = 0; i < 16 + align; i++) {
                if (f32_bits(buf32[i]) != canary32 || f64_bits(buf64[i]) != canary64) {
                    fprintf(stderr, "PRE-CANARY CORRUPT n=%d align=%d i=%d\n", n, align, i);
                    return 1;
                }
            }
            for (int i = 0; i < n; i++) {
                uint16_t b = edge_in[align + i];
                if (f32_bits(buf32[16 + align + i]) != ref_bf16_to_f32_bits(b) ||
                    f64_bits(buf64[16 + align + i]) != ref_bf16_to_f64_bits(b)) {
                    fprintf(stderr, "EDGE MISMATCH n=%d align=%d i=%d\n", n, align, i);
                    return 1;
                }
            }
            for (int i = 16 + align + n; i < 256; i++) {
                if (f32_bits(buf32[i]) != canary32 || f64_bits(buf64[i]) != canary64) {
                    fprintf(stderr, "POST-CANARY CORRUPT n=%d align=%d i=%d\n", n, align, i);
                    return 1;
                }
            }
        }
    }

    /* 3. Stride matrix (positive, negative, zero strides, Fortran & CBLAS interfaces) */
    const int strides[][2] = {
        {1, 1}, {1, 2}, {2, 1}, {2, 3}, {3, 2},
        {0, 1}, {1, 0}, {-1, 1}, {1, -1}, {-1, -1}, {-2, 3}, {2, -3}
    };
    const int n_stride_cases = (int)(sizeof(strides) / sizeof(strides[0]));
    for (int sc = 0; sc < n_stride_cases; sc++) {
        int inc_in = strides[sc][0];
        int inc_out = strides[sc][1];
        int n = 67;
        int span_in = (inc_in == 0) ? 1 : (n * abs(inc_in) + 8);
        int span_out = (inc_out == 0) ? 1 : (n * abs(inc_out) + 8);
        bfloat16 *sin_buf = (bfloat16 *)calloc((size_t)span_in, sizeof(bfloat16));
        float *sout32 = (float *)malloc((size_t)span_out * sizeof(float));
        double *sout64 = (double *)malloc((size_t)span_out * sizeof(double));
        float *ref_out32 = (float *)malloc((size_t)span_out * sizeof(float));
        double *ref_out64 = (double *)malloc((size_t)span_out * sizeof(double));
        for (int i = 0; i < span_in; i++) {
            sin_buf[i] = (bfloat16)((i * 977) & 0xffffu);
        }
        for (int i = 0; i < span_out; i++) {
            memcpy(&sout32[i], &canary32, sizeof(float));
            memcpy(&ref_out32[i], &canary32, sizeof(float));
            memcpy(&sout64[i], &canary64, sizeof(double));
            memcpy(&ref_out64[i], &canary64, sizeof(double));
        }

        cblas_sbf16tos(n, sin_buf, inc_in, sout32, inc_out);
        cblas_dbf16tod(n, sin_buf, inc_in, sout64, inc_out);

        /* Compute reference matching interface/bf16to.c negative-stride adjustment */
        const bfloat16 *pin = sin_buf;
        float *po32 = ref_out32;
        double *po64 = ref_out64;
        if (inc_in < 0) pin -= (ptrdiff_t)(n - 1) * inc_in;
        if (inc_out < 0) {
            po32 -= (ptrdiff_t)(n - 1) * inc_out;
            po64 -= (ptrdiff_t)(n - 1) * inc_out;
        }
        for (int i = 0; i < n; i++) {
            uint16_t b = pin[(ptrdiff_t)i * inc_in];
            uint32_t u32 = ref_bf16_to_f32_bits(b);
            uint64_t u64 = ref_bf16_to_f64_bits(b);
            memcpy(&po32[(ptrdiff_t)i * inc_out], &u32, sizeof(float));
            memcpy(&po64[(ptrdiff_t)i * inc_out], &u64, sizeof(double));
        }
        if (memcmp(sout32, ref_out32, (size_t)span_out * sizeof(float)) != 0) {
            fprintf(stderr, "STRIDE F32 MISMATCH inc_in=%d inc_out=%d\n", inc_in, inc_out);
            return 1;
        }
        if (memcmp(sout64, ref_out64, (size_t)span_out * sizeof(double)) != 0) {
            fprintf(stderr, "STRIDE F64 MISMATCH inc_in=%d inc_out=%d\n", inc_in, inc_out);
            return 1;
        }

        /* Also verify Fortran interface sbf16tos_ / dbf16tod_ */
        for (int i = 0; i < span_out; i++) {
            memcpy(&sout32[i], &canary32, sizeof(float));
            memcpy(&sout64[i], &canary64, sizeof(double));
        }
        blasint bn = n, bi = inc_in, bo = inc_out;
        sbf16tos_(&bn, sin_buf, &bi, sout32, &bo);
        dbf16tod_(&bn, sin_buf, &bi, sout64, &bo);
        if (memcmp(sout32, ref_out32, (size_t)span_out * sizeof(float)) != 0 ||
            memcmp(sout64, ref_out64, (size_t)span_out * sizeof(double)) != 0) {
            fprintf(stderr, "FORTRAN STRIDE MISMATCH inc_in=%d inc_out=%d\n", inc_in, inc_out);
            return 1;
        }
        free(sin_buf);
        free(sout32);
        free(sout64);
        free(ref_out32);
        free(ref_out64);
    }

    /* 4. Overlapping upper-half in-place widening test (inc_in=1, inc_out=1) */
    {
        int n = 1025;
        float *shared32 = (float *)malloc((size_t)n * sizeof(float));
        double *shared64 = (double *)malloc((size_t)n * sizeof(double));
        bfloat16 *in32 = (bfloat16 *)shared32 + n;
        bfloat16 *in64 = (bfloat16 *)shared64 + 3 * n;
        for (int i = 0; i < n; i++) {
            uint16_t b = (uint16_t)((i * 61) & 0xffffu);
            in32[i] = b;
            in64[i] = b;
        }
        cblas_sbf16tos(n, in32, 1, shared32, 1);
        cblas_dbf16tod(n, in64, 1, shared64, 1);
        for (int i = 0; i < n; i++) {
            uint16_t b = (uint16_t)((i * 61) & 0xffffu);
            if (f32_bits(shared32[i]) != ref_bf16_to_f32_bits(b) ||
                f64_bits(shared64[i]) != ref_bf16_to_f64_bits(b)) {
                fprintf(stderr, "OVERLAP MISMATCH i=%d\n", i);
                return 1;
            }
        }
        free(shared32);
        free(shared64);
    }

    /* 5. Non-positive n no-op check */
    {
        float out32 = 1.25f;
        double out64 = 2.5;
        bfloat16 x = 0x3f80u;
        cblas_sbf16tos(0, &x, 1, &out32, 1);
        cblas_sbf16tos(-5, &x, 1, &out32, 1);
        cblas_dbf16tod(0, &x, 1, &out64, 1);
        cblas_dbf16tod(-5, &x, 1, &out64, 1);
        if (out32 != 1.25f || out64 != 2.5) {
            fprintf(stderr, "N<=0 MUTATION!\n");
            return 1;
        }
    }

    free(all_in);
    free(all_f32);
    free(all_f64);
    printf("VERIFY_ALL: PASS (65536/65536 f32 & f64 exact, 0..129 edges x 8 alignments, 12 stride pairs, overlap, n<=0)\n");
    return 0;
}

static void fill_normal(bfloat16 *buf, size_t n)
{
    uint32_t st = 0x12345678u;
    for (size_t i = 0; i < n; i++) {
        st = st * 1664525u + 1013904223u;
        uint16_t sign = (uint16_t)((st >> 31) << 15);
        uint16_t exp  = (uint16_t)(((st >> 23) % 254u + 1u) << 7);
        uint16_t mant = (uint16_t)((st >> 16) & 0x7fu);
        buf[i] = (bfloat16)(sign | exp | mant);
    }
}

static void fill_mixed(bfloat16 *buf, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        buf[i] = (bfloat16)((i * 40503u + 17u) & 0xffffu);
    }
}

static void run_bench(const char *label)
{
    const int sizes[] = {64, 1024, 16384, 262144, 1048576};
    const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    const int rounds = 31;
    double times[31];

    size_t max_n = 1048576;
    bfloat16 *in_norm = (bfloat16 *)aligned_alloc(64, max_n * 2 * sizeof(bfloat16));
    bfloat16 *in_mix  = (bfloat16 *)aligned_alloc(64, max_n * 2 * sizeof(bfloat16));
    float    *out32   = (float *)aligned_alloc(64, max_n * 2 * sizeof(float));
    double   *out64   = (double *)aligned_alloc(64, max_n * 2 * sizeof(double));
    fill_normal(in_norm, max_n * 2);
    fill_mixed(in_mix, max_n * 2);

    printf("BENCH_START arm=%s\n", label);
    for (int kind = 0; kind < 2; kind++) {
        const char *kname = (kind == 0) ? "normal" : "mixed";
        bfloat16 *src = (kind == 0) ? in_norm : in_mix;
        for (int s = 0; s < nsizes; s++) {
            int n = sizes[s];
            int reps = (n <= 64) ? 20000 : (n <= 1024) ? 4000 : (n <= 16384) ? 400 : (n <= 262144) ? 40 : 12;

            /* sbf16tos contiguous */
            for (int w = 0; w < 5; w++) cblas_sbf16tos(n, src, 1, out32, 1);
            for (int r = 0; r < rounds; r++) {
                double t0 = now_ns();
                for (int k = 0; k < reps; k++) cblas_sbf16tos(n, src, 1, out32, 1);
                times[r] = (now_ns() - t0) / reps;
            }
            qsort(times, (size_t)rounds, sizeof(double), cmp_double);
            printf("  %s sbf16tos inc=1,1 n=%-7d median=%10.1f ns (%6.3f ns/el) sink=%08x\n",
                   kname, n, times[rounds / 2], times[rounds / 2] / n, f32_bits(out32[n - 1]));

            /* dbf16tod contiguous */
            for (int w = 0; w < 5; w++) cblas_dbf16tod(n, src, 1, out64, 1);
            for (int r = 0; r < rounds; r++) {
                double t0 = now_ns();
                for (int k = 0; k < reps; k++) cblas_dbf16tod(n, src, 1, out64, 1);
                times[r] = (now_ns() - t0) / reps;
            }
            qsort(times, (size_t)rounds, sizeof(double), cmp_double);
            printf("  %s dbf16tod inc=1,1 n=%-7d median=%10.1f ns (%6.3f ns/el) sink=%016llx\n",
                   kname, n, times[rounds / 2], times[rounds / 2] / n,
                   (unsigned long long)f64_bits(out64[n - 1]));

            /* strided (inc=2,2) at n=16384 and 262144 */
            if (n == 16384 || n == 262144) {
                for (int w = 0; w < 5; w++) cblas_sbf16tos(n, src, 2, out32, 2);
                for (int r = 0; r < rounds; r++) {
                    double t0 = now_ns();
                    for (int k = 0; k < reps; k++) cblas_sbf16tos(n, src, 2, out32, 2);
                    times[r] = (now_ns() - t0) / reps;
                }
                qsort(times, (size_t)rounds, sizeof(double), cmp_double);
                printf("  %s sbf16tos inc=2,2 n=%-7d median=%10.1f ns (%6.3f ns/el) sink=%08x\n",
                       kname, n, times[rounds / 2], times[rounds / 2] / n, f32_bits(out32[2 * (n - 1)]));

                for (int w = 0; w < 5; w++) cblas_dbf16tod(n, src, 2, out64, 2);
                for (int r = 0; r < rounds; r++) {
                    double t0 = now_ns();
                    for (int k = 0; k < reps; k++) cblas_dbf16tod(n, src, 2, out64, 2);
                    times[r] = (now_ns() - t0) / reps;
                }
                qsort(times, (size_t)rounds, sizeof(double), cmp_double);
                printf("  %s dbf16tod inc=2,2 n=%-7d median=%10.1f ns (%6.3f ns/el) sink=%016llx\n",
                       kname, n, times[rounds / 2], times[rounds / 2] / n,
                       (unsigned long long)f64_bits(out64[2 * (n - 1)]));
            }
        }
    }
    free(in_norm);
    free(in_mix);
    free(out32);
    free(out64);
}

int main(int argc, char **argv)
{
    const char *dump_prefix = NULL;
    const char *cmp_prefix = NULL;
    const char *bench_label = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_prefix = argv[++i];
        } else if (strcmp(argv[i], "--compare") == 0 && i + 1 < argc) {
            cmp_prefix = argv[++i];
        } else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) {
            bench_label = argv[++i];
        }
    }
    if (verify_all(dump_prefix, cmp_prefix) != 0) return 1;
    if (bench_label) run_bench(bench_label);
    return 0;
}
