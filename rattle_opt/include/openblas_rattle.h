/* SPDX-License-Identifier: BSD-3-Clause */
#ifndef OPENBLAS_RATTLE_H
#define OPENBLAS_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Preconditions for contiguous conversions:
 * - src_ptr != NULL, dst_ptr != NULL, non-aliasing
 * - n <= src_len, n <= dst_len
 * Output dst_ptr holds exact IEEE-754 binary32 bit-patterns (uint32_t)
 * or IEEE-754 binary64 values (double).
 */
void openblas_rattle_sbf16tos_base(
    size_t n,
    const uint16_t *src_ptr, size_t src_len,
    uint32_t *dst_ptr, size_t dst_len);

void openblas_rattle_sbf16tos_opt(
    size_t n,
    const uint16_t *src_ptr, size_t src_len,
    uint32_t *dst_ptr, size_t dst_len);

/*
 * Preconditions for strided conversions:
 * - src_ptr != NULL, dst_ptr != NULL, non-aliasing
 * - inc_in >= 1, inc_out >= 1
 * - n * inc_in <= src_len, n * inc_out <= dst_len
 */
void openblas_rattle_sbf16tos_strided_base(
    size_t n,
    const uint16_t *src_ptr, size_t src_len,
    size_t inc_in,
    uint32_t *dst_ptr, size_t dst_len,
    size_t inc_out);

void openblas_rattle_sbf16tos_strided_opt(
    size_t n,
    const uint16_t *src_ptr, size_t src_len,
    size_t inc_in,
    uint32_t *dst_ptr, size_t dst_len,
    size_t inc_out);

void openblas_rattle_dbf16tod_base(
    size_t n,
    const uint16_t *src_ptr, size_t src_len,
    uint64_t *dst_ptr, size_t dst_len);

void openblas_rattle_dbf16tod_opt(
    size_t n,
    const uint16_t *src_ptr, size_t src_len,
    uint64_t *dst_ptr, size_t dst_len);

#ifdef __cplusplus
}
#endif

#endif /* OPENBLAS_RATTLE_H */
