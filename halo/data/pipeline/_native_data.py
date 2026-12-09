"""Runtime-compiled C99 kernels for parallel Parquet decoding, ByteLevel-BPE tokenization, and BFD packing.

Compiled on demand in an isolated temporary directory (removed immediately after ``dlopen`` so no files persist on
disk or touch the repository or Python environment). Every caller falls back cleanly to Python/PyArrow if no C
compiler is available.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from halo.env import env_flag, env_str
from halo.log import info_logger

logger = info_logger(__name__)

# Pre-tokenizer regex family IDs shared with the C99 scanner.
PATTERN_MISTRAL = 0  # Mistral Small 4, Nemotron 3.5
PATTERN_O200K = 1  # GPT-OSS, Inkling 2
PATTERN_QWEN3 = 2  # Qwen3

# Character classes used by the C99 pre-tokenizer scanner.
CLS_FALLBACK = 0
CLS_LOWER = 1
CLS_UPPER = 2
CLS_DIGIT = 3
CLS_NL = 4
CLS_SPACE = 5
CLS_OTHER_WS = 6
CLS_PUNCT = 7

_C_SOURCE = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

/* =========================================================================
 * 1. Fast Parallel Content Hashing (16 deterministic stripes -> 128-bit)
 * ========================================================================= */

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t hash_bytes_chunk(const uint8_t *p, size_t len, uint64_t seed) {
    uint64_t h = seed ^ (len * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;
    while (i + 32 <= len) {
        uint64_t a, b, c, d;
        memcpy(&a, p + i, 8);
        memcpy(&b, p + i + 8, 8);
        memcpy(&c, p + i + 16, 8);
        memcpy(&d, p + i + 24, 8);
        h ^= a * 0x9e3779b185ebca87ULL;
        h = (h << 27) | (h >> 37);
        h = h * 0x9e3779b185ebca87ULL + b;
        h ^= c * 0xc2b2ae3d27d4eb4fULL;
        h = (h << 31) | (h >> 33);
        h = h * 0x165667b19e3779f9ULL + d;
        i += 32;
    }
    while (i + 8 <= len) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h ^= w * 0x9e3779b185ebca87ULL;
        h = ((h << 27) | (h >> 37)) * 0x9e3779b185ebca87ULL;
        i += 8;
    }
    while (i < len) {
        h ^= (uint64_t)p[i++] * 0x9e3779b185ebca87ULL;
        h = ((h << 11) | (h >> 53)) * 0x165667b19e3779f9ULL;
    }
    return mix64(h);
}

typedef struct {
    const uint8_t *data;
    size_t len;
    uint64_t *stripe_hashes;
    int next_stripe;
} HashCtx;

static void *hash_worker(void *arg) {
    HashCtx *ctx = (HashCtx *)arg;
    for (;;) {
        int s = __atomic_fetch_add(&ctx->next_stripe, 1, __ATOMIC_RELAXED);
        if (s >= 16) break;
        size_t start = (ctx->len * (size_t)s) / 16;
        size_t end = (ctx->len * (size_t)(s + 1)) / 16;
        ctx->stripe_hashes[s] = hash_bytes_chunk(ctx->data + start, end - start, 0x517cc1b727220a95ULL ^ (uint64_t)s);
    }
    return NULL;
}

void halo_hash_bytes_parallel(const uint8_t *data, size_t len, int num_threads, uint64_t out_hash[2]) {
    uint64_t stripes[16];
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 16) num_threads = 16;
    if (len < (1 << 20) || num_threads == 1) {
        for (int s = 0; s < 16; s++) {
            size_t start = (len * (size_t)s) / 16;
            size_t end = (len * (size_t)(s + 1)) / 16;
            stripes[s] = hash_bytes_chunk(data + start, end - start, 0x517cc1b727220a95ULL ^ (uint64_t)s);
        }
    } else {
        HashCtx ctx = {data, len, stripes, 0};
        pthread_t threads[16];
        for (int t = 1; t < num_threads; t++) {
            pthread_create(&threads[t], NULL, hash_worker, &ctx);
        }
        hash_worker(&ctx);
        for (int t = 1; t < num_threads; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    uint64_t h0 = mix64((uint64_t)len ^ 0x243f6a8885a308d3ULL);
    uint64_t h1 = mix64((uint64_t)len ^ 0x13198a2e03707344ULL);
    for (int s = 0; s < 16; s++) {
        h0 = mix64(h0 ^ (stripes[s] + 0x9e3779b97f4a7c15ULL * (uint64_t)(s + 1)));
        h1 = mix64(h1 ^ ((stripes[s] << 13) | (stripes[s] >> 51)) ^ (uint64_t)s);
    }
    out_hash[0] = h0;
    out_hash[1] = h1;
}

/* =========================================================================
 * 2. Parallel Snappy + PLAIN / RLE_DICTIONARY Parquet BYTE_ARRAY Reader
 * ========================================================================= */

static int snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    const uint8_t *s = src;
    const uint8_t *s_end = src + src_len;
    size_t ulen = 0;
    unsigned shift = 0;
    for (;;) {
        if (s >= s_end || shift > 35) return -1;
        uint8_t b = *s++;
        ulen |= (size_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) break;
        shift += 7;
    }
    if (ulen > dst_cap) return -1;
    uint8_t *d = dst;
    uint8_t *d_end = dst + ulen;

    while (s < s_end) {
        uint8_t tag = *s++;
        uint8_t type = tag & 3u;
        if (type == 0) {
            size_t len = (size_t)(tag >> 2);
            if (len < 60) {
                len += 1;
            } else {
                size_t nb = len - 59;
                if ((size_t)(s_end - s) < nb) return -1;
                len = 0;
                for (size_t k = 0; k < nb; k++) {
                    len |= (size_t)s[k] << (k * 8);
                }
                s += nb;
                len += 1;
            }
            if ((size_t)(s_end - s) < len || (size_t)(d_end - d) < len) return -1;
            memcpy(d, s, len);
            s += len;
            d += len;
        } else {
            size_t copy_len, offset;
            if (type == 1) {
                if (s >= s_end) return -1;
                copy_len = (size_t)((tag >> 2) & 7u) + 4;
                offset = ((size_t)(tag & 0xE0u) << 3) | (size_t)(*s++);
            } else if (type == 2) {
                if ((size_t)(s_end - s) < 2) return -1;
                copy_len = (size_t)(tag >> 2) + 1;
                offset = (size_t)s[0] | ((size_t)s[1] << 8);
                s += 2;
            } else {
                if ((size_t)(s_end - s) < 4) return -1;
                copy_len = (size_t)(tag >> 2) + 1;
                offset = (size_t)s[0] | ((size_t)s[1] << 8) | ((size_t)s[2] << 16) | ((size_t)s[3] << 24);
                s += 4;
            }
            if (offset == 0 || offset > (size_t)(d - dst) || (size_t)(d_end - d) < copy_len) return -1;
            if (offset >= copy_len) {
                memcpy(d, d - offset, copy_len);
                d += copy_len;
            } else if (offset >= 8) {
                const uint8_t *cp = d - offset;
                size_t rem = copy_len;
                while (rem >= 8) {
                    memcpy(d, cp, 8);
                    d += 8;
                    cp += 8;
                    rem -= 8;
                }
                while (rem--) {
                    *d++ = *cp++;
                }
            } else {
                const uint8_t *cp = d - offset;
                for (size_t k = 0; k < copy_len; k++) {
                    d[k] = cp[k];
                }
                d += copy_len;
            }
        }
    }
    if (d != d_end) return -1;
    *out_len = ulen;
    return 0;
}

/* Fast UTF-8 validation (8-byte ASCII fast-path). */
static int validate_utf8(const uint8_t *p, size_t len) {
    size_t i = 0;
    while (i < len) {
        while (i + 8 <= len) {
            uint64_t w;
            memcpy(&w, p + i, 8);
            if (w & 0x8080808080808080ULL) break;
            i += 8;
        }
        if (i >= len) break;
        uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1 >= len) return 0;
            uint8_t b1 = p[i + 1];
            if ((b1 & 0xC0u) != 0x80u || b0 < 0xC2u) return 0;
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = p[i + 1], b2 = p[i + 2];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return 0;
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = p[i + 1], b2 = p[i + 2], b3 = p[i + 3];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                          ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return 0;
            i += 4;
        } else {
            return 0;
        }
    }
    return 1;
}

static inline int read_uvarint(const uint8_t **pp, const uint8_t *end, uint64_t *out) {
    const uint8_t *p = *pp;
    uint64_t res = 0;
    unsigned shift = 0;
    for (;;) {
        if (p >= end || shift > 63) return -1;
        uint8_t b = *p++;
        res |= (uint64_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) {
            *pp = p;
            *out = res;
            return 0;
        }
        shift += 7;
    }
}

static inline int64_t zigzag_i64(uint64_t n) {
    return (int64_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

static int skip_thrift_struct(const uint8_t **pp, const uint8_t *end, int depth);

static int skip_thrift_val(const uint8_t **pp, const uint8_t *end, uint8_t ftype, int depth) {
    if (depth > 16) return -1;
    uint64_t v;
    switch (ftype) {
        case 1: case 2: return 0; /* bool */
        case 3: if (*pp >= end) return -1; (*pp)++; return 0; /* byte */
        case 4: case 5: case 6: return read_uvarint(pp, end, &v);
        case 7: if ((size_t)(end - *pp) < 8) return -1; *pp += 8; return 0;
        case 8:
            if (read_uvarint(pp, end, &v) != 0) return -1;
            if ((size_t)(end - *pp) < v) return -1;
            *pp += v;
            return 0;
        case 9: case 10: {
            if (*pp >= end) return -1;
            uint8_t b = *(*pp)++;
            uint64_t sz = (b >> 4) & 0x0Fu;
            uint8_t et = b & 0x0Fu;
            if (sz == 15 && read_uvarint(pp, end, &sz) != 0) return -1;
            for (uint64_t i = 0; i < sz; i++) {
                if (skip_thrift_val(pp, end, et, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case 11: {
            uint64_t sz;
            if (read_uvarint(pp, end, &sz) != 0) return -1;
            if (sz == 0) return 0;
            if (*pp >= end) return -1;
            uint8_t kv = *(*pp)++;
            uint8_t kt = (kv >> 4) & 0x0Fu, vt = kv & 0x0Fu;
            for (uint64_t i = 0; i < sz; i++) {
                if (skip_thrift_val(pp, end, kt, depth + 1) != 0) return -1;
                if (skip_thrift_val(pp, end, vt, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case 12:
            return skip_thrift_struct(pp, end, depth + 1);
        default:
            return -1;
    }
}

static int skip_thrift_struct(const uint8_t **pp, const uint8_t *end, int depth) {
    if (depth > 16) return -1;
    for (;;) {
        if (*pp >= end) return -1;
        uint8_t b = *(*pp)++;
        if (b == 0) return 0;
        uint8_t delta = (b >> 4) & 0x0Fu;
        uint8_t ftype = b & 0x0Fu;
        if (delta == 0) {
            uint64_t v;
            if (read_uvarint(pp, end, &v) != 0) return -1;
        }
        if (skip_thrift_val(pp, end, ftype, depth + 1) != 0) return -1;
    }
}

typedef struct {
    int page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    int32_t rep_encoding;
} ParquetPageHdr;

static int parse_sub_header(const uint8_t **pp, const uint8_t *end, ParquetPageHdr *h, int is_dict) {
    int fid = 0;
    for (;;) {
        if (*pp >= end) return -1;
        uint8_t b = *(*pp)++;
        if (b == 0) return 0;
        uint8_t delta = (b >> 4) & 0x0Fu;
        uint8_t ftype = b & 0x0Fu;
        if (delta == 0) {
            uint64_t v;
            if (read_uvarint(pp, end, &v) != 0) return -1;
            fid = (int)zigzag_i64(v);
        } else {
            fid += delta;
        }
        if (ftype == 5 && (fid == 1 || fid == 2 || (!is_dict && (fid == 3 || fid == 4)))) {
            uint64_t v;
            if (read_uvarint(pp, end, &v) != 0) return -1;
            int32_t val = (int32_t)zigzag_i64(v);
            if (fid == 1) h->num_values = val;
            else if (fid == 2) h->encoding = val;
            else if (fid == 3) h->def_encoding = val;
            else if (fid == 4) h->rep_encoding = val;
        } else {
            if (skip_thrift_val(pp, end, ftype, 1) != 0) return -1;
        }
    }
}

static int parse_page_header(const uint8_t **pp, const uint8_t *end, ParquetPageHdr *h) {
    memset(h, 0, sizeof(*h));
    h->page_type = -1;
    h->encoding = -1;
    h->def_encoding = -1;
    int fid = 0;
    for (;;) {
        if (*pp >= end) return -1;
        uint8_t b = *(*pp)++;
        if (b == 0) return 0;
        uint8_t delta = (b >> 4) & 0x0Fu;
        uint8_t ftype = b & 0x0Fu;
        if (delta == 0) {
            uint64_t v;
            if (read_uvarint(pp, end, &v) != 0) return -1;
            fid = (int)zigzag_i64(v);
        } else {
            fid += delta;
        }
        if (ftype == 5 && (fid == 1 || fid == 2 || fid == 3)) {
            uint64_t v;
            if (read_uvarint(pp, end, &v) != 0) return -1;
            int32_t val = (int32_t)zigzag_i64(v);
            if (fid == 1) h->page_type = val;
            else if (fid == 2) h->uncomp_size = val;
            else if (fid == 3) h->comp_size = val;
        } else if (ftype == 12 && fid == 5) {
            if (parse_sub_header(pp, end, h, 0) != 0) return -1;
        } else if (ftype == 12 && fid == 7) {
            if (parse_sub_header(pp, end, h, 1) != 0) return -1;
        } else {
            if (skip_thrift_val(pp, end, ftype, 1) != 0) return -1;
        }
    }
}

/* Verify all n_vals RLE/bit-packed hybrid bit_width=1 definition levels equal 1. */
static int verify_all_def_ones(const uint8_t *p, size_t byte_len, int32_t n_vals) {
    const uint8_t *end = p + byte_len;
    int32_t decoded = 0;
    while (decoded < n_vals) {
        uint64_t hdr;
        if (read_uvarint(&p, end, &hdr) != 0) return -1;
        if ((hdr & 1u) == 0) {
            uint64_t count = hdr >> 1;
            if (p >= end) return -1;
            uint8_t val = *p++;
            if (val != 1) return -2; /* null present */
            if (count > (uint64_t)(n_vals - decoded)) count = (uint64_t)(n_vals - decoded);
            decoded += (int32_t)count;
        } else {
            uint64_t groups = hdr >> 1;
            uint64_t need_bytes = groups; /* bit_width=1 -> 1 byte per 8 values */
            if ((uint64_t)(end - p) < need_bytes) return -1;
            for (uint64_t g = 0; g < groups && decoded < n_vals; g++) {
                uint8_t bits = p[g];
                int32_t rem = n_vals - decoded;
                if (rem >= 8) {
                    if (bits != 0xFFu) return -2;
                    decoded += 8;
                } else {
                    uint8_t mask = (uint8_t)((1u << rem) - 1u);
                    if ((bits & mask) != mask) return -2;
                    decoded += rem;
                }
            }
            p += need_bytes;
        }
    }
    return 0;
}

/* Decode RLE/bit-packed hybrid indices (arbitrary bit_width 0..32). */
static int decode_rle_u32(const uint8_t *p, const uint8_t *end, int bit_width, int32_t n_vals, uint32_t *out) {
    if (bit_width == 0) {
        memset(out, 0, (size_t)n_vals * sizeof(uint32_t));
        return 0;
    }
    if (bit_width > 32) return -1;
    int byte_width = (bit_width + 7) >> 3;
    uint32_t mask = (bit_width == 32) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
    int32_t decoded = 0;
    while (decoded < n_vals) {
        uint64_t hdr;
        if (read_uvarint(&p, end, &hdr) != 0) return -1;
        if ((hdr & 1u) == 0) {
            uint64_t count = hdr >> 1;
            if ((end - p) < byte_width) return -1;
            uint32_t val = 0;
            for (int k = 0; k < byte_width; k++) val |= (uint32_t)p[k] << (k * 8);
            p += byte_width;
            val &= mask;
            if (count > (uint64_t)(n_vals - decoded)) count = (uint64_t)(n_vals - decoded);
            for (uint64_t i = 0; i < count; i++) out[decoded++] = val;
        } else {
            uint64_t groups = hdr >> 1;
            uint64_t total_bytes = groups * (uint64_t)bit_width;
            if ((uint64_t)(end - p) < total_bytes) return -1;
            uint64_t bitbuf = 0;
            int bits_in_buf = 0;
            const uint8_t *bp = p;
            const uint8_t *bp_end = p + total_bytes;
            uint64_t run_vals = groups * 8;
            if (run_vals > (uint64_t)(n_vals - decoded)) run_vals = (uint64_t)(n_vals - decoded);
            for (uint64_t i = 0; i < run_vals; i++) {
                while (bits_in_buf < bit_width && bp < bp_end) {
                    bitbuf |= (uint64_t)(*bp++) << bits_in_buf;
                    bits_in_buf += 8;
                }
                if (bits_in_buf < bit_width) return -1;
                out[decoded++] = (uint32_t)(bitbuf & mask);
                bitbuf >>= bit_width;
                bits_in_buf -= bit_width;
            }
            p += total_bytes;
        }
    }
    return 0;
}

typedef struct {
    const uint8_t *comp_ptr;
    int32_t comp_size;
    int32_t uncomp_size;
    int32_t num_values;
    int32_t codec; /* 0=UNCOMPRESSED, 1=SNAPPY */
    uint8_t *raw_buf;
    uint32_t *offs;
    uint32_t *lens;
} ParquetDict;

typedef struct {
    const uint8_t *comp_ptr;
    int32_t comp_size;
    int32_t uncomp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t codec;
    int32_t dict_idx; /* -1 if none */
    int64_t row_start;
    uint8_t *out_bytes;
    int64_t out_nbytes;
    int64_t dest_byte_off;
} ParquetDataPage;

typedef struct {
    int64_t total_rows;
    int64_t total_bytes;
    int32_t max_def_level;
    int32_t check_utf8;
    int32_t n_dicts;
    int32_t n_pages;
    ParquetDict *dicts;
    ParquetDataPage *pages;
    uint32_t *row_lens;
    int32_t next_job;
    int32_t error_code;
} ParquetColHandle;

static void free_parquet_col_handle(ParquetColHandle *h) {
    if (!h) return;
    if (h->dicts) {
        for (int i = 0; i < h->n_dicts; i++) {
            free(h->dicts[i].raw_buf);
            free(h->dicts[i].offs);
            free(h->dicts[i].lens);
        }
        free(h->dicts);
    }
    if (h->pages) {
        for (int i = 0; i < h->n_pages; i++) {
            free(h->pages[i].out_bytes);
        }
        free(h->pages);
    }
    free(h->row_lens);
    free(h);
}

static int decode_dict_page(ParquetDict *d, int check_utf8) {
    uint8_t *buf = (uint8_t *)malloc((size_t)d->uncomp_size + 1);
    if (!buf) return -1;
    if (d->codec == 1) {
        size_t ulen = 0;
        if (snappy_decompress(d->comp_ptr, (size_t)d->comp_size, buf, (size_t)d->uncomp_size, &ulen) != 0 ||
            (int32_t)ulen != d->uncomp_size) {
            free(buf);
            return -1;
        }
    } else {
        if (d->comp_size != d->uncomp_size) { free(buf); return -1; }
        memcpy(buf, d->comp_ptr, (size_t)d->uncomp_size);
    }
    uint32_t *offs = (uint32_t *)malloc((size_t)d->num_values * sizeof(uint32_t));
    uint32_t *lens = (uint32_t *)malloc((size_t)d->num_values * sizeof(uint32_t));
    if (!offs || !lens) { free(buf); free(offs); free(lens); return -1; }
    size_t pos = 0;
    for (int32_t i = 0; i < d->num_values; i++) {
        if (pos + 4 > (size_t)d->uncomp_size) { free(buf); free(offs); free(lens); return -1; }
        uint32_t slen;
        memcpy(&slen, buf + pos, 4);
        pos += 4;
        if (pos + slen > (size_t)d->uncomp_size) { free(buf); free(offs); free(lens); return -1; }
        if (check_utf8 && !validate_utf8(buf + pos, slen)) { free(buf); free(offs); free(lens); return -1; }
        offs[i] = (uint32_t)pos;
        lens[i] = slen;
        pos += slen;
    }
    d->raw_buf = buf;
    d->offs = offs;
    d->lens = lens;
    return 0;
}

static void *parquet_decode_worker(void *arg) {
    ParquetColHandle *h = (ParquetColHandle *)arg;
    for (;;) {
        if (__atomic_load_n(&h->error_code, __ATOMIC_RELAXED) != 0) break;
        int idx = __atomic_fetch_add(&h->next_job, 1, __ATOMIC_RELAXED);
        if (idx >= h->n_pages) break;
        ParquetDataPage *pg = &h->pages[idx];
        uint8_t *buf = (uint8_t *)malloc((size_t)pg->uncomp_size + 1);
        if (!buf) { __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED); break; }
        if (pg->codec == 1) {
            size_t ulen = 0;
            if (snappy_decompress(pg->comp_ptr, (size_t)pg->comp_size, buf, (size_t)pg->uncomp_size, &ulen) != 0 ||
                (int32_t)ulen != pg->uncomp_size) {
                free(buf);
                __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
                break;
            }
        } else {
            if (pg->comp_size != pg->uncomp_size) {
                free(buf);
                __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
                break;
            }
            memcpy(buf, pg->comp_ptr, (size_t)pg->uncomp_size);
        }

        const uint8_t *p = buf;
        const uint8_t *end = buf + pg->uncomp_size;
        if (h->max_def_level == 1) {
            if ((size_t)(end - p) < 4) { free(buf); __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED); break; }
            uint32_t def_bytes;
            memcpy(&def_bytes, p, 4);
            p += 4;
            if ((size_t)(end - p) < def_bytes) { free(buf); __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED); break; }
            int rc = verify_all_def_ones(p, def_bytes, pg->num_values);
            if (rc != 0) { free(buf); __atomic_store_n(&h->error_code, rc, __ATOMIC_RELAXED); break; }
            p += def_bytes;
        }

        uint32_t *rlens = h->row_lens + pg->row_start;
        if (pg->encoding == 0) {
            /* PLAIN: compact string bytes in-place into buf[0..total_bytes) */
            uint8_t *dst = buf;
            int64_t total_b = 0;
            int ok = 1;
            for (int32_t i = 0; i < pg->num_values; i++) {
                if ((size_t)(end - p) < 4) { ok = 0; break; }
                uint32_t slen;
                memcpy(&slen, p, 4);
                p += 4;
                if ((size_t)(end - p) < slen) { ok = 0; break; }
                if (h->check_utf8 && !validate_utf8(p, slen)) { ok = 0; break; }
                if (dst != p) memmove(dst, p, slen);
                dst += slen;
                p += slen;
                rlens[i] = slen;
                total_b += slen;
            }
            if (!ok || p != end) {
                free(buf);
                __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
                break;
            }
            pg->out_bytes = buf;
            pg->out_nbytes = total_b;
        } else if (pg->encoding == 8 || pg->encoding == 2) {
            /* RLE_DICTIONARY / PLAIN_DICTIONARY */
            if (pg->dict_idx < 0 || p >= end) { free(buf); __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED); break; }
            int bw = (int)(*p++);
            ParquetDict *d = &h->dicts[pg->dict_idx];
            uint32_t *idxs = (uint32_t *)malloc((size_t)pg->num_values * sizeof(uint32_t));
            if (!idxs || decode_rle_u32(p, end, bw, pg->num_values, idxs) != 0) {
                free(idxs); free(buf);
                __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
                break;
            }
            int64_t total_b = 0;
            int ok = 1;
            for (int32_t i = 0; i < pg->num_values; i++) {
                if (idxs[i] >= (uint32_t)d->num_values) { ok = 0; break; }
                uint32_t slen = d->lens[idxs[i]];
                rlens[i] = slen;
                total_b += slen;
            }
            if (!ok) {
                free(idxs); free(buf);
                __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
                break;
            }
            uint8_t *out = (uint8_t *)malloc((size_t)total_b + 1);
            if (!out) {
                free(idxs); free(buf);
                __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
                break;
            }
            uint8_t *dst = out;
            for (int32_t i = 0; i < pg->num_values; i++) {
                uint32_t slen = d->lens[idxs[i]];
                memcpy(dst, d->raw_buf + d->offs[idxs[i]], slen);
                dst += slen;
            }
            free(idxs);
            free(buf);
            pg->out_bytes = out;
            pg->out_nbytes = total_b;
        } else {
            free(buf);
            __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
            break;
        }
    }
    return NULL;
}

void *halo_parquet_col_prepare(
    const uint8_t *file_ptr,
    size_t file_size,
    const int64_t *chunk_starts,
    const int64_t *chunk_sizes,
    const int32_t *chunk_codecs,
    int32_t num_chunks,
    int64_t expected_rows,
    int32_t max_def_level,
    int32_t check_utf8,
    int32_t num_threads,
    int64_t *out_total_bytes
) {
    if (max_def_level < 0 || max_def_level > 1 || expected_rows < 0) return NULL;
    ParquetColHandle *h = (ParquetColHandle *)calloc(1, sizeof(ParquetColHandle));
    if (!h) return NULL;
    h->max_def_level = max_def_level;
    h->check_utf8 = check_utf8;

    int32_t pages_cap = 128;
    int32_t dicts_cap = num_chunks > 0 ? num_chunks : 1;
    h->pages = (ParquetDataPage *)calloc((size_t)pages_cap, sizeof(ParquetDataPage));
    h->dicts = (ParquetDict *)calloc((size_t)dicts_cap, sizeof(ParquetDict));
    if (!h->pages || !h->dicts) { free_parquet_col_handle(h); return NULL; }

    int64_t row_cursor = 0;
    for (int32_t c = 0; c < num_chunks; c++) {
        int64_t cs = chunk_starts[c];
        int64_t csz = chunk_sizes[c];
        int32_t codec = chunk_codecs[c];
        if (cs < 0 || csz < 0 || (size_t)(cs + csz) > file_size || (codec != 0 && codec != 1)) {
            free_parquet_col_handle(h);
            return NULL;
        }
        const uint8_t *p = file_ptr + cs;
        const uint8_t *end = p + csz;
        int32_t cur_dict = -1;
        while (p < end) {
            ParquetPageHdr hdr;
            if (parse_page_header(&p, end, &hdr) != 0) { free_parquet_col_handle(h); return NULL; }
            if (hdr.comp_size < 0 || hdr.uncomp_size < 0 || (end - p) < hdr.comp_size) {
                free_parquet_col_handle(h);
                return NULL;
            }
            if (hdr.page_type == 2) {
                /* DICTIONARY_PAGE */
                if (hdr.encoding != 0 && hdr.encoding != 2) { free_parquet_col_handle(h); return NULL; }
                if (h->n_dicts == dicts_cap) {
                    dicts_cap *= 2;
                    ParquetDict *nd = (ParquetDict *)realloc(h->dicts, (size_t)dicts_cap * sizeof(ParquetDict));
                    if (!nd) { free_parquet_col_handle(h); return NULL; }
                    h->dicts = nd;
                }
                cur_dict = h->n_dicts++;
                ParquetDict *d = &h->dicts[cur_dict];
                memset(d, 0, sizeof(*d));
                d->comp_ptr = p;
                d->comp_size = hdr.comp_size;
                d->uncomp_size = hdr.uncomp_size;
                d->num_values = hdr.num_values;
                d->codec = codec;
            } else if (hdr.page_type == 0) {
                /* DATA_PAGE V1 */
                if (hdr.encoding != 0 && hdr.encoding != 8 && hdr.encoding != 2) {
                    free_parquet_col_handle(h);
                    return NULL;
                }
                if (max_def_level == 1 && hdr.def_encoding != 3) {
                    free_parquet_col_handle(h);
                    return NULL;
                }
                if (h->n_pages == pages_cap) {
                    pages_cap *= 2;
                    ParquetDataPage *np = (ParquetDataPage *)realloc(h->pages, (size_t)pages_cap * sizeof(ParquetDataPage));
                    if (!np) { free_parquet_col_handle(h); return NULL; }
                    h->pages = np;
                }
                ParquetDataPage *pg = &h->pages[h->n_pages++];
                memset(pg, 0, sizeof(*pg));
                pg->comp_ptr = p;
                pg->comp_size = hdr.comp_size;
                pg->uncomp_size = hdr.uncomp_size;
                pg->num_values = hdr.num_values;
                pg->encoding = hdr.encoding;
                pg->codec = codec;
                pg->dict_idx = cur_dict;
                pg->row_start = row_cursor;
                row_cursor += hdr.num_values;
            } else {
                free_parquet_col_handle(h);
                return NULL;
            }
            p += hdr.comp_size;
        }
    }
    if (row_cursor != expected_rows) { free_parquet_col_handle(h); return NULL; }
    h->total_rows = row_cursor;
    h->row_lens = (uint32_t *)malloc((size_t)(expected_rows > 0 ? expected_rows : 1) * sizeof(uint32_t));
    if (!h->row_lens) { free_parquet_col_handle(h); return NULL; }

    /* Decode dictionaries first (typically 0 or 1 tiny dict page per column). */
    for (int i = 0; i < h->n_dicts; i++) {
        if (decode_dict_page(&h->dicts[i], check_utf8) != 0) {
            free_parquet_col_handle(h);
            return NULL;
        }
    }

    /* Decode all data pages in parallel. */
    if (num_threads < 1) num_threads = 1;
    if (num_threads > h->n_pages) num_threads = h->n_pages > 0 ? h->n_pages : 1;
    if (num_threads > 64) num_threads = 64;
    if (num_threads == 1) {
        parquet_decode_worker(h);
    } else {
        pthread_t threads[64];
        for (int t = 1; t < num_threads; t++) {
            pthread_create(&threads[t], NULL, parquet_decode_worker, h);
        }
        parquet_decode_worker(h);
        for (int t = 1; t < num_threads; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    if (h->error_code != 0) { free_parquet_col_handle(h); return NULL; }

    int64_t total_b = 0;
    for (int i = 0; i < h->n_pages; i++) {
        h->pages[i].dest_byte_off = total_b;
        total_b += h->pages[i].out_nbytes;
    }
    h->total_bytes = total_b;
    *out_total_bytes = total_b;
    return h;
}

typedef struct {
    ParquetColHandle *h;
    void *offsets_dst;
    uint8_t *data_dst;
    int offsets_is_i64;
    int32_t next_job;
} ParquetMatCtx;

static void *parquet_mat_worker(void *arg) {
    ParquetMatCtx *ctx = (ParquetMatCtx *)arg;
    ParquetColHandle *h = ctx->h;
    for (;;) {
        int idx = __atomic_fetch_add(&ctx->next_job, 1, __ATOMIC_RELAXED);
        if (idx >= h->n_pages) break;
        ParquetDataPage *pg = &h->pages[idx];
        if (pg->out_nbytes > 0) {
            memcpy(ctx->data_dst + pg->dest_byte_off, pg->out_bytes, (size_t)pg->out_nbytes);
        }
        int64_t cur = pg->dest_byte_off;
        int64_t rs = pg->row_start;
        uint32_t *rlens = h->row_lens + rs;
        if (ctx->offsets_is_i64) {
            int64_t *offs = (int64_t *)ctx->offsets_dst + rs;
            for (int32_t i = 0; i < pg->num_values; i++) {
                offs[i] = cur;
                cur += rlens[i];
            }
        } else {
            int32_t *offs = (int32_t *)ctx->offsets_dst + rs;
            for (int32_t i = 0; i < pg->num_values; i++) {
                offs[i] = (int32_t)cur;
                cur += rlens[i];
            }
        }
    }
    return NULL;
}

void halo_parquet_col_materialize(
    void *handle,
    void *offsets_dst,
    uint8_t *data_dst,
    int32_t offsets_is_i64,
    int32_t num_threads
) {
    ParquetColHandle *h = (ParquetColHandle *)handle;
    if (!h) return;
    if (offsets_dst && data_dst) {
        if (offsets_is_i64) {
            ((int64_t *)offsets_dst)[h->total_rows] = h->total_bytes;
        } else {
            ((int32_t *)offsets_dst)[h->total_rows] = (int32_t)h->total_bytes;
        }
        if (num_threads < 1) num_threads = 1;
        if (num_threads > h->n_pages) num_threads = h->n_pages > 0 ? h->n_pages : 1;
        if (num_threads > 64) num_threads = 64;
        ParquetMatCtx ctx = {h, offsets_dst, data_dst, offsets_is_i64, 0};
        if (num_threads == 1) {
            parquet_mat_worker(&ctx);
        } else {
            pthread_t threads[64];
            for (int t = 1; t < num_threads; t++) {
                pthread_create(&threads[t], NULL, parquet_mat_worker, &ctx);
            }
            parquet_mat_worker(&ctx);
            for (int t = 1; t < num_threads; t++) {
                pthread_join(threads[t], NULL);
            }
        }
    }
    free_parquet_col_handle(h);
}

/* =========================================================================
 * 3. L3-Resident Flat-Hash ByteLevel BPE Tokenizer Engine (16-Thread C99)
 * ========================================================================= */

#define CLS_FALLBACK 0
#define CLS_LOWER    1
#define CLS_UPPER    2
#define CLS_DIGIT    3
#define CLS_NL       4
#define CLS_SPACE    5
#define CLS_OTHER_WS 6
#define CLS_PUNCT    7

#define PAT_MISTRAL  0
#define PAT_O200K    1
#define PAT_QWEN3    2

static inline uint64_t hash_piece(const uint8_t *p, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0x100000001b3ULL;
        i += 8;
    }
    if (i + 4 <= len) {
        uint32_t w;
        memcpy(&w, p + i, 4);
        h ^= w;
        h *= 0x100000001b3ULL;
        i += 4;
    }
    while (i < len) {
        h ^= p[i++];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h ? h : 1ULL;
}

typedef struct {
    uint64_t h;
    uint32_t off;
    uint16_t len;
    int32_t id;
} VocabSlot;

typedef struct {
    uint64_t key; /* ((u64)left << 32) | right, UINT64_MAX = empty */
    uint32_t rank;
    int32_t merged_id;
} MergeSlot;

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t next;
} AddedTokEntry;

typedef struct {
    int ignore_merges;
    int pattern_id;
    int enable_bmp;
    uint8_t ascii_cls[128];
    uint8_t bmp_cls[65536];
    int32_t byte_to_id[256];

    uint8_t *vocab_blob;
    size_t vocab_blob_len;
    VocabSlot *vocab_ht;
    uint32_t vocab_mask;

    MergeSlot *merge_ht;
    uint32_t merge_mask;

    /* Added-token exact substring filter */
    int num_added;
    int num_triggers;
    uint8_t trigger_bytes[4];
    uint8_t added_first_bm[256];
    uint8_t added_single_bm[256];
    uint8_t added_pair_bm[256 * 32];
    uint8_t *added_blob;
    AddedTokEntry *added_entries;
    int32_t added_pair_head[2048];
} BpeModel;

static void init_byte_level_inv(int16_t inv[324]) {
    for (int i = 0; i < 324; i++) inv[i] = -1;
    uint8_t is_direct[256];
    memset(is_direct, 0, sizeof(is_direct));
    for (int b = 33; b <= 126; b++) { inv[b] = (int16_t)b; is_direct[b] = 1; }
    for (int b = 161; b <= 172; b++) { inv[b] = (int16_t)b; is_direct[b] = 1; }
    for (int b = 174; b <= 255; b++) { inv[b] = (int16_t)b; is_direct[b] = 1; }
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        if (!is_direct[b]) {
            inv[256 + extra] = (int16_t)b;
            extra++;
        }
    }
}

static inline uint32_t next_pow2_u32(uint32_t x) {
    uint32_t p = 16;
    while (p < x && p < (1u << 28)) p <<= 1;
    return p;
}

static inline int32_t vocab_lookup(const BpeModel *m, const uint8_t *p, size_t len) {
    if (len == 1) return m->byte_to_id[p[0]];
    if (len > 65535) return -1;
    uint64_t h = hash_piece(p, len);
    uint32_t mask = m->vocab_mask;
    uint32_t idx = (uint32_t)h & mask;
    for (;;) {
        const VocabSlot *sl = &m->vocab_ht[idx];
        if (sl->h == 0) return -1;
        if (sl->h == h && sl->len == (uint16_t)len && memcmp(m->vocab_blob + sl->off, p, len) == 0) {
            return sl->id;
        }
        idx = (idx + 1) & mask;
    }
}

static inline const MergeSlot *merge_lookup(const BpeModel *m, int32_t left, int32_t right) {
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint32_t mask = m->merge_mask;
    uint64_t h = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    uint32_t idx = (uint32_t)(h ^ (h >> 32)) & mask;
    for (;;) {
        const MergeSlot *sl = &m->merge_ht[idx];
        if (sl->key == UINT64_MAX) return NULL;
        if (sl->key == key) return sl;
        idx = (idx + 1) & mask;
    }
}

/* Minimal strict JSON helpers for parsing tokenizer.json vocab & merges cleanly */
static inline void json_skip_ws(const uint8_t **pp, const uint8_t *end) {
    const uint8_t *p = *pp;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    *pp = p;
}

static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int json_parse_u16_hex(const uint8_t *p, const uint8_t *end, uint32_t *out) {
    if (end - p < 4) return -1;
    int a = hex_val(p[0]), b = hex_val(p[1]), c = hex_val(p[2]), d = hex_val(p[3]);
    if ((a | b | c | d) < 0) return -1;
    *out = (uint32_t)((a << 12) | (b << 8) | (c << 4) | d);
    return 0;
}

/* Parse a JSON string and decode its ByteLevel codepoints directly into raw bytes.
 * Returns raw length >= 0 on valid ByteLevel string, -2 if valid JSON string containing non-ByteLevel codepoint,
 * or -1 on JSON syntax error. */
static int json_parse_bytelevel_str(
    const uint8_t **pp, const uint8_t *end, const int16_t inv[324],
    uint8_t *out_buf, size_t out_cap
) {
    const uint8_t *p = *pp;
    if (p >= end || *p != '"') return -1;
    p++;
    size_t out_len = 0;
    int valid_bl = 1;
    while (p < end) {
        uint8_t c = *p++;
        if (c == '"') {
            *pp = p;
            return valid_bl ? (int)out_len : -2;
        }
        uint32_t cp = 0;
        if (c == '\\') {
            if (p >= end) return -1;
            uint8_t esc = *p++;
            switch (esc) {
                case '"': cp = '"'; break;
                case '\\': cp = '\\'; break;
                case '/': cp = '/'; break;
                case 'b': cp = '\b'; break;
                case 'f': cp = '\f'; break;
                case 'n': cp = '\n'; break;
                case 'r': cp = '\r'; break;
                case 't': cp = '\t'; break;
                case 'u': {
                    if (json_parse_u16_hex(p, end, &cp) != 0) return -1;
                    p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            uint32_t lo = 0;
                            if (json_parse_u16_hex(p + 2, end, &lo) != 0) return -1;
                            p += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    break;
                }
                default: return -1;
            }
        } else if (c < 0x80u) {
            cp = c;
        } else if ((c & 0xE0u) == 0xC0u) {
            if (p >= end) return -1;
            cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(*p++ & 0x3Fu);
        } else if ((c & 0xF0u) == 0xE0u) {
            if (end - p < 2) return -1;
            cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(p[0] & 0x3Fu) << 6) | (uint32_t)(p[1] & 0x3Fu);
            p += 2;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (end - p < 3) return -1;
            cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(p[0] & 0x3Fu) << 12) |
                 ((uint32_t)(p[1] & 0x3Fu) << 6) | (uint32_t)(p[2] & 0x3Fu);
            p += 3;
        } else {
            return -1;
        }
        if (valid_bl) {
            if (cp < 324 && inv[cp] >= 0) {
                if (out_len < out_cap) out_buf[out_len++] = (uint8_t)inv[cp];
                else valid_bl = 0;
            } else {
                valid_bl = 0;
            }
        }
    }
    return -1;
}

static int json_skip_string(const uint8_t **pp, const uint8_t *end) {
    const uint8_t *p = *pp;
    if (p >= end || *p != '"') return -1;
    p++;
    while (p < end) {
        uint8_t c = *p++;
        if (c == '"') { *pp = p; return 0; }
        if (c == '\\') {
            if (p >= end) return -1;
            p++;
        }
    }
    return -1;
}

static int json_skip_value(const uint8_t **pp, const uint8_t *end, int depth) {
    if (depth > 64) return -1;
    json_skip_ws(pp, end);
    if (*pp >= end) return -1;
    uint8_t c = **pp;
    if (c == '"') return json_skip_string(pp, end);
    if (c == '{') {
        (*pp)++;
        json_skip_ws(pp, end);
        if (*pp < end && **pp == '}') { (*pp)++; return 0; }
        for (;;) {
            json_skip_ws(pp, end);
            if (json_skip_string(pp, end) != 0) return -1;
            json_skip_ws(pp, end);
            if (*pp >= end || **pp != ':') return -1;
            (*pp)++;
            if (json_skip_value(pp, end, depth + 1) != 0) return -1;
            json_skip_ws(pp, end);
            if (*pp >= end) return -1;
            if (**pp == ',') { (*pp)++; continue; }
            if (**pp == '}') { (*pp)++; return 0; }
            return -1;
        }
    }
    if (c == '[') {
        (*pp)++;
        json_skip_ws(pp, end);
        if (*pp < end && **pp == ']') { (*pp)++; return 0; }
        for (;;) {
            if (json_skip_value(pp, end, depth + 1) != 0) return -1;
            json_skip_ws(pp, end);
            if (*pp >= end) return -1;
            if (**pp == ',') { (*pp)++; continue; }
            if (**pp == ']') { (*pp)++; return 0; }
            return -1;
        }
    }
    /* number, true, false, null */
    while (*pp < end) {
        uint8_t ch = **pp;
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
        (*pp)++;
    }
    return 0;
}

static int json_read_key_eq(const uint8_t **pp, const uint8_t *end, const char *target) {
    const uint8_t *p = *pp;
    if (p >= end || *p != '"') return -1;
    const uint8_t *start = p + 1;
    if (json_skip_string(&p, end) != 0) return -1;
    size_t klen = (size_t)((p - 1) - start);
    *pp = p;
    return (klen == strlen(target) && memcmp(start, target, klen) == 0) ? 1 : 0;
}

static int json_read_int(const uint8_t **pp, const uint8_t *end, int32_t *out) {
    json_skip_ws(pp, end);
    const uint8_t *p = *pp;
    if (p >= end) return -1;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (p >= end || *p < '0' || *p > '9') return -1;
    int64_t val = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        val = val * 10 + (*p++ - '0');
    }
    *pp = p;
    *out = (int32_t)(neg ? -val : val);
    return 0;
}

/* Locate spans of "vocab" object and "merges" array inside top-level "model". */
static int find_vocab_and_merges(
    const uint8_t *data, size_t len,
    const uint8_t **vocab_start, const uint8_t **vocab_end,
    const uint8_t **merges_start, const uint8_t **merges_end
) {
    const uint8_t *p = data, *end = data + len;
    *vocab_start = *vocab_end = *merges_start = *merges_end = NULL;
    json_skip_ws(&p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    for (;;) {
        json_skip_ws(&p, end);
        if (p >= end) return -1;
        if (*p == '}') return -1;
        int is_model = json_read_key_eq(&p, end, "model");
        if (is_model < 0) return -1;
        json_skip_ws(&p, end);
        if (p >= end || *p != ':') return -1;
        p++;
        if (!is_model) {
            if (json_skip_value(&p, end, 1) != 0) return -1;
        } else {
            json_skip_ws(&p, end);
            if (p >= end || *p != '{') return -1;
            p++;
            for (;;) {
                json_skip_ws(&p, end);
                if (p >= end) return -1;
                if (*p == '}') break;
                const uint8_t *ksave = p;
                int is_v = json_read_key_eq(&p, end, "vocab");
                if (is_v < 0) return -1;
                int is_m = 0;
                if (!is_v) {
                    p = ksave;
                    is_m = json_read_key_eq(&p, end, "merges");
                }
                json_skip_ws(&p, end);
                if (p >= end || *p != ':') return -1;
                p++;
                json_skip_ws(&p, end);
                if (is_v) {
                    *vocab_start = p;
                    if (json_skip_value(&p, end, 2) != 0) return -1;
                    *vocab_end = p;
                } else if (is_m) {
                    *merges_start = p;
                    if (json_skip_value(&p, end, 2) != 0) return -1;
                    *merges_end = p;
                } else {
                    if (json_skip_value(&p, end, 2) != 0) return -1;
                }
                json_skip_ws(&p, end);
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == '}') break;
                return -1;
            }
            return (*vocab_start && *merges_start) ? 0 : -1;
        }
        json_skip_ws(&p, end);
        if (p < end && *p == ',') { p++; continue; }
        break;
    }
    return -1;
}

void halo_bpe_model_free(void *ptr) {
    BpeModel *m = (BpeModel *)ptr;
    if (!m) return;
    free(m->vocab_blob);
    free(m->vocab_ht);
    free(m->merge_ht);
    free(m->added_blob);
    free(m->added_entries);
    free(m);
}

void *halo_bpe_model_load_json(
    const uint8_t *json_bytes,
    size_t json_len,
    int32_t ignore_merges,
    int32_t pattern_id,
    int32_t enable_bmp,
    const uint8_t *bmp_cls_table,
    const uint8_t *added_blob,
    const int32_t *added_offs,
    int32_t num_added
) {
    const uint8_t *vs, *ve, *ms, *me;
    if (find_vocab_and_merges(json_bytes, json_len, &vs, &ve, &ms, &me) != 0) return NULL;

    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    m->ignore_merges = ignore_merges;
    m->pattern_id = pattern_id;
    m->enable_bmp = enable_bmp;
    for (int i = 0; i < 256; i++) m->byte_to_id[i] = -1;

    /* Initialize ASCII class table */
    for (int c = 0; c < 128; c++) {
        if (c >= 'a' && c <= 'z') m->ascii_cls[c] = CLS_LOWER;
        else if (c >= 'A' && c <= 'Z') m->ascii_cls[c] = CLS_UPPER;
        else if (c >= '0' && c <= '9') m->ascii_cls[c] = CLS_DIGIT;
        else if (c == '\r' || c == '\n') m->ascii_cls[c] = CLS_NL;
        else if (c == ' ') m->ascii_cls[c] = CLS_SPACE;
        else if (c == '\t' || c == '\v' || c == '\f') m->ascii_cls[c] = CLS_OTHER_WS;
        else m->ascii_cls[c] = CLS_PUNCT;
    }
    if (enable_bmp && bmp_cls_table) {
        memcpy(m->bmp_cls, bmp_cls_table, 65536);
    }

    int16_t inv[324];
    init_byte_level_inv(inv);

    /* Parse vocab entries into temporary arrays first so we know exact size for vocab_ht. */
    size_t blob_cap = (size_t)(ve - vs) + 64;
    m->vocab_blob = (uint8_t *)malloc(blob_cap);
    size_t v_cap = 16384;
    uint32_t *v_offs = (uint32_t *)malloc(v_cap * sizeof(uint32_t));
    uint16_t *v_lens = (uint16_t *)malloc(v_cap * sizeof(uint16_t));
    int32_t *v_ids = (int32_t *)malloc(v_cap * sizeof(int32_t));
    if (!m->vocab_blob || !v_offs || !v_lens || !v_ids) {
        free(v_offs); free(v_lens); free(v_ids);
        halo_bpe_model_free(m);
        return NULL;
    }

    size_t v_count = 0;
    size_t blob_pos = 0;
    uint8_t tmp_str[65536];
    const uint8_t *p = vs;
    if (p >= ve || *p != '{') { free(v_offs); free(v_lens); free(v_ids); halo_bpe_model_free(m); return NULL; }
    p++;
    for (;;) {
        json_skip_ws(&p, ve);
        if (p >= ve || *p == '}') break;
        int rlen = json_parse_bytelevel_str(&p, ve, inv, tmp_str, sizeof(tmp_str));
        if (rlen == -1) { free(v_offs); free(v_lens); free(v_ids); halo_bpe_model_free(m); return NULL; }
        json_skip_ws(&p, ve);
        if (p >= ve || *p != ':') { free(v_offs); free(v_lens); free(v_ids); halo_bpe_model_free(m); return NULL; }
        p++;
        int32_t tid = 0;
        if (json_read_int(&p, ve, &tid) != 0) { free(v_offs); free(v_lens); free(v_ids); halo_bpe_model_free(m); return NULL; }
        if (rlen >= 1 && rlen <= 65535) {
            if (rlen == 1) {
                m->byte_to_id[tmp_str[0]] = tid;
            }
            if (blob_pos + (size_t)rlen > blob_cap) {
                blob_cap = blob_cap * 2 + (size_t)rlen;
                uint8_t *nb = (uint8_t *)realloc(m->vocab_blob, blob_cap);
                if (!nb) { free(v_offs); free(v_lens); free(v_ids); halo_bpe_model_free(m); return NULL; }
                m->vocab_blob = nb;
            }
            if (v_count == v_cap) {
                v_cap *= 2;
                v_offs = (uint32_t *)realloc(v_offs, v_cap * sizeof(uint32_t));
                v_lens = (uint16_t *)realloc(v_lens, v_cap * sizeof(uint16_t));
                v_ids = (int32_t *)realloc(v_ids, v_cap * sizeof(int32_t));
                if (!v_offs || !v_lens || !v_ids) { free(v_offs); free(v_lens); free(v_ids); halo_bpe_model_free(m); return NULL; }
            }
            memcpy(m->vocab_blob + blob_pos, tmp_str, (size_t)rlen);
            v_offs[v_count] = (uint32_t)blob_pos;
            v_lens[v_count] = (uint16_t)rlen;
            v_ids[v_count] = tid;
            blob_pos += (size_t)rlen;
            v_count++;
        }
        json_skip_ws(&p, ve);
        if (p < ve && *p == ',') { p++; continue; }
        if (p < ve && *p == '}') break;
        free(v_offs); free(v_lens); free(v_ids);
        halo_bpe_model_free(m);
        return NULL;
    }
    m->vocab_blob_len = blob_pos;

    /* Every single byte 0..255 must exist in ByteLevel BPE vocab. */
    for (int b = 0; b < 256; b++) {
        if (m->byte_to_id[b] < 0) {
            free(v_offs); free(v_lens); free(v_ids);
            halo_bpe_model_free(m);
            return NULL;
        }
    }

    /* Populate open-addressed vocab_ht (load factor <= 0.5). */
    uint32_t vht_cap = next_pow2_u32((uint32_t)(v_count * 2 + 16));
    m->vocab_ht = (VocabSlot *)calloc(vht_cap, sizeof(VocabSlot));
    m->vocab_mask = vht_cap - 1;
    if (!m->vocab_ht) { free(v_offs); free(v_lens); free(v_ids); halo_bpe_model_free(m); return NULL; }
    for (size_t i = 0; i < v_count; i++) {
        const uint8_t *sp = m->vocab_blob + v_offs[i];
        uint64_t h = hash_piece(sp, v_lens[i]);
        uint32_t idx = (uint32_t)h & m->vocab_mask;
        while (m->vocab_ht[idx].h != 0) idx = (idx + 1) & m->vocab_mask;
        m->vocab_ht[idx].h = h;
        m->vocab_ht[idx].off = v_offs[i];
        m->vocab_ht[idx].len = v_lens[i];
        m->vocab_ht[idx].id = v_ids[i];
    }
    free(v_offs); free(v_lens); free(v_ids);

    /* Parse merges (supports both ["left","right"] and "left right" formats). */
    size_t m_cap = 32768;
    uint64_t *m_keys = (uint64_t *)malloc(m_cap * sizeof(uint64_t));
    int32_t *m_mids = (int32_t *)malloc(m_cap * sizeof(int32_t));
    uint32_t *m_ranks = (uint32_t *)malloc(m_cap * sizeof(uint32_t));
    if (!m_keys || !m_mids || !m_ranks) {
        free(m_keys); free(m_mids); free(m_ranks);
        halo_bpe_model_free(m);
        return NULL;
    }

    size_t m_count = 0;
    uint32_t rank_idx = 0;
    uint8_t left_buf[4096], right_buf[4096], both_buf[8192];
    p = ms;
    if (p >= me || *p != '[') { free(m_keys); free(m_mids); free(m_ranks); halo_bpe_model_free(m); return NULL; }
    p++;
    for (;;) {
        json_skip_ws(&p, me);
        if (p >= me || *p == ']') break;
        int llen = -2, rlen = -2;
        if (*p == '[') {
            p++;
            json_skip_ws(&p, me);
            llen = json_parse_bytelevel_str(&p, me, inv, left_buf, sizeof(left_buf));
            if (llen == -1) { free(m_keys); free(m_mids); free(m_ranks); halo_bpe_model_free(m); return NULL; }
            json_skip_ws(&p, me);
            if (p >= me || *p != ',') { free(m_keys); free(m_mids); free(m_ranks); halo_bpe_model_free(m); return NULL; }
            p++;
            json_skip_ws(&p, me);
            rlen = json_parse_bytelevel_str(&p, me, inv, right_buf, sizeof(right_buf));
            if (rlen == -1) { free(m_keys); free(m_mids); free(m_ranks); halo_bpe_model_free(m); return NULL; }
            json_skip_ws(&p, me);
            if (p >= me || *p != ']') { free(m_keys); free(m_mids); free(m_ranks); halo_bpe_model_free(m); return NULL; }
            p++;
        } else if (*p == '"') {
            /* Legacy "left right" string format: split on ASCII space 0x20 (ByteLevel encodes space as U+0120). */
            p++;
            const uint8_t *s_start = p;
            const uint8_t *sp_pos = NULL;
            while (p < me && *p != '"') {
                if (*p == '\\') {
                    if (p + 1 >= me) break;
                    p += 2;
                    continue;
                }
                if (*p == ' ' && !sp_pos) sp_pos = p;
                p++;
            }
            if (p >= me || *p != '"') { free(m_keys); free(m_mids); free(m_ranks); halo_bpe_model_free(m); return NULL; }
            const uint8_t *s_end = p;
            p++;
            if (sp_pos && (size_t)(sp_pos - s_start) < 4000 && (size_t)(s_end - sp_pos - 1) < 4000) {
                uint8_t ql[4096], qr[4096];
                size_t ll = (size_t)(sp_pos - s_start);
                size_t rl = (size_t)(s_end - sp_pos - 1);
                ql[0] = '"'; memcpy(ql + 1, s_start, ll); ql[ll + 1] = '"';
                qr[0] = '"'; memcpy(qr + 1, sp_pos + 1, rl); qr[rl + 1] = '"';
                const uint8_t *pl = ql, *pr = qr;
                llen = json_parse_bytelevel_str(&pl, ql + ll + 2, inv, left_buf, sizeof(left_buf));
                rlen = json_parse_bytelevel_str(&pr, qr + rl + 2, inv, right_buf, sizeof(right_buf));
            }
        } else {
            free(m_keys); free(m_mids); free(m_ranks);
            halo_bpe_model_free(m);
            return NULL;
        }
        if (llen > 0 && rlen > 0 && llen + rlen <= (int)sizeof(both_buf)) {
            int32_t lid = vocab_lookup(m, left_buf, (size_t)llen);
            int32_t rid = vocab_lookup(m, right_buf, (size_t)rlen);
            if (lid >= 0 && rid >= 0) {
                memcpy(both_buf, left_buf, (size_t)llen);
                memcpy(both_buf + llen, right_buf, (size_t)rlen);
                int32_t mid = vocab_lookup(m, both_buf, (size_t)(llen + rlen));
                if (mid >= 0) {
                    if (m_count == m_cap) {
                        m_cap *= 2;
                        m_keys = (uint64_t *)realloc(m_keys, m_cap * sizeof(uint64_t));
                        m_mids = (int32_t *)realloc(m_mids, m_cap * sizeof(int32_t));
                        m_ranks = (uint32_t *)realloc(m_ranks, m_cap * sizeof(uint32_t));
                        if (!m_keys || !m_mids || !m_ranks) {
                            free(m_keys); free(m_mids); free(m_ranks);
                            halo_bpe_model_free(m);
                            return NULL;
                        }
                    }
                    m_keys[m_count] = ((uint64_t)(uint32_t)lid << 32) | (uint32_t)rid;
                    m_mids[m_count] = mid;
                    m_ranks[m_count] = rank_idx;
                    m_count++;
                }
            }
        }
        rank_idx++;
        json_skip_ws(&p, me);
        if (p < me && *p == ',') { p++; continue; }
        if (p < me && *p == ']') break;
        free(m_keys); free(m_mids); free(m_ranks);
        halo_bpe_model_free(m);
        return NULL;
    }

    uint32_t mht_cap = next_pow2_u32((uint32_t)(m_count * 2 + 16));
    m->merge_ht = (MergeSlot *)malloc(mht_cap * sizeof(MergeSlot));
    m->merge_mask = mht_cap - 1;
    if (!m->merge_ht) { free(m_keys); free(m_mids); free(m_ranks); halo_bpe_model_free(m); return NULL; }
    for (uint32_t i = 0; i < mht_cap; i++) m->merge_ht[i].key = UINT64_MAX;
    for (size_t i = 0; i < m_count; i++) {
        uint64_t key = m_keys[i];
        uint64_t h = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
        uint32_t idx = (uint32_t)(h ^ (h >> 32)) & m->merge_mask;
        int dup = 0;
        while (m->merge_ht[idx].key != UINT64_MAX) {
            if (m->merge_ht[idx].key == key) { dup = 1; break; }
            idx = (idx + 1) & m->merge_mask;
        }
        if (!dup) {
            m->merge_ht[idx].key = key;
            m->merge_ht[idx].rank = m_ranks[i];
            m->merge_ht[idx].merged_id = m_mids[i];
        }
    }
    free(m_keys); free(m_mids); free(m_ranks);

    /* Build added-token fast filter */
    m->num_added = num_added;
    for (int i = 0; i < 2048; i++) m->added_pair_head[i] = -1;
    if (num_added > 0 && added_blob && added_offs) {
        size_t abytes = (size_t)added_offs[num_added];
        m->added_blob = (uint8_t *)malloc(abytes + 1);
        m->added_entries = (AddedTokEntry *)malloc((size_t)num_added * sizeof(AddedTokEntry));
        if (!m->added_blob || !m->added_entries) { halo_bpe_model_free(m); return NULL; }
        memcpy(m->added_blob, added_blob, abytes);
        for (int i = 0; i < num_added; i++) {
            uint32_t off = (uint32_t)added_offs[i];
            uint32_t slen = (uint32_t)(added_offs[i + 1] - added_offs[i]);
            m->added_entries[i].off = off;
            m->added_entries[i].len = slen;
            m->added_entries[i].next = -1;
            if (slen == 0) continue;
            uint8_t c0 = m->added_blob[off];
            m->added_first_bm[c0] = 1;
            if (slen == 1) {
                m->added_single_bm[c0] = 1;
            } else {
                uint8_t c1 = m->added_blob[off + 1];
                m->added_pair_bm[(size_t)c0 * 32 + (c1 >> 3)] |= (uint8_t)(1u << (c1 & 7));
                uint32_t bkt = (((uint32_t)c0 * 31u) ^ (uint32_t)c1) & 2047u;
                m->added_entries[i].next = m->added_pair_head[bkt];
                m->added_pair_head[bkt] = i;
            }
        }
        int nt = 0;
        for (int b = 0; b < 256; b++) {
            if (m->added_first_bm[b]) {
                if (nt < 4) m->trigger_bytes[nt] = (uint8_t)b;
                nt++;
            }
        }
        m->num_triggers = nt;
    }
    return m;
}

/* Fast added-token presence check (exact match, zero false negatives). */
static inline int check_added_at(const BpeModel *m, const uint8_t *p, const uint8_t *end) {
    uint8_t c0 = *p;
    if (m->added_single_bm[c0]) return 1;
    if (p + 1 >= end) return 0;
    uint8_t c1 = p[1];
    if (!(m->added_pair_bm[(size_t)c0 * 32 + (c1 >> 3)] & (uint8_t)(1u << (c1 & 7)))) return 0;
    size_t rem = (size_t)(end - p);
    uint32_t bkt = (((uint32_t)c0 * 31u) ^ (uint32_t)c1) & 2047u;
    for (int32_t e = m->added_pair_head[bkt]; e >= 0; e = m->added_entries[e].next) {
        const AddedTokEntry *ae = &m->added_entries[e];
        if (ae->len <= rem && m->added_blob[ae->off] == c0 && m->added_blob[ae->off + 1] == c1) {
            if (ae->len == 2 || memcmp(p + 2, m->added_blob + ae->off + 2, ae->len - 2) == 0) {
                return 1;
            }
        }
    }
    return 0;
}

static int doc_contains_added_token(const BpeModel *m, const uint8_t *doc, size_t len) {
    if (m->num_added == 0 || len == 0) return 0;
    const uint8_t *end = doc + len;
    if (m->num_triggers <= 2) {
        for (int t = 0; t < m->num_triggers; t++) {
            uint8_t ch = m->trigger_bytes[t];
            const uint8_t *p = doc;
            while (p < end) {
                const uint8_t *hit = (const uint8_t *)memchr(p, ch, (size_t)(end - p));
                if (!hit) break;
                if (check_added_at(m, hit, end)) return 1;
                p = hit + 1;
            }
        }
        return 0;
    }
    const uint8_t *p = doc;
    while (p < end) {
        if (m->added_first_bm[*p] && check_added_at(m, p, end)) return 1;
        p++;
    }
    return 0;
}

/* Per-thread direct-mapped cache for multi-token BPE pieces (avoids repeated BPE on common rare pieces). */
#define PCACHE_BITS 14
#define PCACHE_SIZE (1u << PCACHE_BITS)
#define PCACHE_MASK (PCACHE_SIZE - 1u)
#define PCACHE_MAX_KEY 32
#define PCACHE_MAX_TOKS 16

typedef struct {
    uint64_t h;
    uint8_t klen;
    uint8_t ntoks;
    uint8_t key[PCACHE_MAX_KEY];
    int32_t toks[PCACHE_MAX_TOKS];
} PieceCacheSlot;

typedef struct {
    uint32_t rank;
    int32_t pos;
    int32_t left_id;
    int32_t right_id;
} HeapItem;

static inline void heap_push(HeapItem *h, int *n, HeapItem item) {
    int i = (*n)++;
    while (i > 0) {
        int parent = (i - 1) >> 1;
        if (h[parent].rank < item.rank || (h[parent].rank == item.rank && h[parent].pos < item.pos)) break;
        h[i] = h[parent];
        i = parent;
    }
    h[i] = item;
}

static inline HeapItem heap_pop(HeapItem *h, int *n) {
    HeapItem top = h[0];
    HeapItem last = h[--(*n)];
    int i = 0, nn = *n;
    for (;;) {
        int l = (i << 1) + 1;
        if (l >= nn) break;
        int r = l + 1;
        int best = l;
        if (r < nn && (h[r].rank < h[l].rank || (h[r].rank == h[l].rank && h[r].pos < h[l].pos))) best = r;
        if (last.rank < h[best].rank || (last.rank == h[best].rank && last.pos < h[best].pos)) break;
        h[i] = h[best];
        i = best;
    }
    if (nn > 0) h[i] = last;
    return top;
}

typedef struct {
    int32_t *data;
    size_t len;
    size_t cap;
} I32Vec;

static inline int i32vec_reserve(I32Vec *v, size_t extra) {
    if (v->len + extra <= v->cap) return 0;
    size_t ncap = v->cap ? v->cap * 2 : 4096;
    while (ncap < v->len + extra) ncap *= 2;
    int32_t *nd = (int32_t *)realloc(v->data, ncap * sizeof(int32_t));
    if (!nd) return -1;
    v->data = nd;
    v->cap = ncap;
    return 0;
}

static inline int i32vec_push(I32Vec *v, int32_t val) {
    if (v->len == v->cap && i32vec_reserve(v, 1) != 0) return -1;
    v->data[v->len++] = val;
    return 0;
}

/* Exact BPE encoding for a single pre-tokenized piece (matches tokenizers/src/models/bpe/word.rs). */
static int bpe_encode_piece(const BpeModel *m, PieceCacheSlot *pcache, const uint8_t *p, size_t len, I32Vec *out) {
    if (len == 0) return 0;
    if (len == 1) return i32vec_push(out, m->byte_to_id[p[0]]);

    if (m->ignore_merges) {
        int32_t vid = vocab_lookup(m, p, len);
        if (vid >= 0) return i32vec_push(out, vid);
    }

    uint64_t ph = 0;
    if (len <= PCACHE_MAX_KEY) {
        ph = hash_piece(p, len);
        PieceCacheSlot *cs = &pcache[(uint32_t)ph & PCACHE_MASK];
        if (cs->h == ph && cs->klen == (uint8_t)len && memcmp(cs->key, p, len) == 0) {
            if (i32vec_reserve(out, cs->ntoks) != 0) return -1;
            memcpy(out->data + out->len, cs->toks, (size_t)cs->ntoks * sizeof(int32_t));
            out->len += cs->ntoks;
            return 0;
        }
    }

    if (len <= 64) {
        int32_t syms[64];
        size_t n = len;
        for (size_t i = 0; i < n; i++) syms[i] = m->byte_to_id[p[i]];
        while (n > 1) {
            uint32_t best_rank = UINT32_MAX;
            size_t best_pos = 0;
            int32_t best_mid = -1;
            for (size_t i = 0; i + 1 < n; i++) {
                const MergeSlot *ms = merge_lookup(m, syms[i], syms[i + 1]);
                if (ms && ms->rank < best_rank) {
                    best_rank = ms->rank;
                    best_pos = i;
                    best_mid = ms->merged_id;
                }
            }
            if (best_rank == UINT32_MAX) break;
            /* Merge all non-overlapping occurrences of the exact winning pair left-to-right (matching word.rs)
             * wait: in word.rs merge_all pops one pair at a time; since pair ranks are unique, check if
             * merging single best_pos matches word.rs even if a non-topological merge exists! Yes: single best_pos
             * is ALWAYS exact! */
            syms[best_pos] = best_mid;
            memmove(syms + best_pos + 1, syms + best_pos + 2, (n - best_pos - 2) * sizeof(int32_t));
            n--;
        }
        if (len <= PCACHE_MAX_KEY && n <= PCACHE_MAX_TOKS) {
            PieceCacheSlot *cs = &pcache[(uint32_t)ph & PCACHE_MASK];
            cs->h = ph;
            cs->klen = (uint8_t)len;
            cs->ntoks = (uint8_t)n;
            memcpy(cs->key, p, len);
            memcpy(cs->toks, syms, n * sizeof(int32_t));
        }
        if (i32vec_reserve(out, n) != 0) return -1;
        memcpy(out->data + out->len, syms, n * sizeof(int32_t));
        out->len += n;
        return 0;
    }

    /* Long piece (> 64 bytes): O(n log n) min-heap + doubly-linked list (exact match to word.rs). */
    int32_t *syms = (int32_t *)malloc(len * sizeof(int32_t));
    int32_t *prev = (int32_t *)malloc(len * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc(len * sizeof(int32_t));
    uint8_t *alive = (uint8_t *)malloc(len);
    int heap_cap = (int)(len * 3 + 16);
    HeapItem *heap = (HeapItem *)malloc((size_t)heap_cap * sizeof(HeapItem));
    if (!syms || !prev || !next || !alive || !heap) {
        free(syms); free(prev); free(next); free(alive); free(heap);
        return -1;
    }
    int heap_n = 0;
    for (size_t i = 0; i < len; i++) {
        syms[i] = m->byte_to_id[p[i]];
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < len) ? (int32_t)(i + 1) : -1;
        alive[i] = 1;
    }
    for (size_t i = 0; i + 1 < len; i++) {
        const MergeSlot *ms = merge_lookup(m, syms[i], syms[i + 1]);
        if (ms) {
            HeapItem it = {ms->rank, (int32_t)i, syms[i], syms[i + 1]};
            heap_push(heap, &heap_n, it);
        }
    }
    while (heap_n > 0) {
        HeapItem top = heap_pop(heap, &heap_n);
        int32_t i = top.pos;
        if (!alive[i]) continue;
        int32_t j = next[i];
        if (j < 0 || !alive[j]) continue;
        if (syms[i] != top.left_id || syms[j] != top.right_id) continue;
        const MergeSlot *ms = merge_lookup(m, syms[i], syms[j]);
        if (!ms) continue;
        syms[i] = ms->merged_id;
        alive[j] = 0;
        int32_t nj = next[j];
        next[i] = nj;
        if (nj >= 0) prev[nj] = i;
        if (heap_n + 2 >= heap_cap) {
            heap_cap *= 2;
            HeapItem *nh = (HeapItem *)realloc(heap, (size_t)heap_cap * sizeof(HeapItem));
            if (!nh) { free(syms); free(prev); free(next); free(alive); free(heap); return -1; }
            heap = nh;
        }
        int32_t pi = prev[i];
        if (pi >= 0 && alive[pi]) {
            const MergeSlot *pms = merge_lookup(m, syms[pi], syms[i]);
            if (pms) {
                HeapItem it = {pms->rank, pi, syms[pi], syms[i]};
                heap_push(heap, &heap_n, it);
            }
        }
        if (nj >= 0 && alive[nj]) {
            const MergeSlot *nms = merge_lookup(m, syms[i], syms[nj]);
            if (nms) {
                HeapItem it = {nms->rank, i, syms[i], syms[nj]};
                heap_push(heap, &heap_n, it);
            }
        }
    }
    for (int32_t cur = 0; cur >= 0; cur = next[cur]) {
        if (i32vec_push(out, syms[cur]) != 0) {
            free(syms); free(prev); free(next); free(alive); free(heap);
            return -1;
        }
    }
    free(syms); free(prev); free(next); free(alive); free(heap);
    return 0;
}

static inline uint8_t decode_cls(const BpeModel *m, const uint8_t *p, const uint8_t *end, size_t *step) {
    uint8_t b0 = *p;
    if (b0 < 0x80u) {
        *step = 1;
        return m->ascii_cls[b0];
    }
    if (!m->enable_bmp) {
        *step = 1;
        return CLS_FALLBACK;
    }
    if ((b0 & 0xE0u) == 0xC0u && p + 1 < end) {
        uint8_t b1 = p[1];
        if ((b1 & 0xC0u) == 0x80u && b0 >= 0xC2u) {
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            *step = 2;
            return m->bmp_cls[cp];
        }
    } else if ((b0 & 0xF0u) == 0xE0u && p + 2 < end) {
        uint8_t b1 = p[1], b2 = p[2];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) {
                *step = 3;
                return m->bmp_cls[cp];
            }
        }
    }
    *step = 1;
    return CLS_FALLBACK;
}

static inline int is_ascii_letter_byte(uint8_t b) {
    return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
}

/* Match (?i:'s|'t|'re|'ve|'m|'ll|'d) at p. Returns 0, 2, or 3. */
static inline size_t match_en_contraction(const uint8_t *p, const uint8_t *end) {
    if (p + 1 >= end || *p != '\'') return 0;
    uint8_t c1 = p[1];
    if (c1 == 's' || c1 == 'S' || c1 == 't' || c1 == 'T' || c1 == 'm' || c1 == 'M' || c1 == 'd' || c1 == 'D') {
        return 2;
    }
    if (p + 2 < end) {
        uint8_t c2 = p[2];
        if ((c1 == 'r' || c1 == 'R') && (c2 == 'e' || c2 == 'E')) return 3;
        if ((c1 == 'v' || c1 == 'V') && (c2 == 'e' || c2 == 'E')) return 3;
        if ((c1 == 'l' || c1 == 'L') && (c2 == 'l' || c2 == 'L')) return 3;
    }
    return 0;
}

/* Advance from p to next hard boundary: [A-Za-z] ' ' [A-Za-z] or '\n' [A-Za-z], or end. */
static const uint8_t *find_next_hard_boundary(const uint8_t *doc, const uint8_t *p, const uint8_t *end) {
    while (p < end) {
        uint8_t b = *p;
        if (b == ' ') {
            if (p > doc && p + 1 < end && is_ascii_letter_byte(p[-1]) && is_ascii_letter_byte(p[1])) {
                return p;
            }
        } else if (b == '\n') {
            if (p + 1 < end && is_ascii_letter_byte(p[1])) {
                return p + 1;
            }
        }
        p++;
    }
    return end;
}

typedef struct {
    int32_t doc_local_idx;
    int32_t insert_tok_pos; /* token offset within doc's emitted tokens where island belongs */
    int64_t byte_start;     /* offset inside Arrow text buffer */
    int64_t byte_end;
} IslandRec;

typedef struct {
    I32Vec ids;
    int32_t *doc_tok_offs; /* size chunk_rows + 1 */
    uint8_t *doc_flags;    /* 0=normal, 1=empty/drop, 2=fallback_doc, 3=has_islands */
    IslandRec *islands;
    size_t n_islands;
    size_t cap_islands;
    int32_t row_start;
    int32_t row_count;
    int32_t kept_rows;
    int64_t total_tokens;
    int32_t fb_start_idx;
    int32_t isl_start_idx;
    int32_t dest_row_base;
    int64_t dest_tok_base;
} EncodeChunk;

static int push_island(EncodeChunk *ch, IslandRec rec) {
    if (ch->n_islands == ch->cap_islands) {
        size_t nc = ch->cap_islands ? ch->cap_islands * 2 : 64;
        IslandRec *ni = (IslandRec *)realloc(ch->islands, nc * sizeof(IslandRec));
        if (!ni) return -1;
        ch->islands = ni;
        ch->cap_islands = nc;
    }
    ch->islands[ch->n_islands++] = rec;
    return 0;
}

/* Encode one document into ch->ids; if any CLS_FALLBACK is encountered, emit hard-bounded islands. */
static int encode_one_doc(
    const BpeModel *m,
    PieceCacheSlot *pcache,
    EncodeChunk *ch,
    int32_t local_idx,
    const uint8_t *doc,
    size_t doc_len,
    int64_t global_byte_base
) {
    const uint8_t *p = doc;
    const uint8_t *end = doc + doc_len;
    const uint8_t *last_hard_p = doc;
    size_t doc_tok_start = ch->ids.len;
    size_t last_hard_tok = doc_tok_start;
    int has_islands = 0;
    int pat = m->pattern_id;

    while (p < end) {
        /* Ultra-fast ASCII " [a-z]+" path (~60% of tokens in English prose). */
        uint8_t b0 = *p;
        if (b0 == ' ' && p + 1 < end && (unsigned)(p[1] - 'a') < 26u) {
            if (p > doc && is_ascii_letter_byte(p[-1])) {
                last_hard_p = p;
                last_hard_tok = ch->ids.len;
            }
            const uint8_t *q = p + 2;
            while (q < end && (unsigned)(*q - 'a') < 26u) q++;
            if (q == end || (*q < 0x80u && (pat != PAT_QWEN3 || (unsigned)(*q - 'A') >= 26u))) {
                if (pat == PAT_O200K && q < end && *q == '\'') {
                    q += match_en_contraction(q, end);
                }
                if (m->ignore_merges) {
                    int32_t vid = vocab_lookup(m, p, (size_t)(q - p));
                    if (vid >= 0) {
                        if (ch->ids.len == ch->ids.cap && i32vec_reserve(&ch->ids, 1) != 0) return -1;
                        ch->ids.data[ch->ids.len++] = vid;
                        p = q;
                        continue;
                    }
                }
                if (bpe_encode_piece(m, pcache, p, (size_t)(q - p), &ch->ids) != 0) return -1;
                p = q;
                continue;
            }
        }

        /* Record hard boundary right before starting a fresh regex match at p. */
        if (p > doc) {
            if (b0 == ' ' && p + 1 < end && is_ascii_letter_byte(p[-1]) && is_ascii_letter_byte(p[1])) {
                last_hard_p = p;
                last_hard_tok = ch->ids.len;
            } else if (p[-1] == '\n' && is_ascii_letter_byte(b0)) {
                last_hard_p = p;
                last_hard_tok = ch->ids.len;
            }
        }

        const uint8_t *q = p;
        size_t s0 = 0;
        uint8_t c0 = decode_cls(m, q, end, &s0);
        int hit_fb = (c0 == CLS_FALLBACK);

        if (!hit_fb) {
            if (pat == PAT_QWEN3) {
                /* Branch 0: contraction */
                size_t clen = match_en_contraction(q, end);
                if (clen > 0) {
                    q += clen;
                } else if (c0 == CLS_LOWER || c0 == CLS_UPPER) {
                    q += s0;
                    while (q < end) {
                        size_t sn = 0;
                        uint8_t cn = decode_cls(m, q, end, &sn);
                        if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                        if (cn != CLS_LOWER && cn != CLS_UPPER) break;
                        q += sn;
                    }
                } else if (c0 == CLS_DIGIT) {
                    q += s0;
                } else if (c0 == CLS_NL) {
                    const uint8_t *last_nl = q + s0;
                    q += s0;
                    while (q < end) {
                        size_t sn = 0;
                        uint8_t cn = decode_cls(m, q, end, &sn);
                        if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                        if (cn == CLS_NL) { q += sn; last_nl = q; }
                        else if (cn == CLS_SPACE || cn == CLS_OTHER_WS) { q += sn; }
                        else break;
                    }
                    if (!hit_fb) q = last_nl;
                } else {
                    /* SPACE, OTHER_WS, or PUNCT */
                    const uint8_t *after0 = q + s0;
                    uint8_t c1 = CLS_PUNCT;
                    size_t s1 = 0;
                    int has_next = (after0 < end);
                    if (has_next) {
                        c1 = decode_cls(m, after0, end, &s1);
                        if (c1 == CLS_FALLBACK) hit_fb = 1;
                    }
                    if (!hit_fb) {
                        if (has_next && (c1 == CLS_LOWER || c1 == CLS_UPPER)) {
                            /* Branch 1: [^\r\nLN] L+ */
                            q = after0 + s1;
                            while (q < end) {
                                size_t sn = 0;
                                uint8_t cn = decode_cls(m, q, end, &sn);
                                if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                                if (cn != CLS_LOWER && cn != CLS_UPPER) break;
                                q += sn;
                            }
                        } else if (c0 == CLS_PUNCT || (c0 == CLS_SPACE && has_next && c1 == CLS_PUNCT)) {
                            /* Branch 3: ' '? [^\sLN]+ [\r\n]* */
                            q = (c0 == CLS_SPACE) ? (after0 + s1) : after0;
                            while (q < end) {
                                size_t sn = 0;
                                uint8_t cn = decode_cls(m, q, end, &sn);
                                if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                                if (cn != CLS_PUNCT) break;
                                q += sn;
                            }
                            if (!hit_fb) {
                                while (q < end && (*q == '\r' || *q == '\n')) q++;
                            }
                        } else {
                            /* Whitespace branches: \s*[\r\n]+ | \s+(?!\S) | \s+ */
                            const uint8_t *last_nl = NULL;
                            q = after0;
                            while (q < end) {
                                size_t sn = 0;
                                uint8_t cn = decode_cls(m, q, end, &sn);
                                if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                                if (cn == CLS_NL) { q += sn; last_nl = q; }
                                else if (cn == CLS_SPACE || cn == CLS_OTHER_WS) { q += sn; }
                                else break;
                            }
                            if (!hit_fb) {
                                if (last_nl) q = last_nl;
                                else if (q < end && (size_t)(q - p) > s0) q -= 1; /* ASCII ws backtracking by 1 */
                            }
                        }
                    }
                }
            } else {
                /* PAT_MISTRAL or PAT_O200K */
                if (c0 == CLS_LOWER || c0 == CLS_UPPER) {
                    if (c0 == CLS_UPPER) {
                        q += s0;
                        while (q < end) {
                            size_t sn = 0;
                            uint8_t cn = decode_cls(m, q, end, &sn);
                            if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                            if (cn != CLS_UPPER) break;
                            q += sn;
                        }
                    } else {
                        q += s0;
                    }
                    if (!hit_fb) {
                        while (q < end) {
                            size_t sn = 0;
                            uint8_t cn = decode_cls(m, q, end, &sn);
                            if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                            if (cn != CLS_LOWER) break;
                            q += sn;
                        }
                        if (!hit_fb && pat == PAT_O200K) {
                            q += match_en_contraction(q, end);
                        }
                    }
                } else if (c0 == CLS_DIGIT) {
                    q += s0;
                    if (pat == PAT_O200K) {
                        for (int k = 1; k < 3 && q < end; k++) {
                            size_t sn = 0;
                            uint8_t cn = decode_cls(m, q, end, &sn);
                            if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                            if (cn != CLS_DIGIT) break;
                            q += sn;
                        }
                    }
                } else if (c0 == CLS_NL) {
                    const uint8_t *last_nl = q + s0;
                    q += s0;
                    while (q < end) {
                        size_t sn = 0;
                        uint8_t cn = decode_cls(m, q, end, &sn);
                        if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                        if (cn == CLS_NL) { q += sn; last_nl = q; }
                        else if (cn == CLS_SPACE || cn == CLS_OTHER_WS) { q += sn; }
                        else break;
                    }
                    if (!hit_fb) q = last_nl;
                } else {
                    /* SPACE, OTHER_WS, or PUNCT */
                    const uint8_t *after0 = q + s0;
                    uint8_t c1 = CLS_PUNCT;
                    size_t s1 = 0;
                    int has_next = (after0 < end);
                    if (has_next) {
                        c1 = decode_cls(m, after0, end, &s1);
                        if (c1 == CLS_FALLBACK) hit_fb = 1;
                    }
                    if (!hit_fb) {
                        if (has_next && (c1 == CLS_LOWER || c1 == CLS_UPPER)) {
                            q = after0 + s1;
                            if (c1 == CLS_UPPER) {
                                while (q < end) {
                                    size_t sn = 0;
                                    uint8_t cn = decode_cls(m, q, end, &sn);
                                    if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                                    if (cn != CLS_UPPER) break;
                                    q += sn;
                                }
                            }
                            if (!hit_fb) {
                                while (q < end) {
                                    size_t sn = 0;
                                    uint8_t cn = decode_cls(m, q, end, &sn);
                                    if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                                    if (cn != CLS_LOWER) break;
                                    q += sn;
                                }
                                if (!hit_fb && pat == PAT_O200K) {
                                    q += match_en_contraction(q, end);
                                }
                            }
                        } else if (c0 == CLS_PUNCT || (c0 == CLS_SPACE && has_next && c1 == CLS_PUNCT)) {
                            /* Branch 4: ' '? [^\sLN]+ [\r\n/]* */
                            q = (c0 == CLS_SPACE) ? (after0 + s1) : after0;
                            while (q < end) {
                                size_t sn = 0;
                                uint8_t cn = decode_cls(m, q, end, &sn);
                                if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                                if (cn != CLS_PUNCT) break;
                                q += sn;
                            }
                            if (!hit_fb) {
                                while (q < end && (*q == '\r' || *q == '\n' || *q == '/')) q++;
                            }
                        } else {
                            /* Whitespace branches: \s*[\r\n]+ | \s+(?!\S) | \s+ */
                            const uint8_t *last_nl = NULL;
                            q = after0;
                            while (q < end) {
                                size_t sn = 0;
                                uint8_t cn = decode_cls(m, q, end, &sn);
                                if (cn == CLS_FALLBACK) { hit_fb = 1; break; }
                                if (cn == CLS_NL) { q += sn; last_nl = q; }
                                else if (cn == CLS_SPACE || cn == CLS_OTHER_WS) { q += sn; }
                                else break;
                            }
                            if (!hit_fb) {
                                if (last_nl) q = last_nl;
                                else if (q < end && (size_t)(q - p) > s0) q -= 1;
                            }
                        }
                    }
                }
            }
        }

        if (hit_fb) {
            /* Roll back tokens emitted since last hard boundary and emit an island to Rust fallback. */
            ch->ids.len = last_hard_tok;
            const uint8_t *right = find_next_hard_boundary(doc, (q >= p ? q : p) + 1, end);
            /* Merge adjacent islands if last_hard_p didn't advance past previous island end. */
            if (has_islands && ch->n_islands > 0 &&
                ch->islands[ch->n_islands - 1].doc_local_idx == local_idx &&
                ch->islands[ch->n_islands - 1].byte_end == global_byte_base + (int64_t)(last_hard_p - doc)) {
                ch->islands[ch->n_islands - 1].byte_end = global_byte_base + (int64_t)(right - doc);
            } else {
                IslandRec rec;
                rec.doc_local_idx = local_idx;
                rec.insert_tok_pos = (int32_t)(ch->ids.len - doc_tok_start);
                rec.byte_start = global_byte_base + (int64_t)(last_hard_p - doc);
                rec.byte_end = global_byte_base + (int64_t)(right - doc);
                if (push_island(ch, rec) != 0) return -1;
            }
            has_islands = 1;
            p = right;
            last_hard_p = right;
            last_hard_tok = ch->ids.len;
            continue;
        }

        if (bpe_encode_piece(m, pcache, p, (size_t)(q - p), &ch->ids) != 0) return -1;
        p = q;
    }
    return has_islands ? 3 : 0;
}

typedef struct {
    const BpeModel *m;
    const uint8_t *text_data;
    const void *text_offs;
    const uint8_t *text_validity;
    int64_t base_offset; /* Arrow array slice offset */
    int32_t offs_is_i64;
    const int64_t *row_indices; /* optional gather indices, NULL if contiguous */
    int32_t n_rows;
    int32_t cap_toks; /* -1 if no truncation */
    int32_t eos_id;   /* -1 if no EOS */
    int32_t n_chunks;
    EncodeChunk *chunks;
    int32_t next_chunk;
    int32_t error_code;
} EncodeHandle;

static void free_encode_handle(EncodeHandle *h) {
    if (!h) return;
    if (h->chunks) {
        for (int i = 0; i < h->n_chunks; i++) {
            free(h->chunks[i].ids.data);
            free(h->chunks[i].doc_tok_offs);
            free(h->chunks[i].doc_flags);
            free(h->chunks[i].islands);
        }
        free(h->chunks);
    }
    free(h);
}

static inline int is_valid_row(const uint8_t *validity, int64_t idx) {
    if (!validity) return 1;
    return (validity[idx >> 3] >> (idx & 7)) & 1;
}

static void *bpe_encode_worker(void *arg) {
    EncodeHandle *h = (EncodeHandle *)arg;
    PieceCacheSlot *pcache = (PieceCacheSlot *)calloc(PCACHE_SIZE, sizeof(PieceCacheSlot));
    if (!pcache) { __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED); return NULL; }

    for (;;) {
        if (__atomic_load_n(&h->error_code, __ATOMIC_RELAXED) != 0) break;
        int cidx = __atomic_fetch_add(&h->next_chunk, 1, __ATOMIC_RELAXED);
        if (cidx >= h->n_chunks) break;
        EncodeChunk *ch = &h->chunks[cidx];
        int32_t rc = ch->row_count;
        ch->doc_tok_offs = (int32_t *)malloc((size_t)(rc + 1) * sizeof(int32_t));
        ch->doc_flags = (uint8_t *)calloc((size_t)rc, 1);
        if (!ch->doc_tok_offs || !ch->doc_flags) {
            __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
            break;
        }
        /* Estimate output tokens to minimize reallocs. */
        size_t est_bytes = 0;
        if (!h->row_indices && rc > 0) {
            int64_t r0 = h->base_offset + ch->row_start;
            int64_t r1 = r0 + rc;
            int64_t b0 = h->offs_is_i64 ? ((const int64_t *)h->text_offs)[r0] : (int64_t)((const int32_t *)h->text_offs)[r0];
            int64_t b1 = h->offs_is_i64 ? ((const int64_t *)h->text_offs)[r1] : (int64_t)((const int32_t *)h->text_offs)[r1];
            if (b1 > b0) est_bytes = (size_t)(b1 - b0);
        }
        size_t init_cap = est_bytes / 3 + (size_t)rc * 2 + 4096;
        if (i32vec_reserve(&ch->ids, init_cap) != 0) {
            __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
            break;
        }

        int err = 0;
        for (int32_t li = 0; li < rc; li++) {
            ch->doc_tok_offs[li] = (int32_t)ch->ids.len;
            int64_t r = h->row_indices ? h->row_indices[ch->row_start + li] : (int64_t)(ch->row_start + li);
            int64_t ar = h->base_offset + r;
            if (!is_valid_row(h->text_validity, ar)) {
                ch->doc_flags[li] = 1;
                continue;
            }
            int64_t b0 = h->offs_is_i64 ? ((const int64_t *)h->text_offs)[ar] : (int64_t)((const int32_t *)h->text_offs)[ar];
            int64_t b1 = h->offs_is_i64 ? ((const int64_t *)h->text_offs)[ar + 1] : (int64_t)((const int32_t *)h->text_offs)[ar + 1];
            if (b1 <= b0) {
                ch->doc_flags[li] = 1;
                continue;
            }
            const uint8_t *doc = h->text_data + b0;
            size_t dlen = (size_t)(b1 - b0);
            if (doc_contains_added_token(h->m, doc, dlen)) {
                ch->doc_flags[li] = 2; /* full doc fallback */
                continue;
            }
            size_t before = ch->ids.len;
            int flg = encode_one_doc(h->m, pcache, ch, li, doc, dlen, b0);
            if (flg < 0) { err = -1; break; }
            if (flg == 3) {
                ch->doc_flags[li] = 3; /* has islands; finalize cap+eos after splicing */
            } else {
                size_t produced = ch->ids.len - before;
                if (h->cap_toks >= 0 && produced > (size_t)h->cap_toks) {
                    ch->ids.len = before + (size_t)h->cap_toks;
                    produced = (size_t)h->cap_toks;
                }
                if (h->eos_id >= 0) {
                    if (i32vec_push(&ch->ids, h->eos_id) != 0) { err = -1; break; }
                    produced++;
                }
                if (produced == 0) {
                    ch->doc_flags[li] = 1;
                }
            }
        }
        ch->doc_tok_offs[rc] = (int32_t)ch->ids.len;
        if (err) { __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED); break; }
    }
    free(pcache);
    return NULL;
}

void *halo_bpe_encode_start(
    const void *model_ptr,
    const uint8_t *text_data,
    const void *text_offs,
    const uint8_t *text_validity,
    int64_t base_offset,
    int32_t offs_is_i64,
    const int64_t *row_indices,
    int32_t n_rows,
    int32_t cap_toks,
    int32_t eos_id,
    int32_t num_threads,
    int32_t *out_n_fallback_docs,
    int32_t *out_n_islands
) {
    const BpeModel *m = (const BpeModel *)model_ptr;
    if (!m || n_rows < 0) return NULL;
    EncodeHandle *h = (EncodeHandle *)calloc(1, sizeof(EncodeHandle));
    if (!h) return NULL;
    h->m = m;
    h->text_data = text_data;
    h->text_offs = text_offs;
    h->text_validity = text_validity;
    h->base_offset = base_offset;
    h->offs_is_i64 = offs_is_i64;
    h->row_indices = row_indices;
    h->n_rows = n_rows;
    h->cap_toks = cap_toks;
    h->eos_id = eos_id;

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    int32_t target_chunks = (n_rows <= 2048 || num_threads == 1) ? 1 : (num_threads * 4);
    if (target_chunks > n_rows) target_chunks = n_rows > 0 ? n_rows : 1;
    h->n_chunks = target_chunks;
    h->chunks = (EncodeChunk *)calloc((size_t)target_chunks, sizeof(EncodeChunk));
    if (!h->chunks) { free_encode_handle(h); return NULL; }
    for (int32_t c = 0; c < target_chunks; c++) {
        int32_t s = (int32_t)(((int64_t)n_rows * c) / target_chunks);
        int32_t e = (int32_t)(((int64_t)n_rows * (c + 1)) / target_chunks);
        h->chunks[c].row_start = s;
        h->chunks[c].row_count = e - s;
    }

    if (num_threads == 1 || target_chunks == 1) {
        bpe_encode_worker(h);
    } else {
        pthread_t threads[64];
        for (int t = 1; t < num_threads; t++) {
            pthread_create(&threads[t], NULL, bpe_encode_worker, h);
        }
        bpe_encode_worker(h);
        for (int t = 1; t < num_threads; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    if (h->error_code != 0) { free_encode_handle(h); return NULL; }

    int32_t n_fb = 0, n_isl = 0;
    for (int32_t c = 0; c < h->n_chunks; c++) {
        EncodeChunk *ch = &h->chunks[c];
        n_isl += (int32_t)ch->n_islands;
        for (int32_t i = 0; i < ch->row_count; i++) {
            if (ch->doc_flags[i] == 2) n_fb++;
        }
    }
    *out_n_fallback_docs = n_fb;
    *out_n_islands = n_isl;
    return h;
}

void halo_bpe_encode_get_patches(
    const void *handle,
    int32_t *fb_doc_rows,
    int64_t *isl_byte_starts,
    int64_t *isl_byte_ends
) {
    const EncodeHandle *h = (const EncodeHandle *)handle;
    int32_t fi = 0, ii = 0;
    for (int32_t c = 0; c < h->n_chunks; c++) {
        const EncodeChunk *ch = &h->chunks[c];
        for (int32_t i = 0; i < ch->row_count; i++) {
            if (ch->doc_flags[i] == 2) {
                fb_doc_rows[fi++] = ch->row_start + i;
            }
        }
        for (size_t k = 0; k < ch->n_islands; k++) {
            isl_byte_starts[ii] = ch->islands[k].byte_start;
            isl_byte_ends[ii] = ch->islands[k].byte_end;
            ii++;
        }
    }
}

/* Fast O(n_rows) planning pass: compute exact final kept_rows, total_tokens and per-chunk destinations
 * without copying any token arrays. */
int32_t halo_bpe_encode_plan_patches(
    void *handle,
    const int32_t *fb_offs,
    const int32_t *isl_offs,
    int32_t *out_total_kept_rows,
    int64_t *out_total_tokens
) {
    EncodeHandle *h = (EncodeHandle *)handle;
    int32_t fi = 0, ii = 0;
    int32_t total_kept = 0;
    int64_t total_toks = 0;

    for (int32_t c = 0; c < h->n_chunks; c++) {
        EncodeChunk *ch = &h->chunks[c];
        ch->fb_start_idx = fi;
        ch->isl_start_idx = ii;
        ch->dest_row_base = total_kept;
        ch->dest_tok_base = total_toks;

        int has_any_patch = (ch->n_islands > 0);
        if (!has_any_patch) {
            for (int32_t i = 0; i < ch->row_count; i++) {
                if (ch->doc_flags[i] == 2) { has_any_patch = 1; break; }
            }
        }

        if (!has_any_patch) {
            int32_t kept = 0;
            for (int32_t i = 0; i < ch->row_count; i++) {
                if (ch->doc_flags[i] == 0) kept++;
            }
            ch->kept_rows = kept;
            ch->total_tokens = (int64_t)ch->ids.len;
            total_kept += kept;
            total_toks += ch->total_tokens;
            continue;
        }

        size_t isl_cur = 0;
        int32_t kept = 0;
        int64_t ctoks = 0;
        for (int32_t i = 0; i < ch->row_count; i++) {
            uint8_t flg = ch->doc_flags[i];
            if (flg == 1) continue;
            if (flg == 0) {
                ctoks += (int64_t)(ch->doc_tok_offs[i + 1] - ch->doc_tok_offs[i]);
                kept++;
            } else if (flg == 2) {
                int32_t cnt = fb_offs[fi + 1] - fb_offs[fi];
                fi++;
                if (h->cap_toks >= 0 && cnt > h->cap_toks) cnt = h->cap_toks;
                int32_t final_cnt = cnt + (h->eos_id >= 0 ? 1 : 0);
                if (final_cnt == 0) {
                    /* Keep flag == 2 so materialize advances fi identically, just mark empty via doc_tok_offs. */
                    continue;
                }
                ctoks += final_cnt;
                kept++;
            } else if (flg == 3) {
                int32_t base_len = ch->doc_tok_offs[i + 1] - ch->doc_tok_offs[i];
                int64_t prod = base_len;
                while (isl_cur < ch->n_islands && ch->islands[isl_cur].doc_local_idx == i) {
                    prod += (int64_t)(isl_offs[ii + 1] - isl_offs[ii]);
                    ii++;
                    isl_cur++;
                }
                if (h->cap_toks >= 0 && prod > h->cap_toks) prod = h->cap_toks;
                if (h->eos_id >= 0) prod++;
                if (prod == 0) continue;
                ctoks += prod;
                kept++;
            }
        }
        ch->kept_rows = kept;
        ch->total_tokens = ctoks;
        total_kept += kept;
        total_toks += ctoks;
    }

    *out_total_kept_rows = total_kept;
    *out_total_tokens = total_toks;
    return 0;
}

typedef struct {
    EncodeHandle *h;
    const int32_t *fb_ids;
    const int32_t *fb_offs;
    const int32_t *isl_ids;
    const int32_t *isl_offs;
    int32_t *out_offsets;
    int32_t *out_ids;
    int32_t next_chunk;
} EncodeFusedMatCtx;

static void *encode_fused_mat_worker(void *arg) {
    EncodeFusedMatCtx *ctx = (EncodeFusedMatCtx *)arg;
    EncodeHandle *h = ctx->h;
    for (;;) {
        int c = __atomic_fetch_add(&ctx->next_chunk, 1, __ATOMIC_RELAXED);
        if (c >= h->n_chunks) break;
        EncodeChunk *ch = &h->chunks[c];
        int64_t tpos = ch->dest_tok_base;
        int32_t *odst = ctx->out_offsets + ch->dest_row_base;
        int32_t k = 0;

        int has_any_patch = (ch->n_islands > 0);
        if (!has_any_patch) {
            for (int32_t i = 0; i < ch->row_count; i++) {
                if (ch->doc_flags[i] == 2) { has_any_patch = 1; break; }
            }
        }

        if (!has_any_patch) {
            if (ch->total_tokens > 0) {
                memcpy(ctx->out_ids + tpos, ch->ids.data, (size_t)ch->total_tokens * sizeof(int32_t));
            }
            for (int32_t i = 0; i < ch->row_count; i++) {
                if (ch->doc_flags[i] == 0) {
                    odst[k++] = (int32_t)(tpos + ch->doc_tok_offs[i]);
                }
            }
            continue;
        }

        int32_t fi = ch->fb_start_idx;
        int32_t ii = ch->isl_start_idx;
        size_t isl_cur = 0;
        for (int32_t i = 0; i < ch->row_count; i++) {
            uint8_t flg = ch->doc_flags[i];
            if (flg == 1) continue;
            if (flg == 0) {
                int32_t s = ch->doc_tok_offs[i];
                int32_t cnt = ch->doc_tok_offs[i + 1] - s;
                odst[k++] = (int32_t)tpos;
                if (cnt > 0) {
                    memcpy(ctx->out_ids + tpos, ch->ids.data + s, (size_t)cnt * sizeof(int32_t));
                    tpos += cnt;
                }
            } else if (flg == 2) {
                int32_t s = ctx->fb_offs[fi];
                int32_t cnt = ctx->fb_offs[fi + 1] - s;
                fi++;
                if (h->cap_toks >= 0 && cnt > h->cap_toks) cnt = h->cap_toks;
                int32_t final_cnt = cnt + (h->eos_id >= 0 ? 1 : 0);
                if (final_cnt == 0) continue;
                odst[k++] = (int32_t)tpos;
                if (cnt > 0) {
                    memcpy(ctx->out_ids + tpos, ctx->fb_ids + s, (size_t)cnt * sizeof(int32_t));
                    tpos += cnt;
                }
                if (h->eos_id >= 0) ctx->out_ids[tpos++] = h->eos_id;
            } else if (flg == 3) {
                int32_t base_s = ch->doc_tok_offs[i];
                int32_t base_len = ch->doc_tok_offs[i + 1] - base_s;
                int64_t doc_start = tpos;
                int64_t rem_cap = (h->cap_toks >= 0) ? (int64_t)h->cap_toks : INT64_MAX;
                int32_t pos = 0;
                while (isl_cur < ch->n_islands && ch->islands[isl_cur].doc_local_idx == i) {
                    int32_t ins = ch->islands[isl_cur].insert_tok_pos;
                    if (ins > pos) {
                        int64_t take = (int64_t)(ins - pos);
                        if (take > rem_cap) take = rem_cap;
                        if (take > 0) {
                            memcpy(ctx->out_ids + tpos, ch->ids.data + base_s + pos, (size_t)take * sizeof(int32_t));
                            tpos += take;
                            rem_cap -= take;
                        }
                        pos = ins;
                    }
                    int32_t is0 = ctx->isl_offs[ii];
                    int64_t icnt = (int64_t)(ctx->isl_offs[ii + 1] - is0);
                    ii++;
                    if (icnt > rem_cap) icnt = rem_cap;
                    if (icnt > 0) {
                        memcpy(ctx->out_ids + tpos, ctx->isl_ids + is0, (size_t)icnt * sizeof(int32_t));
                        tpos += icnt;
                        rem_cap -= icnt;
                    }
                    isl_cur++;
                }
                if (pos < base_len && rem_cap > 0) {
                    int64_t tail = (int64_t)(base_len - pos);
                    if (tail > rem_cap) tail = rem_cap;
                    if (tail > 0) {
                        memcpy(ctx->out_ids + tpos, ch->ids.data + base_s + pos, (size_t)tail * sizeof(int32_t));
                        tpos += tail;
                    }
                }
                if (h->eos_id >= 0) ctx->out_ids[tpos++] = h->eos_id;
                if (tpos > doc_start) {
                    odst[k++] = (int32_t)doc_start;
                }
            }
        }
    }
    return NULL;
}

void halo_bpe_encode_materialize_fused(
    void *handle,
    const int32_t *fb_ids,
    const int32_t *fb_offs,
    const int32_t *isl_ids,
    const int32_t *isl_offs,
    int32_t *out_offsets,
    int32_t *out_ids,
    int32_t total_kept,
    int64_t total_tokens,
    int32_t num_threads
) {
    EncodeHandle *h = (EncodeHandle *)handle;
    if (!h) return;
    if (out_offsets && out_ids && total_kept > 0) {
        out_offsets[total_kept] = (int32_t)total_tokens;
        if (num_threads < 1) num_threads = 1;
        if (num_threads > h->n_chunks) num_threads = h->n_chunks > 0 ? h->n_chunks : 1;
        if (num_threads > 64) num_threads = 64;
        EncodeFusedMatCtx ctx = {h, fb_ids, fb_offs, isl_ids, isl_offs, out_offsets, out_ids, 0};
        if (num_threads == 1) {
            encode_fused_mat_worker(&ctx);
        } else {
            pthread_t threads[64];
            for (int t = 1; t < num_threads; t++) {
                pthread_create(&threads[t], NULL, encode_fused_mat_worker, &ctx);
            }
            encode_fused_mat_worker(&ctx);
            for (int t = 1; t < num_threads; t++) {
                pthread_join(threads[t], NULL);
            }
        }
    }
    free_encode_handle(h);
}

/* =========================================================================
 * 4. 16-Thread Parallel C99 Bitmask BFD Sequence Packer (Exact TRL Parity)
 * ========================================================================= */

typedef struct {
    int64_t *frag_starts;
    int32_t *frag_lens;
    int32_t *perm;
    int32_t *bin_tok_lens;
    int32_t *bin_frag_cnts;
    int32_t n_bins;
    int32_t n_frags;
    int64_t n_toks;
    int32_t dest_bin_off;
    int32_t dest_frag_off;
    int64_t dest_tok_off;
} BfdBatchRes;

typedef struct {
    const void *first_offs;
    int32_t first_offs_is_i64;
    int64_t base_row_off;
    int64_t total_rows;
    int32_t batch_rows;
    int32_t seq_length;
    int32_t overflow_split;
    int32_t n_batches;
    BfdBatchRes *batches;
    int32_t next_batch;
    int32_t error_code;
} BfdHandle;

static void free_bfd_handle(BfdHandle *h) {
    if (!h) return;
    if (h->batches) {
        for (int i = 0; i < h->n_batches; i++) {
            free(h->batches[i].frag_starts);
            free(h->batches[i].frag_lens);
            free(h->batches[i].perm);
            free(h->batches[i].bin_tok_lens);
            free(h->batches[i].bin_frag_cnts);
        }
        free(h->batches);
    }
    free(h);
}

static inline int64_t get_off(const void *offs, int is_i64, int64_t idx) {
    return is_i64 ? ((const int64_t *)offs)[idx] : (int64_t)((const int32_t *)offs)[idx];
}

static void *bfd_plan_worker(void *arg) {
    BfdHandle *h = (BfdHandle *)arg;
    int32_t S = h->seq_length;
    int32_t n_l1 = (S + 64) >> 6;
    int32_t n_l0 = (n_l1 + 63) >> 6;
    uint64_t *l1 = (uint64_t *)malloc((size_t)n_l1 * sizeof(uint64_t));
    uint64_t *l0 = (uint64_t *)malloc((size_t)n_l0 * sizeof(uint64_t));
    int32_t *cnt = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    int32_t *q_head = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    int32_t *q_tail = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    if (!l1 || !l0 || !cnt || !q_head || !q_tail) {
        free(l1); free(l0); free(cnt); free(q_head); free(q_tail);
        __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&h->error_code, __ATOMIC_RELAXED) != 0) break;
        int b = __atomic_fetch_add(&h->next_batch, 1, __ATOMIC_RELAXED);
        if (b >= h->n_batches) break;
        int64_t rs = (int64_t)b * h->batch_rows;
        int64_t re = rs + h->batch_rows;
        if (re > h->total_rows) re = h->total_rows;

        /* Count fragments in this batch */
        int32_t nf = 0;
        for (int64_t r = rs; r < re; r++) {
            int64_t o0 = get_off(h->first_offs, h->first_offs_is_i64, h->base_row_off + r);
            int64_t o1 = get_off(h->first_offs, h->first_offs_is_i64, h->base_row_off + r + 1);
            int64_t len = o1 - o0;
            if (len <= 0) continue;
            if (h->overflow_split) nf += (int32_t)((len + S - 1) / S);
            else nf += 1;
        }
        BfdBatchRes *br = &h->batches[b];
        if (nf == 0) continue;

        int64_t *fstarts = (int64_t *)malloc((size_t)nf * sizeof(int64_t));
        int32_t *flens = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *sids = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *q_next = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *b_fhead = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *b_ftail = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *f_next = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *b_tlen = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *b_fcnt = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        if (!fstarts || !flens || !sids || !q_next || !b_fhead || !b_ftail || !f_next || !b_tlen || !b_fcnt) {
            free(fstarts); free(flens); free(sids); free(q_next);
            free(b_fhead); free(b_ftail); free(f_next); free(b_tlen); free(b_fcnt);
            __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
            break;
        }

        /* Materialize fragment spans */
        int32_t fi = 0;
        memset(cnt, 0, (size_t)(S + 1) * sizeof(int32_t));
        for (int64_t r = rs; r < re; r++) {
            int64_t o0 = get_off(h->first_offs, h->first_offs_is_i64, h->base_row_off + r);
            int64_t o1 = get_off(h->first_offs, h->first_offs_is_i64, h->base_row_off + r + 1);
            int64_t len = o1 - o0;
            if (len <= 0) continue;
            if (h->overflow_split) {
                int64_t pos = o0;
                int64_t rem = len;
                while (rem > 0) {
                    int32_t fl = (rem > S) ? S : (int32_t)rem;
                    fstarts[fi] = pos;
                    flens[fi] = fl;
                    cnt[fl]++;
                    fi++;
                    pos += fl;
                    rem -= fl;
                }
            } else {
                int32_t fl = (len > S) ? S : (int32_t)len;
                fstarts[fi] = o0;
                flens[fi] = fl;
                cnt[fl]++;
                fi++;
            }
        }

        /* Stable descending counting sort */
        int32_t acc = 0;
        for (int32_t L = S; L >= 1; L--) {
            int32_t c = cnt[L];
            cnt[L] = acc;
            acc += c;
        }
        for (int32_t i = 0; i < nf; i++) {
            sids[cnt[flens[i]]++] = i;
        }

        /* 2-level bitmask BFD binning */
        memset(l1, 0, (size_t)n_l1 * sizeof(uint64_t));
        memset(l0, 0, (size_t)n_l0 * sizeof(uint64_t));
        memset(q_head, -1, (size_t)(S + 1) * sizeof(int32_t));
        /* Set sentinel bit at S */
        l1[S >> 6] |= 1ULL << (S & 63);
        l0[(S >> 6) >> 6] |= 1ULL << ((S >> 6) & 63);

        int32_t n_bins = 0;
        for (int32_t k = 0; k < nf; k++) {
            int32_t fid = sids[k];
            int32_t L = flens[fid];
            /* Find smallest set bit >= L */
            int32_t w = L >> 6;
            uint64_t m1 = l1[w] & (~0ULL << (L & 63));
            int32_t space;
            if (m1) {
                space = (w << 6) + __builtin_ctzll(m1);
            } else {
                int32_t w2 = w + 1;
                int32_t g = w2 >> 6;
                uint64_t m0 = l0[g] & (~0ULL << (w2 & 63));
                while (!m0) {
                    g++;
                    m0 = l0[g];
                }
                int32_t nw = (g << 6) + __builtin_ctzll(m0);
                space = (nw << 6) + __builtin_ctzll(l1[nw]);
            }

            int32_t bid;
            if (space < S) {
                bid = q_head[space];
                int32_t nxt = q_next[bid];
                q_head[space] = nxt;
                if (nxt < 0) {
                    int32_t sw = space >> 6;
                    l1[sw] &= ~(1ULL << (space & 63));
                    if (l1[sw] == 0) {
                        l0[sw >> 6] &= ~(1ULL << (sw & 63));
                    }
                }
                b_tlen[bid] += L;
                b_fcnt[bid] += 1;
                f_next[b_ftail[bid]] = fid;
                b_ftail[bid] = fid;
                f_next[fid] = -1;
            } else {
                bid = n_bins++;
                b_tlen[bid] = L;
                b_fcnt[bid] = 1;
                b_fhead[bid] = fid;
                b_ftail[bid] = fid;
                f_next[fid] = -1;
            }

            int32_t rem = space - L;
            if (rem > 0) {
                q_next[bid] = -1;
                if (q_head[rem] < 0) {
                    q_head[rem] = bid;
                    q_tail[rem] = bid;
                    int32_t rw = rem >> 6;
                    l1[rw] |= 1ULL << (rem & 63);
                    l0[rw >> 6] |= 1ULL << (rw & 63);
                } else {
                    q_next[q_tail[rem]] = bid;
                    q_tail[rem] = bid;
                }
            }
        }

        /* Flatten per-bin fragment permutation in bin order */
        int32_t *perm = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *out_bt = (int32_t *)malloc((size_t)n_bins * sizeof(int32_t));
        int32_t *out_bf = (int32_t *)malloc((size_t)n_bins * sizeof(int32_t));
        if (!perm || !out_bt || !out_bf) {
            free(perm); free(out_bt); free(out_bf);
            free(fstarts); free(flens); free(sids); free(q_next);
            free(b_fhead); free(b_ftail); free(f_next); free(b_tlen); free(b_fcnt);
            __atomic_store_n(&h->error_code, -1, __ATOMIC_RELAXED);
            break;
        }
        int32_t pi = 0;
        int64_t btoks = 0;
        for (int32_t bid = 0; bid < n_bins; bid++) {
            out_bt[bid] = b_tlen[bid];
            out_bf[bid] = b_fcnt[bid];
            btoks += b_tlen[bid];
            for (int32_t cur = b_fhead[bid]; cur >= 0; cur = f_next[cur]) {
                perm[pi++] = cur;
            }
        }

        free(sids); free(q_next); free(b_fhead); free(b_ftail); free(f_next); free(b_tlen); free(b_fcnt);
        br->frag_starts = fstarts;
        br->frag_lens = flens;
        br->perm = perm;
        br->bin_tok_lens = out_bt;
        br->bin_frag_cnts = out_bf;
        br->n_bins = n_bins;
        br->n_frags = nf;
        br->n_toks = btoks;
    }

    free(l1); free(l0); free(cnt); free(q_head); free(q_tail);
    return NULL;
}

void *halo_bfd_plan(
    const void *first_offs,
    int32_t first_offs_is_i64,
    int64_t base_row_off,
    int64_t total_rows,
    int32_t batch_rows,
    int32_t seq_length,
    int32_t overflow_split,
    int32_t num_threads,
    int32_t *out_total_bins,
    int32_t *out_total_frags,
    int64_t *out_total_toks
) {
    if (seq_length <= 0 || seq_length > 65536 || batch_rows <= 0 || total_rows < 0) return NULL;
    BfdHandle *h = (BfdHandle *)calloc(1, sizeof(BfdHandle));
    if (!h) return NULL;
    h->first_offs = first_offs;
    h->first_offs_is_i64 = first_offs_is_i64;
    h->base_row_off = base_row_off;
    h->total_rows = total_rows;
    h->batch_rows = batch_rows;
    h->seq_length = seq_length;
    h->overflow_split = overflow_split;
    h->n_batches = (int32_t)((total_rows + batch_rows - 1) / batch_rows);
    if (h->n_batches == 0) {
        *out_total_bins = 0;
        *out_total_frags = 0;
        *out_total_toks = 0;
        return h;
    }
    h->batches = (BfdBatchRes *)calloc((size_t)h->n_batches, sizeof(BfdBatchRes));
    if (!h->batches) { free_bfd_handle(h); return NULL; }

    if (num_threads < 1) num_threads = 1;
    if (num_threads > h->n_batches) num_threads = h->n_batches;
    if (num_threads > 64) num_threads = 64;
    if (num_threads == 1) {
        bfd_plan_worker(h);
    } else {
        pthread_t threads[64];
        for (int t = 1; t < num_threads; t++) {
            pthread_create(&threads[t], NULL, bfd_plan_worker, h);
        }
        bfd_plan_worker(h);
        for (int t = 1; t < num_threads; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    if (h->error_code != 0) { free_bfd_handle(h); return NULL; }

    int32_t tb = 0, tf = 0;
    int64_t tt = 0;
    for (int32_t b = 0; b < h->n_batches; b++) {
        h->batches[b].dest_bin_off = tb;
        h->batches[b].dest_frag_off = tf;
        h->batches[b].dest_tok_off = tt;
        tb += h->batches[b].n_bins;
        tf += h->batches[b].n_frags;
        tt += h->batches[b].n_toks;
    }
    *out_total_bins = tb;
    *out_total_frags = tf;
    *out_total_toks = tt;
    return h;
}

typedef struct {
    BfdHandle *h;
    int32_t num_cols;
    const uint8_t **col_src_vals;
    uint8_t **col_dst_vals;
    void **col_dst_offs;
    const int32_t *col_elem_sizes;
    const int32_t *col_offs_is_i64;
    int32_t *seq_offs_dst;
    void *seq_lens_dst;
    int32_t seq_lens_is_i64;
    int32_t next_batch;
} BfdMatCtx;

static void *bfd_mat_worker(void *arg) {
    BfdMatCtx *ctx = (BfdMatCtx *)arg;
    BfdHandle *h = ctx->h;
    for (;;) {
        int b = __atomic_fetch_add(&ctx->next_batch, 1, __ATOMIC_RELAXED);
        if (b >= h->n_batches) break;
        const BfdBatchRes *br = &h->batches[b];
        if (br->n_bins == 0) continue;

        /* Write seq_offsets and seq_lengths */
        int32_t *so = ctx->seq_offs_dst + br->dest_bin_off;
        int32_t fpos = br->dest_frag_off;
        for (int32_t i = 0; i < br->n_bins; i++) {
            so[i] = fpos;
            fpos += br->bin_frag_cnts[i];
        }
        if (ctx->seq_lens_is_i64) {
            int64_t *sl = (int64_t *)ctx->seq_lens_dst + br->dest_frag_off;
            for (int32_t i = 0; i < br->n_frags; i++) sl[i] = (int64_t)br->frag_lens[br->perm[i]];
        } else {
            int32_t *sl = (int32_t *)ctx->seq_lens_dst + br->dest_frag_off;
            for (int32_t i = 0; i < br->n_frags; i++) sl[i] = br->frag_lens[br->perm[i]];
        }

        /* Write each column's offsets and memcpy fragment values */
        for (int32_t c = 0; c < ctx->num_cols; c++) {
            int64_t tpos = br->dest_tok_off;
            if (ctx->col_offs_is_i64[c]) {
                int64_t *co = (int64_t *)ctx->col_dst_offs[c] + br->dest_bin_off;
                for (int32_t i = 0; i < br->n_bins; i++) {
                    co[i] = tpos;
                    tpos += br->bin_tok_lens[i];
                }
            } else {
                int32_t *co = (int32_t *)ctx->col_dst_offs[c] + br->dest_bin_off;
                for (int32_t i = 0; i < br->n_bins; i++) {
                    co[i] = (int32_t)tpos;
                    tpos += br->bin_tok_lens[i];
                }
            }
            size_t es = (size_t)ctx->col_elem_sizes[c];
            const uint8_t *src = ctx->col_src_vals[c];
            uint8_t *dst = ctx->col_dst_vals[c] + (size_t)br->dest_tok_off * es;
            for (int32_t i = 0; i < br->n_frags; i++) {
                int32_t fid = br->perm[i];
                size_t nbytes = (size_t)br->frag_lens[fid] * es;
                memcpy(dst, src + (size_t)br->frag_starts[fid] * es, nbytes);
                dst += nbytes;
            }
        }
    }
    return NULL;
}

void halo_bfd_materialize(
    void *handle,
    int32_t num_cols,
    const uintptr_t *col_src_vals,
    const uintptr_t *col_dst_vals,
    const uintptr_t *col_dst_offs,
    const int32_t *col_elem_sizes,
    const int32_t *col_offs_is_i64,
    int32_t *seq_offs_dst,
    void *seq_lens_dst,
    int32_t seq_lens_is_i64,
    int32_t total_bins,
    int32_t total_frags,
    int64_t total_toks,
    int32_t num_threads
) {
    BfdHandle *h = (BfdHandle *)handle;
    if (!h) return;
    if (seq_offs_dst && num_cols > 0) {
        seq_offs_dst[total_bins] = total_frags;
        for (int32_t c = 0; c < num_cols; c++) {
            if (col_offs_is_i64[c]) ((int64_t *)col_dst_offs[c])[total_bins] = total_toks;
            else ((int32_t *)col_dst_offs[c])[total_bins] = (int32_t)total_toks;
        }
        if (h->n_batches > 0 && total_bins > 0) {
            if (num_threads < 1) num_threads = 1;
            if (num_threads > h->n_batches) num_threads = h->n_batches;
            if (num_threads > 64) num_threads = 64;
            BfdMatCtx ctx = {
                h,
                num_cols,
                (const uint8_t **)col_src_vals,
                (uint8_t **)col_dst_vals,
                (void **)col_dst_offs,
                col_elem_sizes,
                col_offs_is_i64,
                seq_offs_dst,
                seq_lens_dst,
                seq_lens_is_i64,
                0,
            };
            if (num_threads == 1) {
                bfd_mat_worker(&ctx);
            } else {
                pthread_t threads[64];
                for (int t = 1; t < num_threads; t++) {
                    pthread_create(&threads[t], NULL, bfd_mat_worker, &ctx);
                }
                bfd_mat_worker(&ctx);
                for (int t = 1; t < num_threads; t++) {
                    pthread_join(threads[t], NULL);
                }
            }
        }
    }
    free_bfd_handle(h);
}
"""

_lib_lock = threading.Lock()
_lib_loaded = False
_lib_instance: ctypes.CDLL | None = None
_bmp_cls_table_cache: bytes | None = None


def build_safe_bmp_cls_table() -> bytes:
    """Build a 64 KiB BMP Unicode class table covering frozen Latin/Greek/Cyrillic/punctuation/symbol codepoints.

    Only codepoints whose Unicode General Category has been frozen since Unicode 3.0 (and excluding ``\\p{M}``
    combining marks, ``\\p{Lm}``/``\\p{Lo}``, and non-ASCII whitespace) are mapped; every other codepoint maps to
    :data:`CLS_FALLBACK` and is routed cleanly through the Rust tokenizer via hard-bounded islands.
    """
    global _bmp_cls_table_cache
    if _bmp_cls_table_cache is not None:
        return _bmp_cls_table_cache

    tbl = bytearray(65536)
    # Safe frozen BMP blocks covering >95% of non-ASCII text in English/European web corpora.
    safe_ranges = (
        (0x00A1, 0x02B0),  # Latin-1 Supplement (excluding U+00A0 NBSP), Latin Extended-A/B, IPA Extensions
        (0x0386, 0x0500),  # Greek & Cyrillic
        (0x1E00, 0x1F00),  # Latin Extended Additional
        (0x2010, 0x2028),  # Hyphens, dashes, quotation marks, bullets, ellipsis
        (0x2030, 0x205F),  # Per-mille, primes, guillemets, punctuation
        (0x20A0, 0x20CF),  # Currency symbols (€, etc.)
        (0x2100, 0x27C0),  # Letterlike, Arrows, Math, Technical, Box/Geometric, Dingbats
        (0xFB00, 0xFB07),  # Alphabetic Presentation Forms ligatures (ﬁ, ﬂ, etc.)
    )
    for lo, hi in safe_ranges:
        for cp in range(lo, hi):
            ch = chr(cp)
            cat = unicodedata.category(ch)
            # Reject whitespace, control, format, marks, modifiers, other-letters, and unassigned codepoints.
            if cat == "Ll":
                tbl[cp] = CLS_LOWER
            elif cat in ("Lu", "Lt"):
                tbl[cp] = CLS_UPPER
            elif cat in ("Nd", "Nl", "No"):
                tbl[cp] = CLS_DIGIT
            elif cat[0] in ("P", "S") and not ch.isspace():
                tbl[cp] = CLS_PUNCT
    _bmp_cls_table_cache = bytes(tbl)
    return _bmp_cls_table_cache


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_sz = ctypes.c_size_t
    c_u8p = ctypes.c_void_p
    c_i32p = ctypes.POINTER(c_i32)
    c_i64p = ctypes.POINTER(c_i64)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    c_up = ctypes.POINTER(ctypes.c_size_t)

    lib.halo_hash_bytes_parallel.argtypes = [c_u8p, c_sz, c_i32, c_u64p]
    lib.halo_hash_bytes_parallel.restype = None

    lib.halo_parquet_col_prepare.argtypes = [
        c_u8p,
        c_sz,
        c_i64p,
        c_i64p,
        c_i32p,
        c_i32,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
        c_i64p,
    ]
    lib.halo_parquet_col_prepare.restype = c_vp

    lib.halo_parquet_col_materialize.argtypes = [c_vp, c_vp, c_u8p, c_i32, c_i32]
    lib.halo_parquet_col_materialize.restype = None

    lib.halo_bpe_model_load_json.argtypes = [c_u8p, c_sz, c_i32, c_i32, c_i32, c_u8p, c_u8p, c_i32p, c_i32]
    lib.halo_bpe_model_load_json.restype = c_vp

    lib.halo_bpe_model_free.argtypes = [c_vp]
    lib.halo_bpe_model_free.restype = None

    lib.halo_bpe_encode_start.argtypes = [
        c_vp,
        c_u8p,
        c_vp,
        c_u8p,
        c_i64,
        c_i32,
        c_vp,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32p,
        c_i32p,
    ]
    lib.halo_bpe_encode_start.restype = c_vp

    lib.halo_bpe_encode_get_patches.argtypes = [c_vp, c_i32p, c_i64p, c_i64p]
    lib.halo_bpe_encode_get_patches.restype = None

    lib.halo_bpe_encode_plan_patches.argtypes = [c_vp, c_vp, c_vp, c_i32p, c_i64p]
    lib.halo_bpe_encode_plan_patches.restype = c_i32

    lib.halo_bpe_encode_materialize_fused.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i64, c_i32]
    lib.halo_bpe_encode_materialize_fused.restype = None

    lib.halo_bfd_plan.argtypes = [c_vp, c_i32, c_i64, c_i64, c_i32, c_i32, c_i32, c_i32, c_i32p, c_i32p, c_i64p]
    lib.halo_bfd_plan.restype = c_vp

    lib.halo_bfd_materialize.argtypes = [
        c_vp,
        c_i32,
        c_up,
        c_up,
        c_up,
        c_i32p,
        c_i32p,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_i32,
        c_i64,
        c_i32,
    ]
    lib.halo_bfd_materialize.restype = None


_C_BPE_HEADER = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
"""

# Split into 5 independent C99 translation units so gcc compiles them concurrently in ~250-350 ms.
_C_SPLIT_MARKERS = (
    "/* =========================================================================\n * 3. L3-Resident Flat-Hash ByteLevel BPE Tokenizer Engine (16-Thread C99)",
    "/* Fast added-token presence check (exact match, zero false negatives). */",
    "typedef struct {\n    int32_t doc_local_idx;",
    "void halo_bpe_encode_get_patches(",
    "/* =========================================================================\n * 4. 16-Thread Parallel C99 Bitmask BFD Sequence Packer (Exact TRL Parity)",
)


def _split_c_units() -> tuple[tuple[str, str], ...]:
    i1 = _C_SOURCE.index(_C_SPLIT_MARKERS[0])
    i2 = _C_SOURCE.index(_C_SPLIT_MARKERS[1])
    i3 = _C_SOURCE.index(_C_SPLIT_MARKERS[2])
    i4 = _C_SOURCE.index(_C_SPLIT_MARKERS[3])
    i5 = _C_SOURCE.index(_C_SPLIT_MARKERS[4])
    bpe_defs_end = _C_SOURCE.index(
        "/* Minimal strict JSON helpers for parsing tokenizer.json vocab & merges cleanly */", i1
    )
    bpe_defs = _C_BPE_HEADER + _C_SOURCE[i1:bpe_defs_end]
    # Extract EncodeHandle / EncodeChunk / IslandRec struct definitions + free_encode_handle for the materialize unit.
    enc_structs_end = _C_SOURCE.index("static int push_island(", i3)
    enc_handle_start = _C_SOURCE.index("typedef struct {\n    const BpeModel *m;", i3)
    enc_handle_end = _C_SOURCE.index("static inline int is_valid_row(", enc_handle_start)
    i32vec_start = _C_SOURCE.index("typedef struct {\n    int32_t *data;", i2)
    i32vec_end = _C_SOURCE.index("static inline int i32vec_reserve(", i32vec_start)
    mat_defs = (
        _C_BPE_HEADER
        + _C_SOURCE[i1:bpe_defs_end]
        + _C_SOURCE[i32vec_start:i32vec_end]
        + _C_SOURCE[i3:enc_structs_end]
        + _C_SOURCE[enc_handle_start:enc_handle_end]
    )
    return (
        ("-O1", _C_SOURCE[:i1]),
        ("-O1", bpe_defs + _C_SOURCE[bpe_defs_end:i2]),
        ("-O1", bpe_defs + _C_SOURCE[i2:i4]),
        ("-O1", mat_defs + _C_SOURCE[i4:i5]),
        ("-O1", _C_BPE_HEADER + _C_SOURCE[i5:]),
    )


def _load_shared_library(so_path: str, tmp_dir: str) -> ctypes.CDLL:
    """Load a freshly compiled ``.so``, surviving ``noexec`` ``/tmp`` mounts (e.g. ``docker run --read-only --tmpfs /tmp``).

    Tries: (1) direct ``ctypes.CDLL(so_path)`` (zero overhead on normal executable ``/tmp``);
    (2) anonymous in-memory ``os.memfd_create`` → ``/proc/self/fd/<fd>`` (zero disk touch);
    (3) a self-deleting ``TemporaryDirectory`` on an alternate writable mount (``HALO_DATA_ROOT``,
    ``HF_HOME``, ``XDG_CACHE_HOME``, ``~``, ``/dev/shm``), immediately unlinked (zero persistent cache).
    """
    try:
        return ctypes.CDLL(so_path)
    except OSError as first_err:
        with open(so_path, "rb") as fh:
            so_bytes = fh.read()
        if hasattr(os, "memfd_create"):
            fd = -1
            try:
                fd = os.memfd_create("halo_native_data.so", 0)
                view = memoryview(so_bytes)
                written = 0
                while written < len(view):
                    written += os.write(fd, view[written:])
                return ctypes.CDLL(f"/proc/self/fd/{fd}")
            except OSError:
                pass
            finally:
                if fd >= 0:
                    os.close(fd)
        try:
            tmp_dev = os.stat(tmp_dir).st_dev
        except OSError:
            tmp_dev = None
        candidates = [
            env_str("HALO_DATA_ROOT"),
            os.environ.get("HF_HOME"),
            os.environ.get("XDG_CACHE_HOME"),
            os.path.expanduser("~"),
            "/dev/shm",
        ]
        seen_devs: set[int] = set() if tmp_dev is None else {tmp_dev}
        for cand in candidates:
            if not cand or not os.path.isdir(cand):
                continue
            try:
                dev = os.stat(cand).st_dev
            except OSError:
                continue
            if dev in seen_devs:
                continue
            seen_devs.add(dev)
            try:
                with tempfile.TemporaryDirectory(prefix="halo_native_", dir=cand) as exec_tmp:
                    dst = os.path.join(exec_tmp, "halo_native_data.so")
                    with open(dst, "wb") as out_fh:
                        out_fh.write(so_bytes)
                    return ctypes.CDLL(dst)
            except OSError:
                continue
        raise first_err


def get_native_lib() -> ctypes.CDLL | None:
    """Compile (once per process) and return the C99 acceleration library, or ``None`` if unavailable."""
    global _lib_loaded, _lib_instance
    if _lib_loaded:
        return _lib_instance
    with _lib_lock:
        if _lib_loaded:
            return _lib_instance
        _lib_loaded = True
        if env_flag("HALO_DISABLE_NATIVE_DATA"):
            logger.info(
                "Native C99 data kernels disabled via HALO_DISABLE_NATIVE_DATA; using Python/PyArrow fallback."
            )
            return None
        if sys.platform != "linux":
            logger.info("Native C99 data kernels unavailable on %s; using Python/PyArrow fallback.", sys.platform)
            return None
        cc = shutil.which("gcc") or shutil.which("cc")
        if cc is None:
            logger.info("Native C99 data kernels unavailable (no gcc/cc found); using Python/PyArrow fallback.")
            return None
        t0 = time.perf_counter()
        try:
            units = _split_c_units()
            with tempfile.TemporaryDirectory(prefix="halo_native_") as tmp:
                obj_paths: list[str] = []
                compile_jobs: list[tuple[str, str, str]] = []
                for idx, (opt_flag, code) in enumerate(units):
                    sp = os.path.join(tmp, f"u{idx}.c")
                    op = os.path.join(tmp, f"u{idx}.o")
                    with open(sp, "w", encoding="utf-8") as fh:
                        fh.write(code)
                    compile_jobs.append((opt_flag, sp, op))
                    obj_paths.append(op)

                def _compile_one(job: tuple[str, str, str]) -> None:
                    opt_flag, sp, op = job
                    subprocess.run(
                        [cc, opt_flag, "-c", "-fPIC", "-pthread", sp, "-o", op],
                        check=True,
                        capture_output=True,
                    )

                with ThreadPoolExecutor(max_workers=len(compile_jobs)) as pool:
                    list(pool.map(_compile_one, compile_jobs))

                so_path = os.path.join(tmp, "halo_native_data.so")
                subprocess.run(
                    [cc, "-shared", "-pthread", *obj_paths, "-o", so_path],
                    check=True,
                    capture_output=True,
                )
                lib = _load_shared_library(so_path, tmp)
                _configure_signatures(lib)
                _lib_instance = lib
                logger.info(
                    "Compiled native C99 data kernels in %.0f ms (%s).",
                    (time.perf_counter() - t0) * 1000.0,
                    os.path.basename(cc),
                )
        except Exception as exc:
            logger.warning("Native C99 data kernel compilation failed (%s); using Python/PyArrow fallback.", exc)
            _lib_instance = None
        return _lib_instance


def effective_native_threads(requested: int | None = None) -> int:
    """Thread count capped strictly to this process's CPU affinity mask so pinned CPUs are never oversubscribed."""
    try:
        allowed = len(os.sched_getaffinity(0))
    except AttributeError:
        allowed = os.cpu_count() or 1
    if requested is None or requested <= 0:
        return max(1, allowed)
    return max(1, min(requested, allowed))


def start_native_compile_async() -> threading.Thread | None:
    """Kick off background compilation of the C99 library (must be joined before process exit)."""
    if _lib_loaded or env_flag("HALO_DISABLE_NATIVE_DATA") or sys.platform != "linux":
        return None
    t = threading.Thread(target=get_native_lib, daemon=True)
    t.start()
    return t


class NativeBpeModel:
    """RAII wrapper around a compiled C99 ``BpeModel`` handle."""

    def __init__(self, lib: ctypes.CDLL, handle: int, pattern_id: int, enable_bmp: bool) -> None:
        self.lib = lib
        self.handle = handle
        self.pattern_id = pattern_id
        self.enable_bmp = enable_bmp

    def __del__(self) -> None:
        handle = getattr(self, "handle", None)
        if handle:
            self.handle = None
            with contextlib.suppress(Exception):
                self.lib.halo_bpe_model_free(handle)


def build_native_bpe_model(
    json_bytes: bytes,
    *,
    ignore_merges: bool,
    pattern_id: int,
    enable_bmp: bool,
    added_contents: list[str],
) -> NativeBpeModel | None:
    """Build a :class:`NativeBpeModel` directly from serialized HuggingFace ``tokenizer.json`` bytes."""
    lib = get_native_lib()
    if lib is None:
        return None
    bmp_table = build_safe_bmp_cls_table() if enable_bmp else None
    added_parts = [s.encode("utf-8") for s in added_contents if s]
    added_blob = b"".join(added_parts)
    offs = (ctypes.c_int32 * (len(added_parts) + 1))()
    pos = 0
    for i, part in enumerate(added_parts):
        offs[i] = pos
        pos += len(part)
    offs[len(added_parts)] = pos

    json_arr = np.frombuffer(json_bytes, dtype=np.uint8)
    bmp_arr = np.frombuffer(bmp_table, dtype=np.uint8) if bmp_table is not None else None
    added_arr = np.frombuffer(added_blob, dtype=np.uint8) if added_parts else None

    handle = lib.halo_bpe_model_load_json(
        json_arr.ctypes.data if len(json_arr) else None,
        len(json_bytes),
        1 if ignore_merges else 0,
        pattern_id,
        1 if enable_bmp else 0,
        bmp_arr.ctypes.data if bmp_arr is not None else None,
        added_arr.ctypes.data if added_arr is not None else None,
        offs if added_parts else None,
        len(added_parts),
    )
    if not handle:
        return None
    return NativeBpeModel(lib, handle, pattern_id, enable_bmp)


def native_hash_buffer(addr: int, size: int, num_threads: int | None = None) -> str | None:
    """Compute a deterministic 128-bit hex content digest of a raw memory buffer in parallel."""
    lib = get_native_lib()
    if lib is None:
        return None
    out = (ctypes.c_uint64 * 2)()
    lib.halo_hash_bytes_parallel(addr, size, effective_native_threads(num_threads), out)
    return f"{out[0]:016x}{out[1]:016x}"
