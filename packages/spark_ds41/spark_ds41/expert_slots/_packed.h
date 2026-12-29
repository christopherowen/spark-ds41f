/* SPDX-License-Identifier: Apache-2.0
 *
 * Packed tiles. A byte of the tiles holds two 4-bit codes, and every 16 bytes are 32 weights
 * of one row with one scale. Such a block names one of PACKED_TABLES prefix codes for its bytes,
 * the one that makes it shortest; a code is at most PACKED_BITS long.
 *
 * A packed piece: for every PACKED_CHUNK plain bytes a head (the names of its eight blocks in
 * the low 16 bits, where it begins in the high 16, counted in bits from the start of its
 * group), for every group of PACKED_GROUP chunks where that begins, then the codes, each with
 * its first bit lowest. The tables are the same for a whole file: the next PACKED_BITS bits
 * give the plain byte (low 8 bits of the entry) and the length of its code (high 8). */
#ifndef SPARK_DS41_PACKED_H
#define SPARK_DS41_PACKED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define PACKED_TABLES 4u
#define PACKED_BITS 12u
#define PACKED_ENTRIES (PACKED_TABLES << PACKED_BITS)
#define PACKED_CHUNK 128u
#define PACKED_GROUP 64u
#define PACKED_PAGE 4096u

typedef struct {
    uint16_t code[PACKED_TABLES][256];
    uint8_t len[PACKED_TABLES][256];
    uint64_t lens[256]; /* of the four tables, 16 bits each */
} packed_codes_t;

/* The two zeros of the 4-bit codes, +0 (0) and -0 (8), both as +0. */
static inline uint8_t one_zero(uint8_t two) {
    if ((two & 0x0Fu) == 0x08u) two &= 0xF0u;
    if ((two & 0xF0u) == 0x80u) two &= 0x0Fu;
    return two;
}

/* What pack_piece needs, from the tables. False when a byte has no code. */
static bool packed_codes(packed_codes_t *c, const uint16_t *entries, bool only_one_zero) {
    memset(c, 0, sizeof(*c));
    for (unsigned t = 0; t < PACKED_TABLES; t++) {
        for (unsigned w = 1u << PACKED_BITS; w-- > 0u;) {
            uint16_t entry = entries[(t << PACKED_BITS) | w];
            c->code[t][entry & 0xFFu] = (uint16_t)w;
            c->len[t][entry & 0xFFu] = (uint8_t)(entry >> 8);
        }
        for (unsigned s = 256u; only_one_zero && s-- > 0u;) {
            unsigned same = one_zero((uint8_t)s);
            c->code[t][s] = c->code[t][same];
            c->len[t][s] = c->len[t][same];
        }
        for (unsigned s = 0; s < 256u; s++) {
            if (c->len[t][s] == 0u || c->len[t][s] > PACKED_BITS) return false;
            c->lens[s] |= (uint64_t)c->len[t][s] << (16u * t);
        }
    }
    return true;
}

/* Pack nbytes, a multiple of PACKED_CHUNK, into dst. Returns the bytes used, or 0 when they
 * are more than room. */
static size_t pack_piece(
    const packed_codes_t *c, const uint8_t *src, size_t nbytes, uint8_t *dst, size_t room
) {
    size_t chunks = nbytes / PACKED_CHUNK;
    size_t groups = (chunks + PACKED_GROUP - 1u) / PACKED_GROUP;
    size_t start = (chunks + groups) * 4u;
    uint32_t *heads = (uint32_t *)(void *)dst, *firsts = heads + chunks;
    uint64_t held = 0, pos = 0;
    unsigned bits = 0;
    size_t out = start;
    for (size_t i = 0; i < chunks; i++) {
        if (out + PACKED_CHUNK * PACKED_BITS / 8u + 16u > room) return 0;
        if (i % PACKED_GROUP == 0u) firsts[i / PACKED_GROUP] = (uint32_t)pos;
        uint64_t at = pos - firsts[i / PACKED_GROUP];
        if (at > 0xFFFFu) return 0;
        uint32_t head = (uint32_t)at << 16;
        for (unsigned b = 0; b < PACKED_CHUNK / 16u; b++) {
            const uint8_t *block = src + i * PACKED_CHUNK + b * 16u;
            uint64_t sums = 0;
            for (unsigned k = 0; k < 16u; k++) sums += c->lens[block[k]];
            unsigned best = 0;
            for (unsigned t = 1; t < PACKED_TABLES; t++) {
                if (((sums >> (16u * t)) & 0xFFFFu) < ((sums >> (16u * best)) & 0xFFFFu)) best = t;
            }
            head |= best << (2u * b);
            pos += (sums >> (16u * best)) & 0xFFFFu;
            for (unsigned k = 0; k < 16u; k++) {
                held |= (uint64_t)c->code[best][block[k]] << bits;
                bits += c->len[best][block[k]];
                if (bits >= 32u) {
                    uint32_t word = (uint32_t)held;
                    memcpy(dst + out, &word, 4u);
                    out += 4u;
                    held >>= 32;
                    bits -= 32u;
                }
            }
        }
        heads[i] = head;
    }
    memcpy(dst + out, &held, 8u); /* the rest, and the word that unpacking reads ahead */
    return out + 8u;
}

/* The plain bytes of a packed piece. src has 8 readable bytes behind it. */
static void unpack_piece(const uint16_t *entries, const uint8_t *src, uint8_t *dst, size_t nbytes) {
    size_t chunks = nbytes / PACKED_CHUNK;
    size_t groups = (chunks + PACKED_GROUP - 1u) / PACKED_GROUP;
    const uint32_t *heads = (const uint32_t *)(const void *)src, *firsts = heads + chunks;
    const uint8_t *codes = src + (chunks + groups) * 4u;
    const uint64_t mask = (1u << PACKED_BITS) - 1u;
    for (size_t i = 0; i < chunks; i++) {
        uint32_t head = heads[i];
        uint64_t at = (uint64_t)firsts[i / PACKED_GROUP] + (head >> 16);
        for (unsigned b = 0; b < PACKED_CHUNK / 16u; b++) {
            const uint16_t *table = entries + (((head >> (2u * b)) & 3u) << PACKED_BITS);
            for (unsigned k = 0; k < 4u; k++) {
                uint64_t w;
                memcpy(&w, codes + (at >> 3), 8u);
                w >>= at & 7u;
                uint32_t four = 0;
                for (unsigned m = 0; m < 4u; m++) {
                    uint16_t entry = table[w & mask];
                    four |= (uint32_t)(entry & 0xFFu) << (8u * m);
                    w >>= entry >> 8;
                    at += entry >> 8;
                }
                memcpy(dst, &four, 4u);
                dst += 4u;
            }
        }
    }
}

#endif
