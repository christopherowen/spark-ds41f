/* SPDX-License-Identifier: Apache-2.0
 *
 * Packed tiles. A byte of the tiles holds two 4-bit codes, and every 16 bytes are 32 weights
 * of one row with one scale. Such a block names one of PACKED_TABLES prefix codes for its bytes,
 * the one that makes it shortest; a code is at most PACKED_BITS long.
 *
 * A packed piece, for its chunks of PACKED_CHUNK plain bytes: the bits of the shortest chunk
 * (32 bits); for every group of PACKED_GROUP chunks the bit where it begins (32); for every
 * chunk the names of its eight blocks (16) and how many bits it is longer than the shortest
 * one (8); then the codes, each with its first bit lowest. Reading a chunk alone therefore
 * takes the sum of at most PACKED_GROUP - 1 lengths. The tables are the same for a whole file:
 * the next PACKED_BITS bits give the plain byte (low 8 bits of the entry) and the length of
 * its code (high 8). */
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
#define PACKED_GROUP 32u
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

typedef struct {
    size_t chunks, firsts, names, longer, codes; /* where each part begins */
} packed_parts_t;

static packed_parts_t packed_parts(size_t nbytes) {
    size_t chunks = nbytes / PACKED_CHUNK, groups = (chunks + PACKED_GROUP - 1u) / PACKED_GROUP;
    size_t names = 4u + 4u * groups, longer = names + 2u * chunks;
    return (packed_parts_t){chunks, 4u, names, longer, longer + (chunks + 3u) / 4u * 4u};
}

/* Pack nbytes, a multiple of 4 * PACKED_CHUNK, into dst. Returns the bytes used, or 0 when they
 * are more than room or the lengths of the chunks are too different. */
static size_t pack_piece(
    const packed_codes_t *c, const uint8_t *src, size_t nbytes, uint8_t *dst, size_t room
) {
    packed_parts_t part = packed_parts(nbytes);
    uint32_t *firsts = (uint32_t *)(void *)(dst + part.firsts);
    uint16_t *names = (uint16_t *)(void *)(dst + part.names);
    uint32_t shortest = UINT32_MAX, longest = 0;
    if (part.codes >= room) return 0;
    for (int pass = 0; pass < 2; pass++) { /* the shortest chunk, then the rest */
        uint64_t held = 0, pos = 0;
        unsigned bits = 0;
        size_t out = part.codes;
        for (size_t i = 0; i < part.chunks; i++) {
            const uint8_t *chunk = src + i * PACKED_CHUNK;
            uint32_t name = names[i], size = 0;
            if (pass == 1 && i % PACKED_GROUP == 0u) firsts[i / PACKED_GROUP] = (uint32_t)pos;
            if (pass == 1 && out + PACKED_CHUNK * PACKED_BITS / 8u + 16u > room) return 0;
            for (unsigned b = 0; b < PACKED_CHUNK / 16u; b++) {
                const uint8_t *block = chunk + b * 16u;
                if (pass == 0) {
                    uint64_t sums = 0;
                    unsigned best = 0;
                    if (b == 0u) name = 0;
                    for (unsigned k = 0; k < 16u; k++) sums += c->lens[block[k]];
                    for (unsigned t = 1; t < PACKED_TABLES; t++) {
                        if (((sums >> (16u * t)) & 0xFFFFu) < ((sums >> (16u * best)) & 0xFFFFu)) best = t;
                    }
                    name |= best << (2u * b);
                    size += (uint32_t)((sums >> (16u * best)) & 0xFFFFu);
                    continue;
                }
                const uint16_t *code = c->code[(name >> (2u * b)) & 3u];
                const uint8_t *len = c->len[(name >> (2u * b)) & 3u];
                for (unsigned k = 0; k < 16u; k++) {
                    held |= (uint64_t)code[block[k]] << bits;
                    bits += len[block[k]];
                    size += len[block[k]];
                    if (bits >= 32u) {
                        uint32_t word = (uint32_t)held;
                        memcpy(dst + out, &word, 4u);
                        out += 4u;
                        held >>= 32;
                        bits -= 32u;
                    }
                }
            }
            if (pass == 0) {
                names[i] = (uint16_t)name;
                if (size < shortest) shortest = size;
                if (size > longest) longest = size;
            } else {
                dst[part.longer + i] = (uint8_t)(size - shortest);
                pos += size;
            }
        }
        if (pass == 0 && longest - shortest > 0xFFu) return 0;
        if (pass == 1) {
            memcpy(dst, &shortest, 4u);
            memcpy(dst + out, &held, 8u); /* the rest, and the word that unpacking reads ahead */
            return out + 8u;
        }
    }
    return 0;
}

/* The plain bytes of a packed piece. src has 8 readable bytes behind it. A packed piece is at
 * least a page smaller than its nbytes plain ones; a damaged one gives wrong bytes, but no chunk
 * of it is looked for behind the nbytes. */
static void unpack_piece(const uint16_t *entries, const uint8_t *src, uint8_t *dst, size_t nbytes) {
    packed_parts_t part = packed_parts(nbytes);
    const uint16_t *names = (const uint16_t *)(const void *)(src + part.names);
    const uint8_t *codes = src + part.codes;
    const uint64_t mask = (1u << PACKED_BITS) - 1u;
    const uint64_t last = nbytes > part.codes + PACKED_PAGE ? 8u * (nbytes - part.codes - PACKED_PAGE) : 0u;
    uint64_t at = 0;
    for (size_t i = 0; i < part.chunks; i++) {
        if (at > last) at = last;
        for (unsigned b = 0; b < PACKED_CHUNK / 16u; b++) {
            const uint16_t *table = entries + (((names[i] >> (2u * b)) & 3u) << PACKED_BITS);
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
