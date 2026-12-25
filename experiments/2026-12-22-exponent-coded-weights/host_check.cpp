// CPU check of exponent_code.h: decodes a file written by check_code.py, taking
// the warp's 32 lanes one after another, and writes the weights in lane order.
#include "exponent_code.h"
#include <cstdio>
#include <cstring>
#include <vector>

template <typename T> static std::vector<T> read(FILE *f, size_t count) {
  std::vector<T> v(count);
  if (count && fread(v.data(), sizeof(T), count, f) != count) throw 1;
  return v;
}

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 2;
  const auto head = read<uint32_t>(in, 3);  // tiles, tail words, table
  const auto fixed = read<uint8_t>(in, size_t(head[0]) * 768);
  const auto offsets = read<uint32_t>(in, head[0]);
  const auto tail = read<uint32_t>(in, head[1]);
  for (uint32_t t = 0; t < head[0]; ++t) {
    const uint8_t *tile = &fixed[size_t(t) * 768];
    const uint32_t *words = &tail[offsets[t]];
    uint64_t tags[32];
    uint32_t start[33] = {0}, escaped[32] = {0}, result[32][8];
    for (int l = 0; l < 32; ++l) {
      memcpy(&tags[l], tile + 512 + 8 * l, 8);
      start[l + 1] = start[l] + exc::code_bits(tags[l]);
    }
    for (int l = 0; l < 32; ++l) {
      uint32_t nibbles[4];
      memcpy(nibbles, tile + 16 * l, 16);
      const uint32_t *at = words + (start[l] >> 5);
      uint64_t codes = exc::window(at[0], at[1], at[2], start[l] & 31), rest = tags[l];
      for (int i = 0; i < 8; ++i)
        result[l][i] = exc::decode4(nibbles[i >> 1] >> (16 * (i & 1)), rest, codes,
                                    head[2], escaped[l]);
    }
    uint32_t at = start[32];
    for (int l = 0; l < 32; ++l)
      for (int i = 0; i < 32; ++i)
        if ((escaped[l] >> i) & 1) {
          const uint32_t value = uint32_t(exc::window(words[at >> 5], words[(at >> 5) + 1], 0, at & 31)) & 15;
          result[l][i >> 2] |= value << (8 * (i & 3) + 3);
          at += 4;
        }
    if (fwrite(result, 1, 1024, out) != 1024) return 3;
  }
  return fclose(out) || fclose(in);
}
