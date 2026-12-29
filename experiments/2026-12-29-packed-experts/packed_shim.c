#include <stdlib.h>
#include "_packed.h"
size_t pack(const uint16_t *e, int one, const uint8_t *s, size_t n, uint8_t *d, size_t room) { packed_codes_t c; if (!packed_codes(&c, e, one)) return 0; return pack_piece(&c, s, n, d, room); }
void unpack(const uint16_t *e, const uint8_t *s, uint8_t *d, size_t n) { unpack_piece(e, s, d, n); }
