// gpu_rewrite GR-3b: BLAKE2b (RFC 7693), unkeyed, any digest length 1..64 -- production's cert_digest is
// hashlib.blake2b(pickle bytes, digest_size=16). Host code.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace res {

struct Blake2b {
    uint64_t h[8], t[2] = {0, 0};
    uint8_t b[128];
    size_t c = 0, outlen;
    static uint64_t rotr(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }
    static const uint64_t *iv()
    {
        static const uint64_t v[8] = {0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL, 0x3C6EF372FE94F82BULL,
                                      0xA54FF53A5F1D36F1ULL, 0x510E527FADE682D1ULL, 0x9B05688C2B3E6C1FULL,
                                      0x1F83D9ABFB41BD6BULL, 0x5BE0CD19137E2179ULL};
        return v;
    }
    void compress(bool last)
    {
        static const uint8_t sigma[12][16] = {
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
            {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
            {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
            {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
            {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};
        uint64_t v[16], m[16];
        for (int i = 0; i < 8; i++) { v[i] = h[i]; v[i + 8] = iv()[i]; }
        v[12] ^= t[0]; v[13] ^= t[1];
        if (last) v[14] = ~v[14];
        for (int i = 0; i < 16; i++) { uint64_t x = 0; for (int k = 7; k >= 0; k--) x = x << 8 | b[8 * i + k]; m[i] = x; }
        auto G = [&](int a, int bb, int cc, int d, uint64_t x, uint64_t y) {
            v[a] = v[a] + v[bb] + x; v[d] = rotr(v[d] ^ v[a], 32);
            v[cc] = v[cc] + v[d]; v[bb] = rotr(v[bb] ^ v[cc], 24);
            v[a] = v[a] + v[bb] + y; v[d] = rotr(v[d] ^ v[a], 16);
            v[cc] = v[cc] + v[d]; v[bb] = rotr(v[bb] ^ v[cc], 63); };
        for (int r = 0; r < 12; r++) {
            const uint8_t *s = sigma[r];
            G(0, 4, 8, 12, m[s[0]], m[s[1]]); G(1, 5, 9, 13, m[s[2]], m[s[3]]);
            G(2, 6, 10, 14, m[s[4]], m[s[5]]); G(3, 7, 11, 15, m[s[6]], m[s[7]]);
            G(0, 5, 10, 15, m[s[8]], m[s[9]]); G(1, 6, 11, 12, m[s[10]], m[s[11]]);
            G(2, 7, 8, 13, m[s[12]], m[s[13]]); G(3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
    }
    explicit Blake2b(size_t out) : outlen(out)
    {
        for (int i = 0; i < 8; i++) h[i] = iv()[i];
        h[0] ^= 0x01010000ULL ^ (uint64_t)outlen;          // no key, fanout 1, depth 1
    }
    void update(const uint8_t *in, size_t n)
    {
        for (size_t i = 0; i < n; i++) {
            if (c == 128) { t[0] += c; if (t[0] < c) t[1]++; compress(false); c = 0; }
            b[c++] = in[i];
        }
    }
    void final(uint8_t *out)
    {
        t[0] += c; if (t[0] < c) t[1]++;
        while (c < 128) b[c++] = 0;
        compress(true);
        for (size_t i = 0; i < outlen; i++) out[i] = (uint8_t)(h[i >> 3] >> (8 * (i & 7)));
    }
};

inline void blake2b(const uint8_t *in, size_t n, uint8_t *out, size_t outlen)
{
    Blake2b s(outlen);
    s.update(in, n);
    s.final(out);
}

}  // namespace res
