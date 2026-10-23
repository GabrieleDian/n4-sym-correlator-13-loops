// gpu_rewrite (native/): the key hash of PLAN.md §3.2 (hash-only keys). A graph's or a fibre's identity is the
// 128-bit hash of its 192-byte map code. GR0_PREREG.md F7: MurmurHash3_x64_128 (Austin Appleby, public domain), seed
// 0, checked against the reference implementation (Python mmh3) in tests/; mode 1 is G-3's ad hoc mix, kept only so
// that the refactor can be checked byte for byte against G-3's outputs (G0-c). Exactness never rests on the hash
// alone: wherever two equal hashes meet with both codes in memory, the codes are compared (bulk.h).
#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

#define HASH_MURMUR3 0
#define HASH_LEGACY 1

HD inline uint64_t pl_rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
HD inline uint64_t pl_fmix64(uint64_t k)
{
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
    return k;
}
HD inline uint64_t pl_load64(const uint8_t *p)
{
    uint64_t w = 0;
    for (int t = 0; t < 8; t++) w |= (uint64_t)p[t] << (8 * t);
    return w;
}

// MurmurHash3_x64_128(key, len, seed) -> (h1, h2) as the reference returns them (mmh3.hash128 = h2 << 64 | h1)
HD inline void murmur3_128(const uint8_t *data, int len, uint32_t seed, uint64_t &out1, uint64_t &out2)
{
    const int nblocks = len / 16;
    uint64_t h1 = seed, h2 = seed;
    const uint64_t c1 = 0x87c37b91114253d5ull, c2 = 0x4cf5ad432745937full;
    for (int i = 0; i < nblocks; i++) {
        uint64_t k1 = pl_load64(data + 16 * i), k2 = pl_load64(data + 16 * i + 8);
        k1 *= c1; k1 = pl_rotl64(k1, 31); k1 *= c2; h1 ^= k1;
        h1 = pl_rotl64(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729;
        k2 *= c2; k2 = pl_rotl64(k2, 33); k2 *= c1; h2 ^= k2;
        h2 = pl_rotl64(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5;
    }
    const uint8_t *tail = data + 16 * nblocks;
    uint64_t k1 = 0, k2 = 0;
    switch (len & 15) {
    case 15: k2 ^= (uint64_t)tail[14] << 48; [[fallthrough]];
    case 14: k2 ^= (uint64_t)tail[13] << 40; [[fallthrough]];
    case 13: k2 ^= (uint64_t)tail[12] << 32; [[fallthrough]];
    case 12: k2 ^= (uint64_t)tail[11] << 24; [[fallthrough]];
    case 11: k2 ^= (uint64_t)tail[10] << 16; [[fallthrough]];
    case 10: k2 ^= (uint64_t)tail[9] << 8; [[fallthrough]];
    case 9:  k2 ^= (uint64_t)tail[8];
             k2 *= c2; k2 = pl_rotl64(k2, 33); k2 *= c1; h2 ^= k2; [[fallthrough]];
    case 8:  k1 ^= (uint64_t)tail[7] << 56; [[fallthrough]];
    case 7:  k1 ^= (uint64_t)tail[6] << 48; [[fallthrough]];
    case 6:  k1 ^= (uint64_t)tail[5] << 40; [[fallthrough]];
    case 5:  k1 ^= (uint64_t)tail[4] << 32; [[fallthrough]];
    case 4:  k1 ^= (uint64_t)tail[3] << 24; [[fallthrough]];
    case 3:  k1 ^= (uint64_t)tail[2] << 16; [[fallthrough]];
    case 2:  k1 ^= (uint64_t)tail[1] << 8; [[fallthrough]];
    case 1:  k1 ^= (uint64_t)tail[0];
             k1 *= c1; k1 = pl_rotl64(k1, 31); k1 *= c2; h1 ^= k1;
    }
    h1 ^= (uint64_t)len; h2 ^= (uint64_t)len;
    h1 += h2; h2 += h1;
    h1 = pl_fmix64(h1); h2 = pl_fmix64(h2);
    h1 += h2; h2 += h1;
    out1 = h1; out2 = h2;
}

// G-3's mix (gpu_feasibility/probes/g3/core.h hash128, 505597c), byte-identical, for G0-c only
HD inline void legacy_hash128(const uint8_t *b, int n, uint64_t &h1, uint64_t &h2)
{
    uint64_t a = 0x9E3779B97F4A7C15ull, z = 0xC2B2AE3D27D4EB4Full;
    for (int k = 0; k < n; k += 8) {
        uint64_t w = 0;
        for (int t = 0; t < 8; t++) w |= (uint64_t)b[k + t] << (8 * t);
        a ^= w; a *= 0xBF58476D1CE4E5B9ull; a ^= a >> 31;
        z += w * 0x94D049BB133111EBull; z ^= z >> 29; z *= 0xFF51AFD7ED558CCDull;
    }
    a ^= a >> 33; z ^= z >> 32;
    h1 = a; h2 = z;
}

// the key of a 192-byte code
HD inline void key128(const uint8_t *code, int mode, uint64_t &h1, uint64_t &h2)
{
    if (mode == HASH_LEGACY) legacy_hash128(code, 192, h1, h2);
    else murmur3_128(code, 192, 0, h1, h2);
}
