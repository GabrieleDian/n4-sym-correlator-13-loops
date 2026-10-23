// gpu_rewrite GR-7 unit tests (GR7_PREREG.md §2d, G7-i): SHA-256 on the FIPS 180-2 vectors, and the residue pass's
// loop_<L>.idx reader on synthetic files -- a good index (a hit, a miss), digests not strictly increasing, a header
// sha256 that is not the packed file's digest region's, a packed file of another row count: each refused.
//   test_idx <scratch dir>
#include "res/res_api.h"
#include "res/sha256.h"
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

static std::string hex(const uint8_t *b, size_t n)
{
    std::string s;
    char t[3];
    for (size_t i = 0; i < n; i++) { snprintf(t, 3, "%02x", b[i]); s += t; }
    return s;
}

static int check(const char *what, bool ok, const std::string &detail = "")
{
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what, detail.empty() ? "" : ": ", detail.c_str());
    return ok ? 0 : 1;
}

static void put(std::vector<uint8_t> &o, const void *p, size_t n) { o.insert(o.end(), (const uint8_t *)p, (const uint8_t *)p + n); }

// a packed file of `digs` (graph order) and its index; `mut` 1 = swap two sorted rows, 2 = flip a header sha byte
static void write_pair(const std::string &dir, int L, const std::vector<std::vector<uint8_t>> &digs, int mut, int pk_rows)
{
    uint64_t n = digs.size(), loop = L, pn = pk_rows;
    std::vector<uint8_t> region;
    for (auto &d : digs) put(region, d.data(), 16);
    for (uint64_t k = n; k < pn; k++) { uint8_t z[16] = {0xEE}; put(region, z, 16); }
    std::vector<uint8_t> pk;
    put(pk, "PKLNZ001", 8); put(pk, &loop, 8); put(pk, &pn, 8);
    uint64_t sz[6] = {0, 0, 0, region.size(), 0, 0};
    put(pk, sz, 48); put(pk, region.data(), region.size());
    FILE *f = fopen((dir + "/loop_" + std::to_string(L) + ".pkl0").c_str(), "wb"); fwrite(pk.data(), 1, pk.size(), f); fclose(f);
    std::vector<uint64_t> order(n);
    for (uint64_t i = 0; i < n; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) { return memcmp(digs[a].data(), digs[b].data(), 16) < 0; });
    if (mut == 1) std::swap(order[0], order[1]);
    uint8_t sha[32];
    std::vector<uint8_t> own;
    for (auto &d : digs) put(own, d.data(), 16);
    res::sha256(own.data(), own.size(), sha);
    if (mut == 2) sha[5] ^= 1;
    std::vector<uint8_t> ix;
    put(ix, "PKIDX001", 8); put(ix, &loop, 8); put(ix, &n, 8); put(ix, sha, 32);
    for (auto o : order) put(ix, digs[o].data(), 16);
    for (auto o : order) put(ix, &o, 8);
    f = fopen((dir + "/loop_" + std::to_string(L) + ".idx").c_str(), "wb"); fwrite(ix.data(), 1, ix.size(), f); fclose(f);
}

static bool lookup(int L, const std::vector<uint8_t> &d, int64_t &row, std::string &err)
{
    std::vector<uint8_t> out;
    if (!res_native("index", L, d, out, err)) return false;
    memcpy(&row, out.data(), 8);
    return true;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: test_idx <scratch dir>\n"); return 2; }
    std::string dir = argv[1];
    mkdir(dir.c_str(), 0755);
    int bad = 0;
    uint8_t o[32];
    res::sha256(nullptr, 0, o);
    bad += check("sha256('')", hex(o, 32) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    res::sha256((const uint8_t *)"abc", 3, o);
    bad += check("sha256('abc')", hex(o, 32) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const char *m2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    res::sha256((const uint8_t *)m2, strlen(m2), o);
    bad += check("sha256(448 bits)", hex(o, 32) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    {
        std::vector<uint8_t> a(1000000, 'a');
        res::Sha256 s;
        for (size_t i = 0; i < a.size(); i += 777) s.update(&a[i], std::min<size_t>(777, a.size() - i));
        s.final(o);
        bad += check("sha256(10^6 x 'a', in pieces)", hex(o, 32) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }
    std::vector<std::vector<uint8_t>> digs;
    for (int i = 0; i < 5; i++) {
        std::vector<uint8_t> d(16);
        for (int k = 0; k < 16; k++) d[k] = (uint8_t)(37 * i * i + 11 * k + (i == 3 ? 200 : 0));
        digs.push_back(d);
    }
    res_configure("", dir);
    int64_t row = 0;
    std::string err;
    write_pair(dir, 3, digs, 0, 5);
    bool ok = lookup(3, digs[3], row, err);
    bad += check("a good index: a hit", ok && row == 3, ok ? "row " + std::to_string(row) : err);
    std::vector<uint8_t> miss(16, 0x7F);
    ok = lookup(3, miss, row, err);
    bad += check("a good index: a miss", ok && row == -1, ok ? "row " + std::to_string(row) : err);
    write_pair(dir, 4, digs, 1, 5);
    ok = lookup(4, digs[0], row, err);
    bad += check("unsorted digests refused", !ok && err.find("strictly increasing") != std::string::npos, err);
    write_pair(dir, 5, digs, 2, 5);
    ok = lookup(5, digs[0], row, err);
    bad += check("a wrongly bound index refused", !ok && err.find("is not bound") != std::string::npos, err);
    write_pair(dir, 6, digs, 0, 6);
    ok = lookup(6, digs[0], row, err);
    bad += check("a packed file of another row count refused", !ok && err.find("not a packed") != std::string::npos, err);
    printf("%s\n", bad ? "test_idx: FAIL" : "test_idx: all passed");
    return bad ? 1 : 0;
}
