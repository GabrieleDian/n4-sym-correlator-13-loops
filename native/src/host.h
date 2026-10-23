// gpu_rewrite GR-5 (GR5_PREREG.md): the host side of one node -- parallel host loops, a deterministic parallel sort,
// hash-sorted lookups, the chunk planner and its log, the device cap (a ballast allocation on the GPU build).
#pragma once
#include "bulk.h"
#include <omp.h>
#include <algorithm>
#include <map>
#include <string>
#include <vector>
#include <type_traits>
#include <cmath>
#include <cstdlib>
#include <cstdio>

// a parallel host loop (OpenMP in both builds)
template <class F> inline void hfor(long n, F f)
{
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) f(i);
}

// GR-8a (GR8A_PREREG.md §3): a vector of plain data that grows by realloc. glibc moves a large (mmapped) block with
// mremap, without copying, so a growing host table never holds two copies of itself. New elements are NOT initialised.
template <class T> struct PodVec {
    static_assert(std::is_trivially_copyable<T>::value, "PodVec holds plain data");
    T *p = nullptr;
    size_t n = 0, cap = 0;
    PodVec() = default;
    PodVec(const PodVec &) = delete;
    PodVec &operator=(const PodVec &) = delete;
    PodVec(PodVec &&o) noexcept : p(o.p), n(o.n), cap(o.cap) { o.p = nullptr; o.n = o.cap = 0; }
    PodVec &operator=(PodVec &&o) noexcept
    {
        if (this != &o) { free(p); p = o.p; n = o.n; cap = o.cap; o.p = nullptr; o.n = o.cap = 0; }
        return *this;
    }
    ~PodVec() { free(p); }
    void reserve(size_t c)
    {
        if (c <= cap) return;
        T *q = (T *)realloc(p, c * sizeof(T));
        if (!q) { fprintf(stderr, "refusal: out of memory growing a host table to %zu bytes\n", c * sizeof(T)); exit(3); }
        p = q; cap = c;
    }
    void resize(size_t m) { if (m > cap) reserve(std::max(m, cap + cap / 4)); n = m; }
    void assign(size_t m, const T &v) { resize(m); std::fill(p, p + m, v); }
    void push_back(const T &v) { if (n == cap) reserve(std::max<size_t>(16, cap + cap / 2)); p[n++] = v; }
    void clear() { n = 0; }
    void release() { free(p); p = nullptr; n = cap = 0; }
    void swap(PodVec &o) { std::swap(p, o.p); std::swap(n, o.n); std::swap(cap, o.cap); }
    T *data() { return p; }
    const T *data() const { return p; }
    size_t size() const { return n; }
    bool empty() const { return n == 0; }
    T &operator[](size_t i) { return p[i]; }
    const T &operator[](size_t i) const { return p[i]; }
    T *begin() { return p; }
    T *end() { return p + n; }
    const T *begin() const { return p; }
    const T *end() const { return p + n; }
    T &back() { return p[n - 1]; }
};

// A deterministic parallel sort: T contiguous slices sorted in parallel, then merged pairwise. With a comparator that
// is a total order on the elements present (every caller breaks ties by a unique index), the result is the sorted
// sequence, whatever the thread count. V: std::vector or PodVec (one temporary of the same size).
template <class V, class Less> inline void psort(V &v, Less less)
{
    long n = v.size();
    int nt = omp_get_max_threads();
    if (n < 100000 || nt < 2) { std::sort(v.begin(), v.end(), less); return; }
    int parts = 1;
    while (parts < nt && parts < 256) parts *= 2;
    std::vector<long> b(parts + 1);
    for (int p = 0; p <= parts; p++) b[p] = n * p / parts;
#pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < parts; p++) std::sort(v.begin() + b[p], v.begin() + b[p + 1], less);
    V tmp;
    tmp.resize(n);
    V *src = &v, *dst = &tmp;
    for (int w = 1; w < parts; w *= 2) {
#pragma omp parallel for schedule(dynamic, 1)
        for (int p = 0; p < parts; p += 2 * w) {
            long lo = b[p], mid = b[std::min(p + w, parts)], hi = b[std::min(p + 2 * w, parts)];
            std::merge(src->begin() + lo, src->begin() + mid, src->begin() + mid, src->begin() + hi, dst->begin() + lo, less);
        }
        std::swap(src, dst);
    }
    if (src != &v) v.swap(tmp);
}

// the first index i in [0, n) of a (h1, h2)-sorted pair of arrays with (h1[i], h2[i]) == (a, b), or -1
inline long hfind(const uint64_t *h1, const uint64_t *h2, long n, uint64_t a, uint64_t b)
{
    long lo = 0, hi = n;
    while (lo < hi) { long mid = (lo + hi) / 2; if (h1[mid] < a || (h1[mid] == a && h2[mid] < b)) lo = mid + 1; else hi = mid; }
    return lo < n && h1[lo] == a && h2[lo] == b ? lo : -1;
}

// the hash range of a test pass: q = floor(h1 * P / 2^64)
inline int hpass(uint64_t h1, int P) { return (int)(((unsigned __int128)h1 * (unsigned)P) >> 64); }

// ---------------------------------------------------------------- sizes
inline size_t parse_bytes(const std::string &s)
{
    char *e = nullptr;
    unsigned long long v = strtoull(s.c_str(), &e, 10);
    std::string u = e ? e : "";
    unsigned long long m = 1;
    if (u == "K" || u == "KiB") m = 1ull << 10;
    else if (u == "M" || u == "MiB") m = 1ull << 20;
    else if (u == "G" || u == "GiB") m = 1ull << 30;
    else if (u == "T" || u == "TiB") m = 1ull << 40;
    else if (!u.empty() && u != "B") { fprintf(stderr, "a size must be <integer>[B|KiB|MiB|GiB|TiB]: %s\n", s.c_str()); exit(2); }
    return (size_t)(v * m);
}

// ---------------------------------------------------------------- the chunk planner and its log
// per pass since the last flush: calls, chunks, items, the largest chunk, budget splits, and the most chunks one call took
struct PassLog { long calls = 0, chunks = 0, items = 0, max_items = 0, splits = 0, call_chunks = 0, max_call_chunks = 0; };
struct ChunkLog {
    size_t budget = 0;
    std::map<std::string, PassLog> cur;              // since the last flush
    size_t dev_peak = 0;                             // sampled device bytes in use (GPU: excluding the ballast)
    void chunk(const char *pass, long items)
    {
        PassLog &p = cur[pass];
        p.chunks++; p.items += items; p.max_items = std::max(p.max_items, items);
        p.call_chunks++; p.max_call_chunks = std::max(p.max_call_chunks, p.call_chunks);
    }
    void call(const char *pass) { PassLog &p = cur[pass]; p.calls++; p.call_chunks = 0; }
    void split(const char *pass) { cur[pass].splits++; }
};
inline ChunkLog &clog() { static ChunkLog c; return c; }

// items per chunk for a pass costing `per_item` device bytes each (at least 1)
inline long chunk_items(size_t per_item)
{
    size_t b = clog().budget;
    long k = (long)(b / (per_item ? per_item : 1));
    return k < 1 ? 1 : k;
}

// ---------------------------------------------------------------- the device cap (GPU build) and memory sampling
#ifdef __CUDACC__
inline void *&ballast_ptr() { static void *p = nullptr; return p; }
inline size_t &ballast_bytes() { static size_t b = 0; return b; }
#endif

// hold all the device's free memory but `cap` bytes (GPU build); a no-op on the CPU build
inline void device_cap(size_t cap)
{
#ifdef __CUDACC__
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    if (fr > cap) {
        size_t b = fr - cap;
        if (cudaMalloc(&ballast_ptr(), b) != cudaSuccess) { fprintf(stderr, "refusal: the device-cap ballast (%zu bytes) failed\n", b); exit(3); }
        ballast_bytes() = b;
    }
    cudaMemGetInfo(&fr, &tot);
    printf("device cap: %zu bytes left of %zu (ballast %zu)\n", fr, tot, ballast_bytes());
#else
    (void)cap;
#endif
}

// sample the device bytes in use (GPU build: total - free - ballast) into the chunk log's peak
inline void dev_sample()
{
#ifdef __CUDACC__
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    size_t used = tot - fr - ballast_bytes();
    if (used > clog().dev_peak) clog().dev_peak = used;
#endif
}

// a host copy of a device vector, and a device copy of a host range
template <class T> inline std::vector<T> to_host(const device_vector<T> &d)
{
    std::vector<T> h(d.size());
    if (!h.empty()) thrust::copy(d.begin(), d.end(), h.begin());
    return h;
}
template <class T> inline device_vector<T> to_dev(const T *b, size_t n) { return device_vector<T>(b, b + n); }
