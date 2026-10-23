// gpu_rewrite (native/): exact rationals for the host side of the bulk path (GR0_PREREG.md F1: the guard -> exact
// host hand-off). Numerator and denominator are __int128, always reduced, denominator > 0. Every operation checks
// for overflow and THROWS (fail-closed: a value is exact or the run stops; nothing is ever rounded). No floats.
#pragma once
#include <stdint.h>
#include <stdexcept>
#include <string>

typedef __int128 i128;

struct ExactOverflow : std::runtime_error {
    ExactOverflow() : std::runtime_error("exact rational overflow (fail-closed)") {}
};

inline i128 i128_abs(i128 a) { return a < 0 ? -a : a; }
inline i128 i128_gcd(i128 a, i128 b) { a = i128_abs(a); b = i128_abs(b); while (b) { i128 t = a % b; a = b; b = t; } return a; }
inline i128 mul_chk(i128 a, i128 b) { i128 r; if (__builtin_mul_overflow(a, b, &r)) throw ExactOverflow(); return r; }
inline i128 add_chk(i128 a, i128 b) { i128 r; if (__builtin_add_overflow(a, b, &r)) throw ExactOverflow(); return r; }

struct Rat {
    i128 p = 0, q = 1;
    Rat() {}
    Rat(i128 a, i128 b = 1) {
        if (b == 0) throw std::runtime_error("Rat: zero denominator");
        if (b < 0) { a = -a; b = -b; }
        i128 g = i128_gcd(a, b);
        if (g > 1) { a /= g; b /= g; }
        p = a; q = b;
    }
    bool zero() const { return p == 0; }
    bool operator==(const Rat &o) const { return p == o.p && q == o.q; }
    bool operator!=(const Rat &o) const { return !(*this == o); }
};

inline Rat operator+(const Rat &a, const Rat &b)
{
    i128 g = i128_gcd(a.q, b.q);
    i128 qa = a.q / g;
    return Rat(add_chk(mul_chk(a.p, b.q / g), mul_chk(b.p, qa)), mul_chk(qa, b.q));
}
inline Rat operator-(const Rat &a) { return Rat(-a.p, a.q); }
inline Rat operator-(const Rat &a, const Rat &b) { return a + (-b); }
inline Rat operator*(const Rat &a, const Rat &b)
{
    i128 g1 = i128_gcd(a.p, b.q), g2 = i128_gcd(b.p, a.q);
    if (g1 == 0) g1 = 1;
    if (g2 == 0) g2 = 1;
    return Rat(mul_chk(a.p / g1, b.p / g2), mul_chk(a.q / g2, b.q / g1));
}
inline Rat operator/(const Rat &a, const Rat &b)
{
    if (b.p == 0) throw std::runtime_error("Rat: division by zero");
    return a * Rat(b.q, b.p);
}

// V = 2^16 r as an int32 if r is dyadic at that scale and in range; returns false otherwise
inline bool rat_to_dyadic(const Rat &r, int32_t &v)
{
    i128 num = mul_chk(r.p, (i128)65536);
    if (num % r.q != 0) return false;
    i128 x = num / r.q;
    if (x > 2147483647 || x < -2147483647) return false;
    v = (int32_t)x;
    return true;
}

inline std::string i128_str(i128 x)
{
    if (x == 0) return "0";
    bool neg = x < 0;
    std::string s;
    while (x != 0) { int d = (int)(x % 10); if (d < 0) d = -d; s.insert(s.begin(), (char)('0' + d)); x /= 10; }
    return neg ? "-" + s : s;
}
inline std::string rat_str(const Rat &r) { return r.q == 1 ? i128_str(r.p) : i128_str(r.p) + "/" + i128_str(r.q); }
