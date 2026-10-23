// gpu_rewrite GR-3b unit tests of native/src/res/: BLAKE2b against hashlib, production's certificate pickle and digest
// against Python's bytes (the expected values printed by production's own functions under the nauty engine), and
// the graph predicates on named graphs.
//   test_res blake2b | pickle | predicates
#include "res/residue.h"
#include <cstdio>

static std::string hex(const uint8_t *b, size_t n)
{
    std::string s;
    char t[3];
    for (size_t i = 0; i < n; i++) { snprintf(t, 3, "%02x", b[i]); s += t; }
    return s;
}

static int check(const char *what, const std::string &got, const std::string &want)
{
    if (got == want) { printf("ok   %s\n", what); return 0; }
    printf("FAIL %s\n  got  %s\n  want %s\n", what, got.c_str(), want.c_str());
    return 1;
}

int main(int argc, char **argv)
{
    std::string t = argc > 1 ? argv[1] : "";
    int bad = 0;
    if (t == "blake2b") {
        uint8_t o[64];
        res::blake2b(nullptr, 0, o, 16); bad += check("blake2b-128('')", hex(o, 16), "cae66941d9efbd404e4d88758ea67670");
        res::blake2b((const uint8_t *)"abc", 3, o, 16); bad += check("blake2b-128('abc')", hex(o, 16), "cf4ab791c62b8d2b2109c90275287816");
        res::blake2b((const uint8_t *)"abc", 3, o, 64);
        bad += check("blake2b-512('abc')", hex(o, 64), "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923");
        std::vector<uint8_t> x;
        for (int r = 0; r < 3; r++) for (int i = 0; i < 256; i++) x.push_back((uint8_t)i);
        res::blake2b(x.data(), 128, o, 16); bad += check("blake2b-128(one block)", hex(o, 16), "a74787004ef589e31149183900d0294a");
        res::blake2b(x.data(), 768, o, 16); bad += check("blake2b-128(768 B)", hex(o, 16), "e0892860f9fc0da273b9db57e857c19a");
    } else if (t == "pickle") {
        // FGraph(5, {(1,2):1,(1,3):1,(2,3):1,(1,4):1,(2,4):1,(3,4):1,(4,5):2,(1,5):-1})
        res::MG g(5);
        g.set(1, 2, 1); g.set(1, 3, 1); g.set(2, 3, 1); g.set(1, 4, 1); g.set(2, 4, 1); g.set(3, 4, 1); g.set(4, 5, 2); g.set(1, 5, -1);
        res::KeyAuts k = res::graph_key_auts(g);
        std::vector<uint8_t> p = res::pickle_cert(k.cert);
        bad += check("pickle(graph_key)", hex(p.data(), p.size()),
                     "80059578000000000000004b07284b004b0286944b004b0386944b014b0286944b014b0686944b034b0486944b034b0586944b034b0686944b044b0586944b044b0686944b054b0686947494288c0165944affffffff8694680b4b0286948c0176944b018694680e4b028694680e4b038694680e4b038694680e4b058694749487942e");
        res::Digest d = res::digest_of(p);
        bad += check("cert_digest(graph_key)", hex(d.b, 16), "328d4abcf5437803143fac4b5ad9a9e8");
        bad += check("|Aut|", std::to_string(k.aut), "2");
        auto h2 = res::highlighted_key(g, {{1, 2}, {1, 3}});
        bad += check("pickle(highlighted, 2 edges)", hex(h2.first.data(), h2.first.size()),
                     "80059588000000000000004b07284b004b0286944b004b0386944b014b0286944b014b0686944b034b0486944b034b0586944b034b0686944b044b0586944b044b0686944b054b0686947494288c0165944affffffff8694680b4b0286948c0176944b018694680e4b028694680e4b038694680e4b038694680e4b058694749487944b034b0486944b034b058694869486942e");
        d = res::digest_of(h2.first);
        bad += check("cert_digest(highlighted, 2 edges)", hex(d.b, 16), "4f9dab31805511de01f62c891df42c4f");
        bad += check("|Aut(highlighted, 2 edges)|", std::to_string(h2.second), "2");
        auto h5 = res::highlighted_key(g, {{1, 2}, {1, 3}, {2, 3}, {1, 4}, {2, 4}});
        bad += check("pickle(highlighted, 5 edges)", hex(h5.first.data(), h5.first.size()),
                     "8005959b000000000000004b07284b004b0286944b004b0386944b014b0286944b014b0686944b034b0486944b034b0586944b034b0686944b044b0586944b044b0686944b054b0686947494288c0165944affffffff8694680b4b0286948c0176944b018694680e4b028694680e4b038694680e4b038694680e4b05869474948794284b034b0486944b034b0586944b034b0686944b044b0586944b044b068694749486942e");
        d = res::digest_of(h5.first);
        bad += check("cert_digest(highlighted, 5 edges)", hex(d.b, 16), "2d8d1e4fe4bf24e9bf31cd19c1816baf");
        bad += check("|Aut(highlighted, 5 edges)|", std::to_string(h5.second), "1");
    } else if (t == "predicates") {
        auto complete = [](int n) { res::MG g(n); for (int i = 1; i <= n; i++) for (int j = i + 1; j <= n; j++) g.set(i, j, 1); return g; };
        res::MG k4 = complete(4), k5 = complete(5), k33(6), c5(5);
        for (int i = 1; i <= 3; i++) for (int j = 4; j <= 6; j++) k33.set(i, j, 1);
        for (int i = 1; i <= 5; i++) c5.set(i, i % 5 + 1, 1);
        bad += check("K4 planar", std::to_string(res::solid_planar(k4)), "1");
        bad += check("K5 non-planar", std::to_string(res::solid_planar(k5)), "0");
        bad += check("K3,3 non-planar", std::to_string(res::solid_planar(k33)), "0");
        bad += check("K4 3-connected", std::to_string(res::three_connected(k4)), "1");
        bad += check("C5 not 3-connected", std::to_string(res::three_connected(c5)), "0");
        bad += check("K3,3 3-connected", std::to_string(res::three_connected(k33)), "1");
        std::vector<std::vector<int>> rot;
        bool ok = res::planar_edges(4, k4.solid_edges(), &rot);
        bad += check("K4 embedding faces", std::to_string(ok ? res::count_faces(4, rot) : -9), "4");
    } else { fprintf(stderr, "usage: test_res blake2b|pickle|predicates\n"); return 2; }
    return bad ? 1 : 0;
}
