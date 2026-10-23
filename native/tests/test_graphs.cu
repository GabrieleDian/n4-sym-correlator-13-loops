// gpu_rewrite GR-8a (GR8A_PREREG.md G8a-e): the graph table keeps a dropped map graph's key only; reading its record
// refuses (exit 3). `test_graphs ok` reads a kept record and must pass; `test_graphs dropped` must print the refusal.
#include "plstate.h"
#include <cstring>

int main(int argc, char **argv)
{
    HGraphs G;
    G.resize(2);
    uint8_t r[REC];
    memset(r, 0, REC); r[0] = 5;                       // a map record
    G.h1[0] = 1; G.h2[0] = 2; G.dropped[0] = 0; G.ridx[0] = G.addrec(r, 9);
    G.h1[1] = 3; G.h2[1] = 4; G.dropped[1] = 1; G.ridx[1] = HGraphs::NOREC;
    if (G.recp(0)[0] != 5 || G.recp(0)[2] != 9) { printf("FAIL: the kept record\n"); return 1; }
    if (G.bytes() != 2 * 40 + REC) { printf("FAIL: bytes %zu\n", G.bytes()); return 1; }
    if (argc > 1 && !strcmp(argv[1], "dropped")) { const uint8_t *p = G.recp(1); printf("FAIL: read %d\n", p[0]); return 1; }
    printf("OK\n");
    return 0;
}
