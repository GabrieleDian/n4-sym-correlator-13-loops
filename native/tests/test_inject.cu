// gpu_rewrite GR-4 (GR4_PREREG.md G4-e): the injection barrier's per-entry rules and its dry run (inject.h), on a
// hand-built state: graph 0 unknown, 1 unknown, 2 valued 3/2, 3 dropped (zero), 4 unknown; one parked record
// x0 / 1 + x1 / 2 = 2 (its other members unvalued), one record x4 / 4 + x2 / 1 = 7/4.
#include "inject.h"

static int fails = 0;
static void check(bool ok, const char *what)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) fails++;
}

int main()
{
    HGraphs G;
    G.resize(5);
    for (long g = 0; g < 5; g++) { G.h1[g] = 100 + g; G.h2[g] = 7; G.stat[g] = 0; G.known[g] = 0; G.val[g] = 0; G.dropped[g] = 0; }
    G.known[2] = 1; G.stat[2] = 3; G.val[2] = 3 * 32768;          // 3/2
    G.known[3] = 1; G.stat[3] = 1; G.dropped[3] = 1;                // a zero graph, dropped at discovery
    Active A;
    { long g[2] = {0, 1}; int w[2] = {1, 2}; A.push(0, 2 * 65536, 1, 11, 12, g, w, 2); }       // x0 + x1 / 2 = 2
    { long g[2] = {4, 2}; int w[2] = {4, 1}; A.push(0, 7 * 65536, 4, 13, 14, g, w, 2); }       // x4 / 4 + x2 = 7/4
    auto plan = [&](std::vector<long> g, std::vector<int32_t> V) { return inj_plan(G, A, g, V, "test"); };

    InjPlan p = plan({-1}, {5 * 65536});
    check(p.refusal.empty() && p.undiscovered == 1 && p.publish == 0, "a graph not in the run is skipped (undiscovered)");
    p = plan({3}, {0});
    check(p.refusal.empty() && p.equal == 1, "a dropped graph at 0 is an equal repeat");
    p = plan({3}, {65536});
    check(p.refusal.find("dropped") != std::string::npos, "a dropped graph at 1 is refused");
    p = plan({2}, {3 * 32768});
    check(p.refusal.empty() && p.equal == 1, "a valued graph at its value is an equal repeat");
    p = plan({2}, {65536});
    check(p.refusal.find("is valued 3/2 by the run, the file says 1") != std::string::npos, "a valued graph at another value is refused");
    p = plan({0}, {65536});
    check(p.refusal.empty() && p.publish == 1 && p.pub.size() == 1 && p.pub[0].first == 0 && p.closed == 0,
          "an unknown graph is published; a record with an unvalued member stays parked");
    p = plan({0, 0}, {65536, 65536});
    check(p.refusal.find("twice") != std::string::npos, "a graph twice is refused");
    p = plan({0, 1}, {65536, 2 * 65536});
    check(p.refusal.empty() && p.publish == 2 && p.closed == 1 && p.parked == 2, "x0 = 1, x1 = 2 closes the record with residual 0");
    p = plan({0, 1}, {65536, 4 * 65536});
    check(p.refusal.find("residual of -1") != std::string::npos, "x0 = 1, x1 = 4 leaves a residual of -1: refused");
    p = plan({4}, {-4 * 65536});
    check(p.refusal.find("residual of 5/4") != std::string::npos, "x4 = -4 against the valued x2 = 3/2: residual 7/4 - (-1 + 3/2) = 5/4, refused");
    p = plan({4}, {65536});
    check(p.refusal.empty() && p.closed == 1, "x4 = 1 with x2 = 3/2: 1/4 + 3/2 = 7/4, closed with residual 0");
    inj_publish(G, plan({0, 1}, {65536, 2 * 65536}), 9);
    check(G.known[0] && G.val[0] == 65536 && G.valued[0] == 9 && G.known[1] && G.val[1] == 131072, "publication sets known, value, valued");
    printf("%s\n", fails ? "test_inject: FAIL" : "test_inject: PASS");
    return fails ? 1 : 0;
}
