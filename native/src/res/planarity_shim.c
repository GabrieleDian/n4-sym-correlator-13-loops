/* gpu_rewrite GR-3b: Boyer's planarity library behind a plain C function (its headers do not compile as C++).
   pl_boyer_planar(n, e, m): 1 planar, 0 non-planar, -1 error, for the simple graph on vertices 1..n with the m
   edges e[2i], e[2i+1] (1-based); one reusable graph per vertex count and thread. */
#include <planarity/graph.h>

#define PL_SHIM_MAXV 64

int pl_boyer_planar(int n, const int *e, int m)
{
    static __thread graphP G[PL_SHIM_MAXV + 1];
    if (n < 1 || n > PL_SHIM_MAXV) return -1;
    if (!G[n]) {
        G[n] = gp_New();
        if (!G[n] || gp_InitGraph(G[n], n) != OK) return -1;
    } else gp_ReinitializeGraph(G[n]);
    for (int i = 0; i < m; i++)
        if (gp_AddEdge(G[n], e[2 * i], 0, e[2 * i + 1], 0) != OK) return -1;
    int r = gp_Embed(G[n], EMBEDFLAGS_PLANAR);
    return r == OK ? 1 : r == NONEMBEDDABLE ? 0 : -1;
}
