#include <chrono>
#include <cstdio>
#include <vector>
#include <problem.hpp>
#include <gpu.hpp>

struct Gpu {
    int ni, nj, s, i0, j0;
    double hx, hy, ihx2, ihy2;
    std::vector<double> w, r, p, Ap, D;
    double *t;
    std::chrono::steady_clock::time_point t0;
};

static void tic(Gpu *g)
{
    g->t0 = std::chrono::steady_clock::now();
}

static void toc(Gpu *g, int what)
{
    g->t[what] += std::chrono::duration<double>(std::chrono::steady_clock::now() - g->t0).count();
}

int gpu_select(int, char *name, int len)
{
    std::snprintf(name, len, "cpu_stub");
    return 1;
}

Gpu *gpu_create(int, int, int i0, int ni, int j0, int nj, double hx, double hy, double *t)
{
    Gpu *g = new Gpu();
    g->t = t;
    g->ni = ni;
    g->nj = nj;
    g->s = nj + 2;
    g->i0 = i0;
    g->j0 = j0;
    g->hx = hx;
    g->hy = hy;
    g->ihx2 = 1.0 / (hx * hx);
    g->ihy2 = 1.0 / (hy * hy);
    tic(g);
    size_t n = size_t(ni + 2) * size_t(nj + 2);
    for (auto *a : {&g->w, &g->r, &g->p, &g->Ap, &g->D})
        a->assign(n, 0.0);
    toc(g, GT_ALLOC);
    return g;
}

void gpu_setup(Gpu *g, double *sums)
{
    tic(g);
    double zr = 0;
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++) {
            int k = li * g->s + lj;
            double d, b;
            node_coeffs(g->i0 + li - 1, g->j0 + lj - 1, g->hx, g->hy, d, b);
            g->D[k] = d;
            g->r[k] = b;
            g->p[k] = b / d;
            zr += g->p[k] * b;
        }
    sums[0] = zr;
    toc(g, GT_SETUP);
}

void gpu_ap(Gpu *g, double *sums)
{
    tic(g);
    double pap = 0, pp = 0;
    int s = g->s;
    const double *p = g->p.data();
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++) {
            int k = li * s + lj;
            double a = -(p[k + s] + p[k - s]) * g->ihx2 - (p[k + 1] + p[k - 1]) * g->ihy2 + g->D[k] * p[k];
            g->Ap[k] = a;
            pap += p[k] * a;
            pp += p[k] * p[k];
        }
    sums[0] = pap;
    sums[1] = pp;
    toc(g, GT_AP);
}

void gpu_update(Gpu *g, double step, double *sums)
{
    tic(g);
    double zr = 0;
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++) {
            int k = li * g->s + lj;
            g->w[k] += step * g->p[k];
            g->r[k] -= step * g->Ap[k];
            zr += g->r[k] * g->r[k] / g->D[k];
        }
    sums[0] = zr;
    toc(g, GT_UPDATE);
}

void gpu_direction(Gpu *g, double beta)
{
    tic(g);
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++) {
            int k = li * g->s + lj;
            g->p[k] = g->r[k] / g->D[k] + beta * g->p[k];
        }
    toc(g, GT_DIRECTION);
}

void gpu_get_edges(Gpu *g, double *e)
{
    tic(g);
    int ni = g->ni, nj = g->nj, s = g->s;
    for (int t = 0; t < nj; t++) {
        e[t] = g->p[1 * s + 1 + t];
        e[nj + t] = g->p[ni * s + 1 + t];
    }
    for (int t = 0; t < ni; t++) {
        e[2 * nj + t] = g->p[(1 + t) * s + 1];
        e[2 * nj + ni + t] = g->p[(1 + t) * s + nj];
    }
    toc(g, GT_HALO);
}

void gpu_set_halo(Gpu *g, const double *h, const int *has)
{
    tic(g);
    int ni = g->ni, nj = g->nj, s = g->s;
    for (int t = 0; t < nj; t++) {
        if (has[0]) g->p[0 * s + 1 + t] = h[t];
        if (has[1]) g->p[(ni + 1) * s + 1 + t] = h[nj + t];
    }
    for (int t = 0; t < ni; t++) {
        if (has[2]) g->p[(1 + t) * s + 0] = h[2 * nj + t];
        if (has[3]) g->p[(1 + t) * s + nj + 1] = h[2 * nj + ni + t];
    }
    toc(g, GT_HALO);
}

void gpu_get_w(Gpu *g, double *w)
{
    tic(g);
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++)
            w[size_t(li - 1) * g->nj + lj - 1] = g->w[li * g->s + lj];
    toc(g, GT_D2H);
}

void gpu_destroy(Gpu *g)
{
    delete g;
}
