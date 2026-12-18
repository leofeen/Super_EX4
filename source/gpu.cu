#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <problem.hpp>
#include <gpu.hpp>

#define CHECK(call)                                                                      \
    do {                                                                                 \
        cudaError_t e = (call);                                                          \
        if (e != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e),      \
                         __FILE__, __LINE__);                                            \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

const int BX = 32, BY = 8, WARP = 32, MID = 512, MAXV = 2;

struct Gpu {
    int ni, nj, s, warps, mid;
    double ihx2, ihy2, hx, hy;
    int i0, j0;
    size_t n;
    double *w, *r, *p, *Ap, *D;
    double *part, *part2, *out, *edges, *halo;
    dim3 grid, block;
    cudaEvent_t start, stop;
    double *t;
};

__device__ inline double shfl_down(double v, int off)
{
#if CUDART_VERSION >= 9000
    return __shfl_down_sync(0xffffffffu, v, off);
#else
    return __shfl_down(v, off);
#endif
}

__device__ inline double warp_sum(double v)
{
    for (int off = WARP / 2; off > 0; off /= 2)
        v += shfl_down(v, off);
    return v;
}

__device__ inline int warp_id()
{
    return (blockIdx.y * gridDim.x + blockIdx.x) * BY + threadIdx.y;
}

__device__ inline void warp_store(double *part, int warps, int v, double val)
{
    val = warp_sum(val);
    if (threadIdx.x == 0)
        part[v * warps + warp_id()] = val;
}

__global__ void k_setup(int ni, int nj, int s, int i0, int j0, double hx, double hy,
                        double *w, double *r, double *p, double *D, double *part, int warps)
{
    int lj = 1 + blockIdx.x * BX + threadIdx.x;
    int li = 1 + blockIdx.y * BY + threadIdx.y;
    double zr = 0;
    if (li <= ni && lj <= nj) {
        int k = li * s + lj;
        double d, b;
        node_coeffs(i0 + li - 1, j0 + lj - 1, hx, hy, d, b);
        D[k] = d;
        w[k] = 0;
        r[k] = b;
        double z = b / d;
        p[k] = z;
        zr = z * b;
    }
    warp_store(part, warps, 0, zr);
}

__global__ void k_ap(int ni, int nj, int s, double ihx2, double ihy2,
                     const double *p, const double *D, double *Ap, double *part, int warps)
{
    int lj = 1 + blockIdx.x * BX + threadIdx.x;
    int li = 1 + blockIdx.y * BY + threadIdx.y;
    double pap = 0, pp = 0;
    if (li <= ni && lj <= nj) {
        int k = li * s + lj;
        double pk = p[k];
        double a = -(p[k + s] + p[k - s]) * ihx2 - (p[k + 1] + p[k - 1]) * ihy2 + D[k] * pk;
        Ap[k] = a;
        pap = pk * a;
        pp = pk * pk;
    }
    warp_store(part, warps, 0, pap);
    warp_store(part, warps, 1, pp);
}

__global__ void k_update(int ni, int nj, int s, double step, double *w, double *r,
                         const double *p, const double *Ap, const double *D, double *part, int warps)
{
    int lj = 1 + blockIdx.x * BX + threadIdx.x;
    int li = 1 + blockIdx.y * BY + threadIdx.y;
    double zr = 0;
    if (li <= ni && lj <= nj) {
        int k = li * s + lj;
        w[k] += step * p[k];
        double rk = r[k] - step * Ap[k];
        r[k] = rk;
        zr = rk * rk / D[k];
    }
    warp_store(part, warps, 0, zr);
}

__global__ void k_direction(int ni, int nj, int s, double beta, const double *r, const double *D, double *p)
{
    int lj = 1 + blockIdx.x * BX + threadIdx.x;
    int li = 1 + blockIdx.y * BY + threadIdx.y;
    if (li <= ni && lj <= nj) {
        int k = li * s + lj;
        p[k] = r[k] / D[k] + beta * p[k];
    }
}

__global__ void k_partial(const double *in, int n, int nv, double *out, int nout)
{
    for (int v = 0; v < nv; v++) {
        double sum = 0;
        for (int idx = blockIdx.x * WARP + threadIdx.x; idx < n; idx += gridDim.x * WARP)
            sum += in[v * n + idx];
        sum = warp_sum(sum);
        if (threadIdx.x == 0)
            out[v * nout + blockIdx.x] = sum;
    }
}

__global__ void k_edges(int ni, int nj, int s, const double *p, double *e)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < nj) {
        e[t] = p[1 * s + 1 + t];
        e[nj + t] = p[ni * s + 1 + t];
    }
    if (t < ni) {
        e[2 * nj + t] = p[(1 + t) * s + 1];
        e[2 * nj + ni + t] = p[(1 + t) * s + nj];
    }
}

__global__ void k_halo(int ni, int nj, int s, const double *h, int up, int down, int left, int right, double *p)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < nj) {
        if (up) p[0 * s + 1 + t] = h[t];
        if (down) p[(ni + 1) * s + 1 + t] = h[nj + t];
    }
    if (t < ni) {
        if (left) p[(1 + t) * s + 0] = h[2 * nj + t];
        if (right) p[(1 + t) * s + nj + 1] = h[2 * nj + ni + t];
    }
}

static void tic(Gpu *g)
{
    CHECK(cudaEventRecord(g->start));
}

static void toc(Gpu *g, int what)
{
    CHECK(cudaEventRecord(g->stop));
    CHECK(cudaEventSynchronize(g->stop));
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, g->start, g->stop));
    g->t[what] += ms * 1e-3;
}

static void reduce(Gpu *g, int nv, double *sums)
{
    tic(g);
    k_partial<<<g->mid, WARP>>>(g->part, g->warps, nv, g->part2, g->mid);
    k_partial<<<1, WARP>>>(g->part2, g->mid, nv, g->out, 1);
    CHECK(cudaGetLastError());
    toc(g, GT_REDUCE);
    tic(g);
    CHECK(cudaMemcpy(sums, g->out, nv * sizeof(double), cudaMemcpyDeviceToHost));
    toc(g, GT_D2H);
}

int gpu_select(int rank, char *name, int len)
{
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        std::fprintf(stderr, "no CUDA device\n");
        std::exit(1);
    }
    int dev = rank % count;
    CHECK(cudaSetDevice(dev));
    CHECK(cudaFree(0));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, dev));
    std::snprintf(name, len, "%s", prop.name);
    for (char *c = name; *c; c++)
        if (*c == ' ')
            *c = '_';
    return count;
}

Gpu *gpu_create(int M, int N, int i0, int ni, int j0, int nj, double hx, double hy, double *t)
{
    (void)M;
    (void)N;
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
    g->n = size_t(ni + 2) * size_t(nj + 2);
    g->block = dim3(BX, BY);
    g->grid = dim3((nj + BX - 1) / BX, (ni + BY - 1) / BY);
    g->warps = g->grid.x * g->grid.y * BY;
    g->mid = (g->warps + WARP - 1) / WARP < MID ? (g->warps + WARP - 1) / WARP : MID;
    CHECK(cudaEventCreate(&g->start));
    CHECK(cudaEventCreate(&g->stop));
    tic(g);
    size_t bytes = g->n * sizeof(double);
    size_t edge = size_t(2 * ni + 2 * nj) * sizeof(double);
    double **arrays[] = {&g->w, &g->r, &g->p, &g->Ap, &g->D};
    for (double **a : arrays) {
        CHECK(cudaMalloc(a, bytes));
        CHECK(cudaMemset(*a, 0, bytes));
    }
    CHECK(cudaMalloc(&g->part, MAXV * size_t(g->warps) * sizeof(double)));
    CHECK(cudaMalloc(&g->part2, MAXV * size_t(g->mid) * sizeof(double)));
    CHECK(cudaMalloc(&g->out, MAXV * sizeof(double)));
    CHECK(cudaMalloc(&g->edges, edge));
    CHECK(cudaMalloc(&g->halo, edge));
    toc(g, GT_ALLOC);
    return g;
}

void gpu_setup(Gpu *g, double *sums)
{
    tic(g);
    k_setup<<<g->grid, g->block>>>(g->ni, g->nj, g->s, g->i0, g->j0, g->hx, g->hy,
                                   g->w, g->r, g->p, g->D, g->part, g->warps);
    CHECK(cudaGetLastError());
    toc(g, GT_SETUP);
    reduce(g, 1, sums);
}

void gpu_ap(Gpu *g, double *sums)
{
    tic(g);
    k_ap<<<g->grid, g->block>>>(g->ni, g->nj, g->s, g->ihx2, g->ihy2, g->p, g->D, g->Ap, g->part, g->warps);
    CHECK(cudaGetLastError());
    toc(g, GT_AP);
    reduce(g, 2, sums);
}

void gpu_update(Gpu *g, double step, double *sums)
{
    tic(g);
    k_update<<<g->grid, g->block>>>(g->ni, g->nj, g->s, step, g->w, g->r, g->p, g->Ap, g->D, g->part, g->warps);
    CHECK(cudaGetLastError());
    toc(g, GT_UPDATE);
    reduce(g, 1, sums);
}

void gpu_direction(Gpu *g, double beta)
{
    tic(g);
    k_direction<<<g->grid, g->block>>>(g->ni, g->nj, g->s, beta, g->r, g->D, g->p);
    CHECK(cudaGetLastError());
    toc(g, GT_DIRECTION);
}

void gpu_get_edges(Gpu *g, double *edges)
{
    int len = g->ni > g->nj ? g->ni : g->nj;
    tic(g);
    k_edges<<<(len + 255) / 256, 256>>>(g->ni, g->nj, g->s, g->p, g->edges);
    CHECK(cudaGetLastError());
    toc(g, GT_HALO);
    tic(g);
    CHECK(cudaMemcpy(edges, g->edges, size_t(2 * g->ni + 2 * g->nj) * sizeof(double), cudaMemcpyDeviceToHost));
    toc(g, GT_D2H);
}

void gpu_set_halo(Gpu *g, const double *halo, const int *has)
{
    int len = g->ni > g->nj ? g->ni : g->nj;
    tic(g);
    CHECK(cudaMemcpy(g->halo, halo, size_t(2 * g->ni + 2 * g->nj) * sizeof(double), cudaMemcpyHostToDevice));
    toc(g, GT_H2D);
    tic(g);
    k_halo<<<(len + 255) / 256, 256>>>(g->ni, g->nj, g->s, g->halo, has[0], has[1], has[2], has[3], g->p);
    CHECK(cudaGetLastError());
    toc(g, GT_HALO);
}

void gpu_get_w(Gpu *g, double *w)
{
    tic(g);
    CHECK(cudaMemcpy2D(w, g->nj * sizeof(double), g->w + g->s + 1, g->s * sizeof(double),
                       g->nj * sizeof(double), g->ni, cudaMemcpyDeviceToHost));
    toc(g, GT_D2H);
}

void gpu_destroy(Gpu *g)
{
    tic(g);
    double *arrays[] = {g->w, g->r, g->p, g->Ap, g->D, g->part, g->part2, g->out, g->edges, g->halo};
    for (double *a : arrays)
        CHECK(cudaFree(a));
    toc(g, GT_FREE);
    CHECK(cudaEventDestroy(g->start));
    CHECK(cudaEventDestroy(g->stop));
    delete g;
}
