#pragma once

enum GpuTimer { GT_ALLOC, GT_SETUP, GT_UPDATE, GT_DIRECTION, GT_AP, GT_REDUCE, GT_HALO, GT_H2D, GT_D2H, GT_FREE, GT_COUNT };

struct Gpu;

int gpu_select(int rank, char *name, int len);
Gpu *gpu_create(int M, int N, int i0, int ni, int j0, int nj, double hx, double hy, double *t);
void gpu_setup(Gpu *g, double *sums);
void gpu_ap(Gpu *g, double *sums);
void gpu_update(Gpu *g, double step, double *sums);
void gpu_direction(Gpu *g, double beta);
void gpu_get_edges(Gpu *g, double *edges);
void gpu_set_halo(Gpu *g, const double *halo, const int *has);
void gpu_get_w(Gpu *g, double *w);
void gpu_destroy(Gpu *g);
