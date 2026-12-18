#include <mpi.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <matrix.hpp>
#include <problem.hpp>
#include <gpu.hpp>

enum CommTimer { CT_HALO, CT_ALLREDUCE, CT_COUNT };

static void split(int n, int p, int k, int &start, int &len)
{
    int base = n / p, extra = n % p;
    len = base + (k < extra ? 1 : 0);
    start = k * base + std::min(k, extra);
}

static void choose_dims(int M, int N, int P, int dims[2])
{
    double best = 1e300;
    for (int px = 1; px <= P; px++) {
        if (P % px)
            continue;
        int py = P / px;
        double bx = double(M - 1) / px, by = double(N - 1) / py;
        double ratio = std::max(bx / by, by / bx);
        if (ratio < best) {
            best = ratio;
            dims[0] = px;
            dims[1] = py;
        }
    }
}

struct Halo {
    MPI_Comm comm;
    int ni, nj;
    int nb[4];
    int has[4];
    std::vector<double> edges, halo;
    double *ct;
};

static void exchange(Gpu *g, Halo &h)
{
    if (!h.has[0] && !h.has[1] && !h.has[2] && !h.has[3])
        return;
    gpu_get_edges(g, h.edges.data());
    int ni = h.ni, nj = h.nj;
    int off[4] = {0, nj, 2 * nj, 2 * nj + ni};
    int len[4] = {nj, nj, ni, ni};
    int opp[4] = {1, 0, 3, 2};
    double t0 = MPI_Wtime();
    for (int d = 0; d < 4; d++)
        MPI_Sendrecv(h.edges.data() + off[d], len[d], MPI_DOUBLE, h.nb[d], d,
                     h.halo.data() + off[opp[d]], len[d], MPI_DOUBLE, h.nb[opp[d]], d, h.comm, MPI_STATUS_IGNORE);
    h.ct[CT_HALO] += MPI_Wtime() - t0;
    gpu_set_halo(g, h.halo.data(), h.has);
}

static void allreduce(double *v, int n, double *ct)
{
    double t0 = MPI_Wtime();
    MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    ct[CT_ALLREDUCE] += MPI_Wtime() - t0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    int M = 64, N = 64, index = 0, max_iter = 0;
    if (argc >= 3) {
        M = std::stoi(argv[1]);
        N = std::stoi(argv[2]);
    }
    if (argc >= 4)
        index = std::stoi(argv[3]);
    if (argc >= 5)
        max_iter = std::stoi(argv[4]);

    char name[256];
    int gpus = gpu_select(rank, name, sizeof(name));

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int dims[2] = {1, 1}, periods[2] = {0, 0}, coords[2];
    choose_dims(M, N, P, dims);
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);
    int i0, ni, j0, nj;
    split(M - 1, dims[0], coords[0], i0, ni);
    split(N - 1, dims[1], coords[1], j0, nj);
    i0 += 1;
    j0 += 1;

    Halo h;
    h.comm = cart;
    h.ni = ni;
    h.nj = nj;
    MPI_Cart_shift(cart, 0, 1, &h.nb[0], &h.nb[1]);
    MPI_Cart_shift(cart, 1, 1, &h.nb[2], &h.nb[3]);
    for (int d = 0; d < 4; d++)
        h.has[d] = h.nb[d] != MPI_PROC_NULL;
    h.edges.assign(2 * ni + 2 * nj, 0.0);
    h.halo.assign(2 * ni + 2 * nj, 0.0);

    double gt[GT_COUNT] = {0}, ct[CT_COUNT] = {0};
    h.ct = ct;

    double hx = (X_MAX - X_MIN) / M, hy = (Y_MAX - Y_MIN) / N;
    double weight = hx * hy;

    Gpu *g = gpu_create(M, N, i0, ni, j0, nj, hx, hy, gt);

    double s1[1], s2[2];
    gpu_setup(g, s1);
    allreduce(s1, 1, ct);
    double zr = s1[0];
    exchange(g, h);
    gpu_ap(g, s2);
    allreduce(s2, 2, ct);
    double step = zr / s2[0];

    long long limit = (long long)(N - 1) * (M - 1);
    if (max_iter > 0 && max_iter < limit)
        limit = max_iter;
    int iteration_number;
    for (iteration_number = 1; iteration_number <= limit; iteration_number++) {
        gpu_update(g, step, s1);
        allreduce(s1, 1, ct);
        double beta = s1[0] / zr;
        zr = s1[0];
        gpu_direction(g, beta);
        exchange(g, h);
        gpu_ap(g, s2);
        allreduce(s2, 2, ct);
        step = zr / s2[0];
        double error = std::sqrt(step * step * s2[1] * weight);
        if (error < PRECISION)
            break;
    }
    int iteration_count = iteration_number;

    std::vector<double> block(size_t(ni) * nj);
    gpu_get_w(g, block.data());
    gpu_destroy(g);

    bool write = double(M + 1) * double(N + 1) <= 4097.0 * 4097.0;
    Matrix<double> result;
    if (write) {
        int info[4] = {i0, ni, j0, nj};
        if (rank == 0) {
            result = Matrix<double>(M + 1, N + 1);
            for (int src = 0; src < P; src++) {
                std::vector<double> buf;
                int bi[4];
                if (src == 0) {
                    std::copy(info, info + 4, bi);
                    buf = block;
                } else {
                    MPI_Recv(bi, 4, MPI_INT, src, 100, cart, MPI_STATUS_IGNORE);
                    buf.resize(size_t(bi[1]) * bi[3]);
                    MPI_Recv(buf.data(), (int)buf.size(), MPI_DOUBLE, src, 101, cart, MPI_STATUS_IGNORE);
                }
                for (int a = 0; a < bi[1]; a++)
                    for (int b = 0; b < bi[3]; b++)
                        result.set(bi[0] + a, bi[2] + b, buf[size_t(a) * bi[3] + b]);
            }
        } else {
            MPI_Send(info, 4, MPI_INT, 0, 100, cart);
            MPI_Send(block.data(), (int)block.size(), MPI_DOUBLE, 0, 101, cart);
        }
    }

    double total = MPI_Wtime() - start;
    double all[GT_COUNT + CT_COUNT + 1], mx[GT_COUNT + CT_COUNT + 1];
    std::copy(gt, gt + GT_COUNT, all);
    std::copy(ct, ct + CT_COUNT, all + GT_COUNT);
    all[GT_COUNT + CT_COUNT] = total;
    MPI_Reduce(all, mx, GT_COUNT + CT_COUNT + 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double w_center = 0;
    int ci = M / 2, cj = N / 2;
    if (ci >= i0 && ci < i0 + ni && cj >= j0 && cj < j0 + nj)
        w_center = block[size_t(ci - i0) * nj + (cj - j0)];
    MPI_Allreduce(MPI_IN_PLACE, &w_center, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    if (rank == 0) {
        const char *names[] = {"alloc", "k_setup", "k_update", "k_direction", "k_ap", "k_reduce",
                               "k_halo", "h2d", "d2h", "free", "mpi_halo", "mpi_allreduce"};
        std::printf("RESULT impl=cuda M=%d N=%d P=%d decomp=%dx%d gpus_per_node=%d gpu=%s iters=%d time=%.6f w_center=%.12f\n",
                    M, N, P, dims[0], dims[1], gpus, name, iteration_count, mx[GT_COUNT + CT_COUNT], w_center);
        std::printf("TIMES impl=cuda M=%d N=%d P=%d iters=%d total=%.6f", M, N, P, iteration_count, mx[GT_COUNT + CT_COUNT]);
        for (int k = 0; k < GT_COUNT + CT_COUNT; k++)
            std::printf(" %s=%.6f", names[k], mx[k]);
        std::printf("\n");

        char filename[64];
        std::snprintf(filename, sizeof(filename), "./result_gpu_%d_%d_%d.txt", M, N, index);
        FILE *file = std::fopen(filename, "w");
        std::fprintf(file, "%f %d\n", mx[GT_COUNT + CT_COUNT], iteration_count);
        std::fprintf(file, "%d %d %f %f %f %f\n", M, N, X_MIN, X_MAX, Y_MIN, Y_MAX);
        std::fclose(file);
        if (write)
            result.write_to_file(filename);
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
