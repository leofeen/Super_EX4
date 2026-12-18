#include <solver.hpp>
#include <iostream>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif


#define NUM_THREADS 4
#define N_POINTS 80


int check_point_inside_region(double x, double y)
{
    if ((std::abs(x) >= 2) || (std::abs(y) >= 2) || (x*x + (y-2)*(y-2) < 1))
    {
        return -1;
    }
    if (std::abs(x*x + (y-2)*(y-2) - 1) < 1e-6)
    {
        return 0;
    }
    return 1;
}

double boundary_condition(double x, double y)
{
    return sin(x + y);
}

static double wall_time()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char* argv[])
{
    size_t M = N_POINTS, N = N_POINTS;
    int index = 0, max_iter = 0;
    if (argc >= 4)
    {
        M = std::stoi(argv[1]);
        N = std::stoi(argv[2]);
        index = std::stoi(argv[3]);
    }
    else
    {
        #ifdef _OPENMP
        omp_set_num_threads(NUM_THREADS);
        #endif
    }
    if (argc >= 5)
    {
        max_iter = std::stoi(argv[4]);
    }

    double x_min = -2.1;
    double x_max = 2.1;
    double y_min = -2.1;
    double y_max = 2.1;

    int iteration_count = 1;

    double start_time = wall_time();
    Solver solver(M, N, boundary_condition, check_point_inside_region, x_min, x_max, y_min, y_max);
    double setup_time = wall_time() - start_time;
    auto result = solver.solve_explicit(1e-8, iteration_count, max_iter);
    double duration = wall_time() - start_time;

    int threads = 1;
    #ifdef _OPENMP
    threads = omp_get_max_threads();
    const char* impl = "omp";
    #else
    const char* impl = "seq";
    #endif
    std::printf("RESULT impl=%s M=%zu N=%zu T=%d iters=%d time=%.6f w_center=%.12f\n",
                impl, M, N, threads, iteration_count, duration, result.get(M / 2, N / 2));
    std::printf("TIMES impl=%s M=%zu N=%zu T=%d iters=%d total=%.6f setup=%.6f update=%.6f direction=%.6f ap=%.6f\n",
                impl, M, N, threads, iteration_count, duration, setup_time,
                solver.time_update, solver.time_direction, solver.time_ap);

    char filename[64];
    std::snprintf(filename, sizeof(filename), "./result_%zu_%zu_%d.txt", M, N, index);
    FILE* file = fopen(filename, "w");
    std::fprintf(file, "%f %d\n", duration, iteration_count);
    std::fprintf(file, "%zu %zu %f %f %f %f\n", M, N, x_min, x_max, y_min, y_max);
    fclose(file);

    if (double(M + 1) * double(N + 1) <= 4097.0 * 4097.0)
    {
        result.write_to_file(filename);
    }
}
