#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#define SAFE_CALL(err)do\
{if(err != 0) \
    {printf("ERROR [%s] in line %d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// #define MAX_REDUCE_RANGE (256*256)

struct add_mul
{
    const double a;
    add_mul(double _a): a(_a) {}

    __host__ __device__ double operator()(const double& x, const double& y) const
    {
        return x + a*y;
    }
};

struct sqr_div
{
    __host__ __device__ double operator()(const double& x, const double& y) const
    {
        return x*x / y;
    }
};

struct sqr
{
    __host__ __device__ double operator()(const double& x) const
    {
        return x*x;
    }
};

// double perform_reduce_sum(thrust::device_vector<double> *vector)
// {
//     double result = 0.0;

//     long unsigned int number_of_partitions = vector->size() / MAX_REDUCE_RANGE + 1;

//     // printf("%zu %zu %zu\n", vector->size(), MAX_REDUCE_RANGE, number_of_partitions);

//     for (int i = 0; i < number_of_partitions; i++)
//     {
//         auto start = vector->begin() + i*MAX_REDUCE_RANGE;
//         auto end = vector->size() >= (i+1)*MAX_REDUCE_RANGE ? vector->begin() + (i+1)*MAX_REDUCE_RANGE-1 : vector->end(); 
//         result = thrust::reduce(start, end, result, thrust::plus<double>());
//     }

//     return result;
// }

__global__ void kernel_update_iteration_and_r(const int M, const int N, double *iteration, const double step, double *descent, double *r, double *A_descent)
{
    int i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i > 0 && i < M)
    {
        int j = threadIdx.y + blockIdx.y*blockDim.y;
        if (j > 0 && j < N)
        {
            int threadLinearIdx = i*(N+1) + j;

            double iter = iteration[threadLinearIdx];
            double desc = descent[threadLinearIdx];
            double r_elem = r[threadLinearIdx];
            double A_desc = A_descent[threadLinearIdx];

            iteration[threadLinearIdx] = iter + step*desc;
            r[threadLinearIdx] = r_elem - step*A_desc;
        }
    }
}

void update_iteration_and_r(const int M, const int N, double *iteration, const double step, double *descent, double *r, double *A_descent)
{
    dim3 blockDim = dim3(16, 16), gridDim = dim3((M+1)/16 + 1, (N+1)/16 + 1);
    kernel_update_iteration_and_r<<<gridDim, blockDim>>>(M, N, iteration, step, descent, r, A_descent); 
}

__global__ void kernel_update_descent(const int M, const int N, double *descent, const double beta, double *r, double *D)
{
    int i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i > 0 && i < M)
    {
        int j = threadIdx.y + blockIdx.y*blockDim.y;
        if (j > 0 && j < N)
        {
            int threadLinearIdx = i*(N+1) + j;

            double desc = descent[threadLinearIdx];
            double r_elem = r[threadLinearIdx];
            double D_elem = D[threadLinearIdx];

            descent[threadLinearIdx] = r_elem / D_elem + beta*desc;
        }
    }
}

void update_descent(const int M, const int N, double *descent, const double beta, double *r, double *D)
{
    dim3 blockDim = dim3(16, 16), gridDim = dim3((M+1)/16 + 1, (N+1)/16 + 1);
    kernel_update_descent<<<gridDim, blockDim>>>(M, N, descent, beta, r, D); 
}

__global__ void kernel_update_A_descent(const int M, const int N, double *A_descent, double *descent, double *D, const double inv_h_x_sqr, const double inv_h_y_sqr)
{
    int i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i > 0 && i < M)
    {
        int j = threadIdx.y + blockIdx.y*blockDim.y;
        if (j > 0 && j < N)
        {
            int threadLinearIdx = i*(N+1) + j;
            int rightIdx = (i+1)*(N+1) + j;
            int leftIdx = (i-1)*(N+1) + j;
            int upIdx = i*(N+1) + j + 1;
            int downIdx = i*(N+1) + j - 1;

            double desc = descent[threadLinearIdx];
            double left_desc = descent[leftIdx];
            double right_desc = descent[rightIdx];
            double up_desc = descent[upIdx];
            double down_desc = descent[downIdx];
            double D_elem = D[threadLinearIdx];

            A_descent[threadLinearIdx] = -(right_desc + left_desc)*inv_h_x_sqr - (up_desc + down_desc)*inv_h_y_sqr + D_elem*desc;
        }
    }
}

void update_A_descent(const int M, const int N, double *A_descent, double *descent, double *D, const double inv_h_x_sqr, const double inv_h_y_sqr)
{
    dim3 blockDim = dim3(16, 16), gridDim = dim3((M+1)/16 + 1, (N+1)/16 + 1);
    kernel_update_A_descent<<<gridDim, blockDim>>>(M, N, A_descent, descent, D, inv_h_x_sqr, inv_h_y_sqr); 
}

__global__ void kernel_compute_zr(const int M, const int N, double *r, double *D, double* zr)
{
    int i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i > 0 && i < M)
    {
        int j = threadIdx.y + blockIdx.y*blockDim.y;
        if (j > 0 && j < N)
        {
            int threadLinearIdx = i*(N+1) + j;

            double r_elem = r[threadLinearIdx];
            double D_elem = D[threadLinearIdx];

            zr[threadLinearIdx] = r_elem*r_elem / D_elem;
        }
    }
}

void compute_zr(const int M, const int N, double *r, double *D, double* zr)
{
    dim3 blockDim = dim3(16, 16), gridDim = dim3((M+1)/16 + 1, (N+1)/16 + 1);
    kernel_compute_zr<<<gridDim, blockDim>>>(M, N, r, D, zr);
}

__global__ void kernel_compute_descent_derivs(const int M, const int N, double *descent, double *A_descent, double *descent_sqr, double *descent_A_descent)
{
    int i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i > 0 && i < M)
    {
        int j = threadIdx.y + blockIdx.y*blockDim.y;
        if (j > 0 && j < N)
        {
            int threadLinearIdx = i*(N+1) + j;

            double desc = descent[threadLinearIdx];
            double A_desc = A_descent[threadLinearIdx];

            descent_sqr[threadLinearIdx] = desc*desc;
            descent_A_descent[threadLinearIdx] = desc*A_desc;
        }
    }
}

void compute_descent_derivs(const int M, const int N, double *descent, double *A_descent, double *descent_sqr, double *descent_A_descent)
{
    dim3 blockDim = dim3(16, 16), gridDim = dim3((M+1)/16 + 1, (N+1)/16 + 1);
    kernel_compute_descent_derivs<<<gridDim, blockDim>>>(M, N, descent, A_descent, descent_sqr, descent_A_descent);
}


void solve_with_thrust(double precision, int& iteration_count, double *iteration, double *r, double *descent, double *A_descent, double scalar_product_weight, double zr_init, double inv_h_x_sqr, double inv_h_y_sqr, double step_init, int M, int N, double *D)
{
    double beta;
    double error;

    double zr = zr_init;
    double zr_next;
    double descent_A_descent;
    double descent_sqr;

    double step = step_init;

    int number_of_elements = (M + 1)*(N + 1);
    double* device_iteration;
    double* device_r;
    double* device_descent;
    double* device_A_descent;
    double* device_D;

    SAFE_CALL(cudaMalloc((void**) &device_iteration, number_of_elements*sizeof(double)));
    SAFE_CALL(cudaMalloc((void**) &device_r, number_of_elements*sizeof(double)));
    SAFE_CALL(cudaMalloc((void**) &device_descent, number_of_elements*sizeof(double)));
    SAFE_CALL(cudaMalloc((void**) &device_A_descent, number_of_elements*sizeof(double)));
    SAFE_CALL(cudaMalloc((void**) &device_D, number_of_elements*sizeof(double)));

    // cudaDeviceSynchronize();

    SAFE_CALL(cudaMemcpy(device_D, D, number_of_elements*sizeof(double), cudaMemcpyHostToDevice));

    SAFE_CALL(cudaMemcpy(device_iteration, iteration, number_of_elements*sizeof(double), cudaMemcpyHostToDevice));
    SAFE_CALL(cudaMemcpy(device_r, r, number_of_elements*sizeof(double), cudaMemcpyHostToDevice));
    SAFE_CALL(cudaMemcpy(device_descent, descent, number_of_elements*sizeof(double), cudaMemcpyHostToDevice));
    SAFE_CALL(cudaMemcpy(device_A_descent, A_descent, number_of_elements*sizeof(double), cudaMemcpyHostToDevice));

    // cudaDeviceSynchronize();

    thrust::device_vector<double> zr_next_vector(number_of_elements);
    thrust::fill(zr_next_vector.begin(), zr_next_vector.end(), 0.0);
    double *zr_next_vector_ptr = thrust::raw_pointer_cast(&zr_next_vector[0]);

    thrust::device_vector<double> descent_sqr_vector(number_of_elements);
    thrust::device_vector<double> descent_A_descent_vector(number_of_elements);
    
    double *descent_sqr_vector_ptr = thrust::raw_pointer_cast(&descent_sqr_vector[0]);
    double *descent_A_descent_vector_ptr = thrust::raw_pointer_cast(&descent_A_descent_vector[0]);

    int max_iterations = (N - 1) * (M - 1);
    // int max_iterations = 2;
    int iteration_number;
    for (iteration_number = 1; iteration_number <= max_iterations; iteration_number++)
    {
        
        update_iteration_and_r(M, N, device_iteration, step, device_descent, device_r, device_A_descent);

        // cudaDeviceSynchronize();

        compute_zr(M, N, device_r, device_D, zr_next_vector_ptr);
        zr_next = thrust::reduce(zr_next_vector.begin(), zr_next_vector.end(), 0.0, thrust::plus<double>());
        // zr_next = perform_reduce_sum(&zr_next_vector);

        beta = zr_next / zr;
        zr = zr_next;

        // cudaDeviceSynchronize();

        update_descent(M, N, device_descent, beta, device_r, device_D);

        // cudaDeviceSynchronize();

        update_A_descent(M, N, device_A_descent, device_descent, device_D, inv_h_x_sqr, inv_h_y_sqr);

        // cudaDeviceSynchronize();

        compute_descent_derivs(M, N, device_descent, device_A_descent, descent_sqr_vector_ptr, descent_A_descent_vector_ptr);

        descent_A_descent = thrust::reduce(descent_A_descent_vector.begin(), descent_A_descent_vector.end(), 0.0, thrust::plus<double>());
        descent_sqr = thrust::reduce(descent_sqr_vector.begin(), descent_sqr_vector.end(), 0.0, thrust::plus<double>());
        // descent_A_descent = perform_reduce_sum(&descent_A_descent_vector);
        // descent_sqr = perform_reduce_sum(&descent_sqr_vector);

        step = zr / descent_A_descent;

        error = std::sqrt(step*step*descent_sqr*scalar_product_weight);

        if (error < precision)
        {
            break;
        }

        // cudaDeviceSynchronize();
    }

    SAFE_CALL(cudaMemcpy(iteration, device_iteration, number_of_elements*sizeof(double), cudaMemcpyDeviceToHost));

    // cudaDeviceSynchronize();

    SAFE_CALL(cudaFree(device_iteration));
    SAFE_CALL(cudaFree(device_r));
    SAFE_CALL(cudaFree(device_descent));
    SAFE_CALL(cudaFree(device_A_descent));
    SAFE_CALL(cudaFree(device_D));

    iteration_count = iteration_number;
}


void solve_max_thrust(double precision, int& iteration_count, double *iteration, double *r, double *descent, double *A_descent, double scalar_product_weight, double zr_init, double inv_h_x_sqr, double inv_h_y_sqr, double step_init, int M, int N, double *D)
{
    double beta;
    double error;

    double zr = zr_init;
    double zr_next;
    double descent_A_descent;
    double descent_sqr;

    double step = step_init;

    int number_of_elements = (M + 1)*(N + 1);

    thrust::device_vector<double> device_iteration_vector(number_of_elements);
    thrust::copy(iteration, iteration+number_of_elements, device_iteration_vector.begin());

    thrust::device_vector<double> device_descent_vector(number_of_elements);
    thrust::copy(descent, descent+number_of_elements, device_descent_vector.begin());
    double *device_descent_vector_ptr = thrust::raw_pointer_cast(&device_descent_vector[0]);

    thrust::device_vector<double> device_r_vector(number_of_elements);
    thrust::copy(r, r+number_of_elements, device_r_vector.begin());

    thrust::device_vector<double> device_A_descent_vector(number_of_elements);
    thrust::copy(A_descent, A_descent+number_of_elements, device_A_descent_vector.begin());
    double *device_A_descent_vector_ptr = thrust::raw_pointer_cast(&device_A_descent_vector[0]);

    thrust::device_vector<double> device_D_vector(number_of_elements);
    thrust::copy(D, D+number_of_elements, device_D_vector.begin());
    double *device_D_vector_ptr = thrust::raw_pointer_cast(&device_D_vector[0]);

    thrust::device_vector<double> zr_next_vector(number_of_elements);
    thrust::fill(zr_next_vector.begin(), zr_next_vector.end(), 0.0);

    thrust::device_vector<double> descent_sqr_vector(number_of_elements);
    thrust::device_vector<double> descent_A_descent_vector(number_of_elements);

    thrust::device_vector<double> r_div_D(number_of_elements);

    int max_iterations = (N - 1) * (M - 1);
    // int max_iterations = 2;
    int iteration_number;
    for (iteration_number = 1; iteration_number <= max_iterations; iteration_number++)
    {
        thrust::transform(device_iteration_vector.begin(), device_iteration_vector.end(), device_descent_vector.begin(), device_iteration_vector.begin(), add_mul(step));
        thrust::transform(device_r_vector.begin(), device_r_vector.end(), device_A_descent_vector.begin(), device_r_vector.begin(), add_mul(-step));

        thrust::transform(device_r_vector.begin(), device_r_vector.end(), device_D_vector.begin(), zr_next_vector.begin(), sqr_div());
        zr_next = thrust::reduce(zr_next_vector.begin(), zr_next_vector.end());

        beta = zr_next / zr;
        zr = zr_next;

        thrust::transform(device_r_vector.begin(), device_r_vector.end(), device_D_vector.begin(), r_div_D.begin(), thrust::divides<double>());
        thrust::transform(r_div_D.begin(), r_div_D.end(), device_descent_vector.begin(), device_descent_vector.begin(), add_mul(beta));

        update_A_descent(M, N, device_A_descent_vector_ptr, device_descent_vector_ptr, device_D_vector_ptr, inv_h_x_sqr, inv_h_y_sqr);

        thrust::transform(device_descent_vector.begin(), device_descent_vector.end(), device_A_descent_vector.begin(), descent_A_descent_vector.begin(), thrust::multiplies<double>());

        descent_A_descent = thrust::reduce(descent_A_descent_vector.begin(), descent_A_descent_vector.end());
        descent_sqr = thrust::transform_reduce(device_descent_vector.begin(), device_descent_vector.end(), sqr(), 0, thrust::plus<double>());
        

        step = zr / descent_A_descent;

        error = std::sqrt(step*step*descent_sqr*scalar_product_weight);

        if (error < precision)
        {
            break;
        }
    }

    thrust::copy(device_iteration_vector.begin(), device_iteration_vector.end(), iteration);

    iteration_count = iteration_number;
}
