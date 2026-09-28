#include<iostream>
#include<string>
#include<chrono>
#include<iomanip>
#include<cuda_runtime.h>
#include<bits/stdc++.h>
#include<cmath>
#include<cstdlib>
using namespace std;

inline void cuda_check(cudaError_t e, const char* call, const char* file, int line)
{
    if (e != cudaSuccess)
    {
        fprintf(stderr, "CUDA error at %s:%d for %s: %s\n",
                file, line, call, cudaGetErrorString(e));
        exit(1);
    }
}
#define CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)

__global__ void vecadd_kernel(float* x , float* y , float* z, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < N )
    {
        z[i] = x[i] + y[i];
    }
}

void vecadd_cpu(float* x, float* y, float* z, int N)
{
    for(unsigned int i = 0; i < N; ++i)
    {
        z[i] = x[i] + y[i];
    }
}

bool verify(const float* got, const float* ref, int N, float tol)
{
    for (int i = 0; i < N; ++i)
    {
        if (std::fabs(got[i] - ref[i]) > tol)
        {
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv)
{
    int N = (argc > 1) ? std::atoi(argv[1]) : 1000;
    size_t bytes = size_t(N) * sizeof(float);
    vector<float> x(N, 1.0f), y(N, 2.0f);
    vector<float> got(N), ref(N);

    auto cpu_start = std::chrono::steady_clock::now();
    vecadd_cpu(x.data(), y.data(), ref.data(), N);
    auto cpu_end = std::chrono::steady_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    float *d_x, *d_y, *d_z;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_z, bytes));
    CUDA_CHECK(cudaMemcpy(d_x,x.data(),bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y,y.data(),bytes,cudaMemcpyHostToDevice));
    const int threadsPerBlock = 256;
    const int numBlocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    const int warmupRuns = 10;
    for (int i = 0; i < warmupRuns; ++i)
    {
        vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto kernel_start = std::chrono::steady_clock::now();
    vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto kernel_end = std::chrono::steady_clock::now();
    double kernel_ms = std::chrono::duration<double, std::milli>(kernel_end - kernel_start).count();

    auto gpu_start = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));
    vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), d_z, bytes, cudaMemcpyDeviceToHost));
    auto gpu_end = std::chrono::steady_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));

    auto full_gpu_start = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_z, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));
    vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), d_z, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));
    auto full_gpu_end = std::chrono::steady_clock::now();
    double full_gpu_ms = std::chrono::duration<double, std::milli>(full_gpu_end - full_gpu_start).count();

    bool pass = verify(got.data(), ref.data(), N, 1e-5f);
    cout << fixed << setprecision(6);
    cout << (pass ? "PASS" : "FAIL") << " N=" << N << '\n';
    cout << "CPU time: " << cpu_ms << " ms\n";
    cout << "GPU kernel time: " << kernel_ms << " ms\n";
    cout << "GPU (copies + kernel) time: " << gpu_ms << " ms\n";
    cout << "GPU (full) time: " << full_gpu_ms << " ms\n";
    if (pass)
    {
        cout << "CPU / GPU kernel speedup: " << cpu_ms / kernel_ms << "x\n";
        cout << "CPU / GPU (copies + kernel) speedup: " << cpu_ms / gpu_ms << "x\n";
        cout << "CPU / GPU full speedup: " << cpu_ms / full_gpu_ms << "x\n";
    }

    return pass ? 0 : 1;
}
