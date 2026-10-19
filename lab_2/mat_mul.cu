#include<cuda_runtime.h>
#include<bits/stdc++.h>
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

__global__ void matmul(const float* A, const float* B , float* C, int M , int K , int N)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if(col < N && row < M)
    {
        float sum = 0.0f;
        for(int k = 0 ; k < K ; k++)
        {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

void matmul_cpu(const float* A, const float* B , float* C, int M , int K , int N)
{
    for(int row = 0 ; row < M ; row++)
    {
        for(int col = 0 ; col < N ; col++)
        {
            float sum  = 0.0f;
            for(int k = 0 ; k < K ; k++)
            {
                sum += A[row * K + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}

bool close_enough(float got, float ref)
{
    if (!isfinite(got)) return false;
    float tolerance = 1.0e-3f + 1.0e-3f * fabs(ref);
    return fabs(got - ref) <= tolerance;
}

bool verify(const float* got, const float* ref, int count)
{
    for (int i = 0; i < count; ++i)
    {
        if (!close_enough(got[i], ref[i]))
        {
            cerr << "Mismatch at index " << i << ": got=" << got[i]
                 << " ref=" << ref[i] << " error=" << fabs(got[i] - ref[i]) << '\n';
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv)
{
    int M = 1, K = 1, N = 1;
    int block_x = 8, block_y = 8;
    for (int i = 1; i + 1 < argc; i += 2)
    {
        string arg = argv[i];
        int value = atoi(argv[i + 1]);
        if (arg == "--M")
        {
            M = value;
        }
        else if (arg == "--K")
        {
            K = value;
        }
        else if (arg == "--N")
        {
            N = value;
        }
        else if (arg == "--block_x")
        {
            block_x = value;
        }
        else if (arg == "--block_y")
        {
            block_y = value;
        }
    }

    dim3 block(block_x, block_y);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    size_t bytes_A = size_t(M) * K * sizeof(float);
    size_t bytes_B = size_t(K) * N * sizeof(float);
    size_t bytes_C = size_t(M) * N * sizeof(float);
    vector<float> A(M * K), B(K * N);
    vector<float> C(M * N, 0.0f), ref(M * N, 0.0f);

    for (int i = 0; i < M * K; ++i)
    {
        A[i] = (i + 1) % 7 / 7.0f;
    }
    for (int i = 0; i < K * N; ++i)
    {
        B[i] = (i + 1) % 11 / 11.0f;
    }

    matmul_cpu(A.data(), B.data(), ref.data(), M, K, N);

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes_B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_C, C.data(), bytes_C, cudaMemcpyHostToDevice));

    // Establish correctness before collecting performance measurements.
    matmul<<<grid, block>>>(d_A, d_B, d_C, M, K, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
    if (!verify(C.data(), ref.data(), M * N))
    {
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        return 1;
    }

    const int warmupRuns = 10;
    const int measuredRuns = 31;
    for (int i = 0; i < warmupRuns; ++i)
    {
        matmul_cpu(A.data(), B.data(), ref.data(), M, K, N);
    }
    vector<double> cpu_times(measuredRuns);
    for (int i = 0; i < measuredRuns; ++i)
    {
        auto cpu_start = chrono::steady_clock::now();
        matmul_cpu(A.data(), B.data(), ref.data(), M, K, N);
        auto cpu_stop = chrono::steady_clock::now();
        cpu_times[i] = chrono::duration<double, milli>(cpu_stop - cpu_start).count();
        // Use every result outside the timed region.
        if (!verify(C.data(), ref.data(), M * N)) return 1;
    }
    sort(cpu_times.begin(), cpu_times.end());
    double cpu_median_ms = cpu_times[measuredRuns / 2];

    for (int i = 0; i < warmupRuns; ++i)
    {
        matmul<<<grid, block>>>(d_A, d_B, d_C, M, K, N);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    vector<float> kernel_times(measuredRuns);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < measuredRuns; ++i)
    {
        CUDA_CHECK(cudaEventRecord(start));
        matmul<<<grid, block>>>(d_A, d_B, d_C, M, K, N);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_times[i], start, stop));
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    sort(kernel_times.begin(), kernel_times.end());
    float median_ms = kernel_times[measuredRuns / 2];
    CUDA_CHECK(cudaMemcpy(C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    bool pass = verify(C.data(), ref.data(), M * N);
    cout << (pass ? "PASS" : "FAIL") << " M=" << M << " K=" << K << " N=" << N
         << " block=(" << block_x << ',' << block_y << ")\n";
    cout << "Warm-ups: " << warmupRuns << " Repetitions: " << measuredRuns << '\n';
    cout << fixed << setprecision(6);
    cout << "Median CPU time: " << cpu_median_ms << " ms\n";
    cout << "Median GPU kernel time: " << median_ms << " ms\n";
    cout << "CPU/GPU speedup: " << cpu_median_ms / median_ms << "x\n\n";
    return pass ? 0 : 1;
}
