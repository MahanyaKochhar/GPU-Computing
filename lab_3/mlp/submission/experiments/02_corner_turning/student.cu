// 02_corner_turning: standalone student.cu; copy into src/ and build with the supplied Makefile.
// setup uploads inputs only; compute evaluates all three FP32 layers on every call.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "params.h"
#include "problem.h"

namespace {
int s_batch, s_widths[4];
float *s_input = nullptr, *s_weights[3] = {}, *s_biases[3] = {};
float *s_hidden1 = nullptr, *s_hidden2 = nullptr, *s_output = nullptr;
dim3 s_grids[3], s_bias_grids[3];
cudaDeviceProp s_device{};

constexpr const char* EXPERIMENT = "02_corner_turning";
constexpr int TILE_WIDTH = 16;
constexpr int COARSEN_FACTOR = 1;

// Cooperative loads, two block barriers per phase, and independent edge checks.
template<int T>
__global__ void matmul_tiled(const float* X, const float* W, float* Y, int B, int K, int N) {
  __shared__ float Xs[T][T];
  __shared__ float Ws[T][T];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const size_t row = size_t(blockIdx.y) * T + ty;
  const size_t first_col = size_t(blockIdx.x) * T;
  const size_t col = first_col + tx;
  float sum = 0.0f;
  for (size_t base = 0; base < size_t(K); base += T) {
    Xs[ty][tx] = (row < size_t(B) && base + tx < size_t(K))
        ? X[row * K + base + tx] : 0.0f;
    // Load adjacent k indices of W[out][in], then read the other orientation.
    const size_t weight_row = first_col + ty;
    Ws[ty][tx] = (weight_row < size_t(N) && base + tx < size_t(K))
        ? W[weight_row * K + base + tx] : 0.0f;
    __syncthreads();  // Tile writes finish before any thread reads.
    for (int q = 0; q < T; ++q) {
      sum += Xs[ty][q] * Ws[tx][q];
    }
    __syncthreads();  // Readers finish before the next phase overwrites tiles.
  }
  if (row < size_t(B) && col < size_t(N)) {
    Y[row * N + col] = sum;
  }
}

__global__ void bias_relu(float* Y, const float* bias, size_t total, int N, bool relu) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += size_t(blockDim.x) * gridDim.x) {
    float value = Y[i] + bias[i % N];
    if (relu) value = fmaxf(value, 0.0f);
    Y[i] = value;
  }
}

[[noreturn]] void config_error(const char* message) {
  std::fprintf(stderr, "STUDENT_CONFIG_ERROR %s\n", message);
  std::exit(2);
}

size_t ceil_div(size_t value, size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

void query_device() {
  int device = 0, runtime = 0, driver = 0;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaGetDeviceProperties(&s_device, device));
  CHECK(cudaRuntimeGetVersion(&runtime));
  CHECK(cudaDriverGetVersion(&driver));
  const char* l4 = std::strstr(s_device.name, "L4");
  if (!l4 || (l4[2] != '\0' && l4[2] != ' '))
    config_error("use the course L4 allocation");
  std::printf("[student_device] name=%s uuid=", s_device.name);
  for (unsigned char byte : s_device.uuid.bytes) std::printf("%02x", unsigned(byte));
  std::printf(" cc=%d.%d sms=%d warp_size=%d max_threads_block=%d max_threads_sm=%d "
              "max_blocks_sm=%d regs_block=%d regs_sm=%d shared_block=%zu shared_sm=%zu "
              "l2_bytes=%d runtime=%d driver=%d\n",
              s_device.major, s_device.minor, s_device.multiProcessorCount, s_device.warpSize,
              s_device.maxThreadsPerBlock, s_device.maxThreadsPerMultiProcessor,
              s_device.maxBlocksPerMultiProcessor, s_device.regsPerBlock,
              s_device.regsPerMultiprocessor, s_device.sharedMemPerBlock,
              s_device.sharedMemPerMultiprocessor, s_device.l2CacheSize, runtime, driver);
}

void check_kernel(const void* kernel, dim3 block, const char* name) {
  cudaFuncAttributes attributes{};
  CHECK(cudaFuncGetAttributes(&attributes, kernel));
  const int threads = int(block.x * block.y * block.z);
  const bool fits = block.x <= unsigned(s_device.maxThreadsDim[0]) &&
      block.y <= unsigned(s_device.maxThreadsDim[1]) &&
      block.z <= unsigned(s_device.maxThreadsDim[2]) &&
      threads <= s_device.maxThreadsPerBlock && threads <= attributes.maxThreadsPerBlock &&
      attributes.sharedSizeBytes <= s_device.sharedMemPerBlock;
  int active_blocks = 0;
  if (fits) CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, kernel, threads, 0));
  const size_t warps = ceil_div(threads, s_device.warpSize);
  const double occupancy = double(active_blocks * warps) /
      (s_device.maxThreadsPerMultiProcessor / s_device.warpSize);
  std::printf("[student_kernel] name=%s threads=%d kernel_max_threads=%d registers=%d "
              "shared_bytes=%zu local_bytes=%zu active_blocks=%d estimated_occupancy=%.6f\n",
              name, threads, attributes.maxThreadsPerBlock, attributes.numRegs,
              attributes.sharedSizeBytes, attributes.localSizeBytes, active_blocks, occupancy);
  if (!fits || !active_blocks) config_error("kernel exceeds queried resource limits");
}

void upload(float** device, const float* host, size_t count) {
  CHECK(cudaMalloc(reinterpret_cast<void**>(device), count * sizeof(float)));
  CHECK(cudaMemcpy(*device, host, count * sizeof(float), cudaMemcpyHostToDevice));
}
}  // namespace

void mlp_student_setup(const MlpProblem& problem) {
  s_batch = problem.B;
  for (int i = 0; i < 4; ++i) s_widths[i] = problem.n[i];
  query_device();
  std::printf("[student_config] experiment=%s tile=%d coarsen=%d\n",
              EXPERIMENT, TILE_WIDTH, COARSEN_FACTOR);
  check_kernel(reinterpret_cast<const void*>(matmul_tiled<TILE_WIDTH>),
               dim3(TILE_WIDTH, TILE_WIDTH), "matmul_tiled");
  check_kernel(reinterpret_cast<const void*>(bias_relu), dim3(256), "bias_relu");
  for (int layer = 0; layer < MLP_LAYERS; ++layer) {
    const size_t gx = ceil_div(s_widths[layer + 1], TILE_WIDTH);
    const size_t gy = ceil_div(s_batch, TILE_WIDTH * COARSEN_FACTOR);
    if (gx > size_t(s_device.maxGridSize[0]) || gy > size_t(s_device.maxGridSize[1]))
      config_error("problem exceeds queried grid limits");
    s_grids[layer] = dim3(unsigned(gx), unsigned(gy));
    size_t bias_blocks = ceil_div(size_t(s_batch) * s_widths[layer + 1], 256);
    if (bias_blocks > size_t(s_device.maxGridSize[0])) bias_blocks = s_device.maxGridSize[0];
    s_bias_grids[layer] = dim3(unsigned(bias_blocks));
    upload(&s_weights[layer], problem.W[layer], size_t(s_widths[layer]) * s_widths[layer + 1]);
    upload(&s_biases[layer], problem.b[layer], s_widths[layer + 1]);
  }
  upload(&s_input, problem.X, size_t(s_batch) * s_widths[0]);
  CHECK(cudaMalloc(reinterpret_cast<void**>(&s_hidden1), size_t(s_batch) * s_widths[1] * sizeof(float)));
  CHECK(cudaMalloc(reinterpret_cast<void**>(&s_hidden2), size_t(s_batch) * s_widths[2] * sizeof(float)));
  CHECK(cudaMalloc(reinterpret_cast<void**>(&s_output), size_t(s_batch) * s_widths[3] * sizeof(float)));
}

void mlp_student_compute() {
  const float* inputs[3] = {s_input, s_hidden1, s_hidden2};
  float* outputs[3] = {s_hidden1, s_hidden2, s_output};
  for (int layer = 0; layer < MLP_LAYERS; ++layer) {
    const bool relu = layer < MLP_LAYERS - 1;
    matmul_tiled<TILE_WIDTH><<<s_grids[layer], dim3(TILE_WIDTH, TILE_WIDTH)>>>(
        inputs[layer], s_weights[layer], outputs[layer],
        s_batch, s_widths[layer], s_widths[layer + 1]);
    CHECK(cudaGetLastError());
    bias_relu<<<s_bias_grids[layer], 256>>>(outputs[layer], s_biases[layer],
        size_t(s_batch) * s_widths[layer + 1], s_widths[layer + 1], relu);
    CHECK(cudaGetLastError());
  }
}

void mlp_student_fetch(float* logits) {
  CHECK(cudaMemcpy(logits, s_output, size_t(s_batch) * s_widths[3] * sizeof(float), cudaMemcpyDeviceToHost));
}

void mlp_student_teardown() {
  CHECK(cudaFree(s_input));
  for (int layer = 0; layer < MLP_LAYERS; ++layer) {
    CHECK(cudaFree(s_weights[layer]));
    CHECK(cudaFree(s_biases[layer]));
    s_weights[layer] = s_biases[layer] = nullptr;
  }
  CHECK(cudaFree(s_hidden1));
  CHECK(cudaFree(s_hidden2));
  CHECK(cudaFree(s_output));
  s_input = s_hidden1 = s_hidden2 = s_output = nullptr;
}
