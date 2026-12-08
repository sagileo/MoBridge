// Deterministic FP32 contiguous Philox normal sampling across CUDA architectures.
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <curand_kernel.h>

namespace {
constexpr int Block = 256;
constexpr int MaxGrid = 132 * (2048 / Block);
constexpr int Unroll = 4;

__global__ __launch_bounds__(Block, 4) void normal(
    float *out, uint64_t n, uint64_t seed, uint64_t offset) {
  uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  uint64_t rounds = (n - 1) / (stride * Unroll) + 1;
  curandStatePhilox4_32_10_t state;
  curand_init(seed, tid, offset, &state);
  for (uint64_t r = 0; r < rounds; ++r) {
    float4 values = curand_normal4(&state);
    #pragma unroll
    for (int lane = 0; lane < Unroll; ++lane) {
      uint64_t index = tid + stride * (r * Unroll + lane);
      if (index < n) out[index] = (&values.x)[lane];
    }
  }
}
}

extern "C" int philox_normal_cpu_output(float *out, uint64_t n, uint64_t seed,
                                        uint64_t offset, uint64_t *next_offset) {
  if (!out || !n || !next_offset || offset % 4 != 0 || n >= (uint64_t(1) << 29))
    return cudaErrorInvalidValue;
  auto grid = std::min<uint64_t>((n + Block - 1) / Block, MaxGrid);
  uint64_t increment = ((n - 1) / (Block * grid * Unroll) + 1) * 4;
  if (offset > UINT64_MAX - increment) return cudaErrorInvalidValue;
  float *device = nullptr;
  cudaError_t status = cudaMalloc(&device, n * sizeof(float));
  if (status != cudaSuccess) return status;
  normal<<<grid, Block>>>(device, n, seed, offset);
  status = cudaGetLastError();
  if (status == cudaSuccess)
    status = cudaMemcpy(out, device, n * sizeof(float), cudaMemcpyDeviceToHost);
  auto release = cudaFree(device);
  if (status != cudaSuccess) return status;
  if (release != cudaSuccess) return release;
  *next_offset = offset + increment;
  return cudaSuccess;
}

extern "C" const char *philox_cuda_error(int code) {
  return cudaGetErrorString(static_cast<cudaError_t>(code));
}
