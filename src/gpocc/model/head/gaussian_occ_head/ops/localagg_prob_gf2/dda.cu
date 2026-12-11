#include "dda.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

__global__ void RaymarchDDAKernel(
    const float* start,
    const int64_t* targets,
    int64_t num_targets,
    const int64_t* canonical_to_storage,
    int canonical_x,
    int canonical_y,
    int canonical_z,
    int scene_y,
    int scene_z,
    int* visited) {
  const int64_t ray = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ray >= num_targets) {
    return;
  }

  const int tx = static_cast<int>(targets[ray * 3]);
  const int ty = static_cast<int>(targets[ray * 3 + 1]);
  const int tz = static_cast<int>(targets[ray * 3 + 2]);
  int cx = static_cast<int>(floorf(start[0]));
  int cy = static_cast<int>(floorf(start[1]));
  int cz = static_cast<int>(floorf(start[2]));

  const float dx = static_cast<float>(tx) + 0.5f - start[0];
  const float dy = static_cast<float>(ty) + 0.5f - start[1];
  const float dz = static_cast<float>(tz) + 0.5f - start[2];
  const int sx = (dx > 0.0f) - (dx < 0.0f);
  const int sy = (dy > 0.0f) - (dy < 0.0f);
  const int sz = (dz > 0.0f) - (dz < 0.0f);

  const float adx = fabsf(dx);
  const float ady = fabsf(dy);
  const float adz = fabsf(dz);
  float tmax_x = INFINITY;
  float tmax_y = INFINITY;
  float tmax_z = INFINITY;
  float tdelta_x = INFINITY;
  float tdelta_y = INFINITY;
  float tdelta_z = INFINITY;
  if (adx >= 1e-8f) {
    const float boundary = dx > 0.0f ? static_cast<float>(cx + 1) : static_cast<float>(cx);
    tmax_x = fabsf(boundary - start[0]) / adx;
    tdelta_x = 1.0f / adx;
  }
  if (ady >= 1e-8f) {
    const float boundary = dy > 0.0f ? static_cast<float>(cy + 1) : static_cast<float>(cy);
    tmax_y = fabsf(boundary - start[1]) / ady;
    tdelta_y = 1.0f / ady;
  }
  if (adz >= 1e-8f) {
    const float boundary = dz > 0.0f ? static_cast<float>(cz + 1) : static_cast<float>(cz);
    tmax_z = fabsf(boundary - start[2]) / adz;
    tdelta_z = 1.0f / adz;
  }

  const int max_steps = abs(tx - cx) + abs(ty - cy) + abs(tz - cz);
  for (int step_idx = 0; step_idx < max_steps; ++step_idx) {
    if (cx == tx && cy == ty && cz == tz) {
      break;
    }
    if (cx >= 0 && cx < canonical_x && cy >= 0 && cy < canonical_y &&
        cz >= 0 && cz < canonical_z) {
      const int64_t map_offset =
          ((static_cast<int64_t>(cx) * canonical_y + cy) * canonical_z + cz) * 3;
      const int storage_x = static_cast<int>(canonical_to_storage[map_offset]);
      if (storage_x >= 0) {
        const int storage_y = static_cast<int>(canonical_to_storage[map_offset + 1]);
        const int storage_z = static_cast<int>(canonical_to_storage[map_offset + 2]);
        const int64_t flat =
            (static_cast<int64_t>(storage_x) * scene_y + storage_y) * scene_z + storage_z;
        atomicExch(visited + flat, 1);
      }
    }

    int axis = 0;
    float next_t = tmax_x;
    if (tmax_y < next_t) {
      axis = 1;
      next_t = tmax_y;
    }
    if (tmax_z < next_t) {
      axis = 2;
    }
    if (axis == 0) {
      cx += sx;
      tmax_x += tdelta_x;
    } else if (axis == 1) {
      cy += sy;
      tmax_y += tdelta_y;
    } else {
      cz += sz;
      tmax_z += tdelta_z;
    }
  }
}

}  // namespace

torch::Tensor RaymarchDDACUDA(
    const torch::Tensor& start_xyz,
    const torch::Tensor& target_ijk,
    const torch::Tensor& canonical_to_storage_ijk,
    int64_t scene_x,
    int64_t scene_y,
    int64_t scene_z) {
  TORCH_CHECK(start_xyz.is_cuda(), "start_xyz must be a CUDA tensor");
  TORCH_CHECK(target_ijk.is_cuda(), "target_ijk must be a CUDA tensor");
  TORCH_CHECK(canonical_to_storage_ijk.is_cuda(),
              "canonical_to_storage_ijk must be a CUDA tensor");
  TORCH_CHECK(start_xyz.scalar_type() == torch::kFloat32, "start_xyz must be float32");
  TORCH_CHECK(target_ijk.scalar_type() == torch::kInt64, "target_ijk must be int64");
  TORCH_CHECK(canonical_to_storage_ijk.scalar_type() == torch::kInt64,
              "canonical_to_storage_ijk must be int64");

  auto visited = torch::zeros(
      {scene_x * scene_y * scene_z},
      start_xyz.options().dtype(torch::kInt32));
  const int64_t num_targets = target_ijk.size(0);
  if (num_targets == 0) {
    return visited;
  }

  constexpr int threads = 256;
  const int blocks = static_cast<int>((num_targets + threads - 1) / threads);
  const auto shape = canonical_to_storage_ijk.sizes();
  RaymarchDDAKernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      start_xyz.contiguous().data_ptr<float>(),
      target_ijk.contiguous().data_ptr<int64_t>(),
      num_targets,
      canonical_to_storage_ijk.contiguous().data_ptr<int64_t>(),
      static_cast<int>(shape[0]),
      static_cast<int>(shape[1]),
      static_cast<int>(shape[2]),
      static_cast<int>(scene_y),
      static_cast<int>(scene_z),
      visited.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return visited;
}
