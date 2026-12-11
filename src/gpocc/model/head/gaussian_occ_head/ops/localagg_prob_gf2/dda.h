#pragma once

#include <torch/extension.h>

torch::Tensor RaymarchDDACUDA(
    const torch::Tensor& start_xyz,
    const torch::Tensor& target_ijk,
    const torch::Tensor& canonical_to_storage_ijk,
    int64_t scene_x,
    int64_t scene_y,
    int64_t scene_z);
