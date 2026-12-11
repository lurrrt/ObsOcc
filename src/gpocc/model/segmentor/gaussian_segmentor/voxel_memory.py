import torch

from gpocc.model.head.gaussian_occ_head.ops.localagg_prob_gf2.local_aggregate_prob_gf2 import _C


def build_scene_storage_mapping(global_xyz, global_origin, voxel_size):
    global_origin = global_origin.to(device=global_xyz.device, dtype=global_xyz.dtype)
    storage_to_canonical_ijk = torch.round(
        (global_xyz - global_origin.view(1, 1, 1, 3)) / voxel_size
    ).long()

    canonical_max = storage_to_canonical_ijk.view(-1, 3).amax(dim=0)
    canonical_shape = tuple(int(v.item()) + 1 for v in canonical_max)
    canonical_to_storage_ijk = torch.full(
        (*canonical_shape, 3),
        -1,
        device=global_xyz.device,
        dtype=torch.long,
    )

    sx, sy, sz = global_xyz.shape[:3]
    grid_x = torch.arange(sx, device=global_xyz.device).view(sx, 1, 1).expand(sx, sy, sz)
    grid_y = torch.arange(sy, device=global_xyz.device).view(1, sy, 1).expand(sx, sy, sz)
    grid_z = torch.arange(sz, device=global_xyz.device).view(1, 1, sz).expand(sx, sy, sz)

    canonical_to_storage_ijk[
        storage_to_canonical_ijk[..., 0],
        storage_to_canonical_ijk[..., 1],
        storage_to_canonical_ijk[..., 2],
    ] = torch.stack([grid_x, grid_y, grid_z], dim=-1)
    return storage_to_canonical_ijk, canonical_to_storage_ijk


class SceneVoxelBayesMemory:
    """Sparse Dirichlet belief over the endpoint-and-path update range."""

    def __init__(
        self,
        scene_dim,
        num_sem_classes,
        device,
        storage_to_canonical_ijk,
        canonical_to_storage_ijk,
        voxel_size=0.08,
        class_init_alpha=1e-6,
        update_mode='dirichlet',
        sparse_storage=True,
    ):
        assert update_mode == 'dirichlet'
        assert sparse_storage
        self.scene_dim = tuple(int(v) for v in scene_dim)
        self.num_classes = int(num_sem_classes) + 2  # ignore + semantics + empty
        self.device = device
        self.voxel_size = float(voxel_size)
        self.class_init_alpha = float(class_init_alpha)
        self.storage_to_canonical_ijk = storage_to_canonical_ijk.to(
            device=device, dtype=torch.long
        ).contiguous()
        self.canonical_to_storage_ijk = canonical_to_storage_ijk.to(
            device=device, dtype=torch.long
        ).contiguous()

        self.scene_sparse_flat = torch.empty(0, device=device, dtype=torch.int32)
        self.scene_class_alpha = torch.empty(
            (0, self.num_classes - 1), device=device, dtype=torch.float32
        )

    def _allocate_sparse_rows(self, flat_indices):
        flat_indices = flat_indices.to(torch.int32)
        if self.scene_sparse_flat.numel() == 0:
            self.scene_sparse_flat = flat_indices
            self.scene_class_alpha = torch.full(
                (flat_indices.numel(), self.num_classes - 1),
                self.class_init_alpha,
                device=self.device,
                dtype=torch.float32,
            )
            return torch.arange(flat_indices.numel(), device=self.device)

        positions = torch.searchsorted(self.scene_sparse_flat, flat_indices)
        clamped = positions.clamp_max(self.scene_sparse_flat.numel() - 1)
        missing = (positions == self.scene_sparse_flat.numel()) | (
            self.scene_sparse_flat[clamped] != flat_indices
        )
        if missing.any():
            missing_flat = flat_indices[missing]
            merged_flat = torch.cat([self.scene_sparse_flat, missing_flat])
            order = merged_flat.argsort()
            new_alpha = torch.full(
                (missing_flat.numel(), self.num_classes - 1),
                self.class_init_alpha,
                device=self.device,
                dtype=torch.float32,
            )
            self.scene_sparse_flat = merged_flat[order]
            self.scene_class_alpha = torch.cat(
                [self.scene_class_alpha, new_alpha], dim=0
            )[order]
            positions = torch.searchsorted(self.scene_sparse_flat, flat_indices)
        return positions

    def _persistent_state_stats(self):
        state_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (self.scene_sparse_flat, self.scene_class_alpha)
        )
        return dict(
            persistent_voxels=int(self.scene_sparse_flat.numel()),
            persistent_state_bytes=int(state_bytes),
        )

    def _raymarch_batch(self, start_xyz, target_canonical_ijk):
        if target_canonical_ijk.numel() == 0:
            return torch.empty(0, device=self.device, dtype=torch.long)
        visited = _C.raymarch_dda(
            start_xyz.to(device=self.device, dtype=torch.float32).contiguous(),
            target_canonical_ijk.to(
                device=self.device, dtype=torch.long
            ).contiguous(),
            self.canonical_to_storage_ijk,
            *self.scene_dim,
        )
        return visited.nonzero(as_tuple=False).squeeze(-1)

    def update_from_global_frame(
        self,
        global_ce_input,
        global_valid_mask,
        cam_world,
        global_origin,
    ):
        global_pred = global_ce_input.argmax(dim=0)
        occupied = (global_pred != 0) & (global_pred != self.num_classes - 1)
        support_mask = global_valid_mask.bool() & occupied
        if not support_mask.any():
            return dict(
                support_bins=0,
                occ_voxels=0,
                free_voxels=0,
                updated_voxels=0,
                range_mode='endpoint_path',
                **self._persistent_state_stats(),
            )

        occ_grid = support_mask.nonzero(as_tuple=False)
        occ_canonical_grid = self.storage_to_canonical_ijk[support_mask]
        occ_flat = (
            occ_grid[:, 0] * self.scene_dim[1] * self.scene_dim[2]
            + occ_grid[:, 1] * self.scene_dim[2]
            + occ_grid[:, 2]
        )

        cam_grid = (cam_world - global_origin) / self.voxel_size + 0.5
        free_flat = self._raymarch_batch(cam_grid, occ_canonical_grid)
        if free_flat.numel() > 0:
            occupied_flat_mask = torch.zeros(
                self.scene_dim[0] * self.scene_dim[1] * self.scene_dim[2],
                device=self.device,
                dtype=torch.bool,
            )
            occupied_flat_mask[occ_flat] = True
            free_flat = free_flat[~occupied_flat_mask[free_flat]]
            valid_flat = global_valid_mask.reshape(-1).bool()
            free_flat = free_flat[valid_flat[free_flat]]

        update_flat = torch.unique(torch.cat([free_flat, occ_flat]))
        frame_prob = torch.softmax(global_ce_input[1:], dim=0)
        frame_prob = frame_prob.permute(1, 2, 3, 0).reshape(
            -1, self.num_classes - 1
        )
        rows = self._allocate_sparse_rows(update_flat)
        self.scene_class_alpha.index_add_(0, rows, frame_prob[update_flat])

        stats = dict(
            support_bins=int(support_mask.sum().item()),
            occ_voxels=int(occ_flat.numel()),
            free_voxels=int(free_flat.numel()),
            updated_voxels=int(update_flat.numel()),
            range_mode='endpoint_path',
        )
        stats.update(self._persistent_state_stats())
        return stats

    def export_labels(self):
        scene_labels = torch.full(
            self.scene_dim,
            self.num_classes - 1,
            device=self.device,
            dtype=torch.uint8,
        )
        if self.scene_sparse_flat.numel() > 0:
            labels = self.scene_class_alpha.argmax(dim=-1).to(torch.uint8) + 1
            scene_labels.view(-1)[self.scene_sparse_flat] = labels
        return scene_labels
