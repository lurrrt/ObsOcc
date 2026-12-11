import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange
from mmengine.model import BaseModule
from mmengine.registry import MODELS

from ...encoder.gaussianformer.utils import (
    GaussianPrediction,
    get_rotation_matrix,
    safe_sigmoid,
)
from .ray_anchor_decoder import RayAnchorTransformerDecoder
from .voxel_memory import SceneVoxelBayesMemory, build_scene_storage_mapping


@MODELS.register_module()
class VGGTGaussianSegmentor(BaseModule):
    """Monocular ObsOcc predictor with the ray-organized Gaussian decoder."""

    def __init__(
        self,
        pretrained_path=None,
        frozen_backbone=False,
        freeze_blocks=0,
        semantic_dim=12,
        scale_range=(0.01, 0.08),
        cuda_kwargs=None,
        num_bins=16,
        opacities_threshold=0.01,
        gradient_checkpointing=False,
        decoder_num_layers=2,
        decoder_embed_dims=256,
        decoder_num_heads=8,
        decoder_ffn_dim=512,
        decoder_num_levels=4,
        decoder_num_points=4,
        ray_self_attn=True,
        ray_cross_attn='deformable',
        query_use_anchor_proj=True,
        query_use_bin_embed=True,
        query_use_geom_pos=False,
        init_cfg=None,
        **kwargs,
    ):
        super().__init__(init_cfg=init_cfg)
        assert num_bins > 0
        assert semantic_dim == 12
        assert ray_cross_attn in ('deformable', None)

        from gpocc.model.vggt.models.vggt import VGGT

        if pretrained_path is None:
            pretrained_path = os.getenv('VGGT_MODEL', 'facebook/VGGT-1B')
        self.backbone = VGGT.from_pretrained(pretrained_path)

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.aggregator.gradient_checkpointing = gradient_checkpointing
        if not frozen_backbone:
            for parameter in self.backbone.aggregator.parameters():
                parameter.requires_grad = True
        if freeze_blocks > 0:
            assert not frozen_backbone
            for index in range(freeze_blocks):
                for block in (
                    self.backbone.aggregator.frame_blocks[index],
                    self.backbone.aggregator.global_blocks[index],
                ):
                    for parameter in block.parameters():
                        parameter.requires_grad = True

        self.gs_head = copy.deepcopy(self.backbone.depth_head)
        for parameter in self.gs_head.parameters():
            parameter.requires_grad = True
        self.backbone.depth_head = None
        self.backbone.camera_head = None
        self.backbone.point_head = None
        self.backbone.track_head = None

        self.frozen_backbone = frozen_backbone
        self.freeze_blocks = freeze_blocks
        self.semantic_dim = semantic_dim
        self.scale_range = scale_range
        self.num_bins = num_bins
        self.opacities_threshold = opacities_threshold

        from gpocc.model.head.gaussian_occ_head.ops.localagg_prob_gf2.local_aggregate_prob_gf2 import LocalAggregator

        self.aggregator = LocalAggregator(**cuda_kwargs)
        embed_dims = 256
        self.anchor_feat_layer = nn.Sequential(
            nn.Conv2d(128, embed_dims, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.Conv2d(embed_dims, embed_dims, kernel_size=2, stride=2),
        )
        self.anchor_depth_pred = nn.Sequential(
            nn.Conv2d(embed_dims, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.bins_emb = nn.Embedding(num_bins, embed_dims)
        self.depth_scale_layer = nn.Conv2d(embed_dims, 1, kernel_size=1)
        self.ray_anchor_decoder = RayAnchorTransformerDecoder(
            embed_dims=decoder_embed_dims,
            num_layers=decoder_num_layers,
            num_heads=decoder_num_heads,
            ffn_dim=decoder_ffn_dim,
            memory_dims=[
                projection.out_channels
                for projection in self.gs_head.projects[:decoder_num_levels]
            ],
            num_levels=decoder_num_levels,
            num_points=decoder_num_points,
            use_geom_pos=query_use_geom_pos,
            ray_self_attn=ray_self_attn,
            ray_cross_attn=ray_cross_attn,
            query_use_anchor_proj=query_use_anchor_proj,
            query_use_bin_embed=query_use_bin_embed,
        )
        self.decoder_attr_head = nn.Sequential(
            nn.Linear(decoder_embed_dims, decoder_embed_dims),
            nn.ReLU(),
            nn.Linear(decoder_embed_dims, semantic_dim + 3 + 4 + 1),
        )

    def init_weights(self):
        pass

    def forward_backbone(self, imgs):
        aggregated_tokens_list, patch_start_idx = self.backbone.aggregator(
            images=imgs,
            freeze_blocks=None if self.frozen_backbone else self.freeze_blocks,
        )
        return aggregated_tokens_list, patch_start_idx

    def prepare_gaussian_args(self, gaussians, metas):
        means = gaussians.means
        batch_size, num_gaussians, _ = means.shape
        means_h = F.pad(means, (0, 1), value=1)
        cam2world = torch.stack([meta['cam2world'] for meta in metas]).float().cuda()
        means = einsum(cam2world, means_h, 'b n k, b j k -> b j n')[..., :3]

        scales = gaussians.scales
        semantics = gaussians.semantics
        opacities = gaussians.opacities
        if opacities.numel() == 0:
            opacities = torch.ones_like(semantics[..., :1], requires_grad=False)

        scale_matrix = torch.zeros(
            batch_size,
            num_gaussians,
            3,
            3,
            dtype=means.dtype,
            device=means.device,
        )
        scale_matrix[..., 0, 0] = scales[..., 0]
        scale_matrix[..., 1, 1] = scales[..., 1]
        scale_matrix[..., 2, 2] = scales[..., 2]
        rotation = get_rotation_matrix(gaussians.rotations)
        transform = torch.matmul(scale_matrix, rotation)
        covariance = torch.matmul(transform.transpose(-1, -2), transform)

        world_rotation = torch.stack([meta['cam2world'][:3, :3] for meta in metas]).cuda()
        world_rotation_t = rearrange(world_rotation, 'b h w -> b w h')
        world_rotation = world_rotation.unsqueeze(1).repeat(
            1, num_gaussians, 1, 1
        ).to(torch.float32)
        world_rotation_t = world_rotation_t.unsqueeze(1).repeat(
            1, num_gaussians, 1, 1
        ).to(torch.float32)
        covariance = torch.matmul(
            world_rotation, torch.matmul(covariance, world_rotation_t)
        )
        covariance_inv = covariance.double().inverse().to(covariance.dtype)
        return means, opacities, semantics, scales, covariance_inv

    @staticmethod
    def project_gaussian_reference(gaussian_xyz, intrinsics, image_height, image_width):
        z = gaussian_xyz[..., 2].clamp(min=1e-6)
        u = (
            intrinsics[:, None, None, 0, 0] * gaussian_xyz[..., 0] / z
            + intrinsics[:, None, None, 0, 2]
        )
        v = (
            intrinsics[:, None, None, 1, 1] * gaussian_xyz[..., 1] / z
            + intrinsics[:, None, None, 1, 2]
        )
        return torch.stack(
            [(u / image_width).clamp(0.0, 1.0), (v / image_height).clamp(0.0, 1.0)],
            dim=-1,
        )

    def _decode_gaussians(self, imgs, metas):
        if self.frozen_backbone:
            with torch.no_grad():
                self.backbone.eval()
                aggregated_tokens, patch_start_idx = self.forward_backbone(imgs)
        else:
            aggregated_tokens, patch_start_idx = self.forward_backbone(imgs)

        anchor_features, memory_pyramid = self.gs_head.custom_forward(
            aggregated_tokens,
            images=imgs,
            patch_start_idx=patch_start_idx,
            return_pyramid=True,
        )
        anchor_features = self.anchor_feat_layer(anchor_features.flatten(0, 1))
        anchor_depth = self.anchor_depth_pred(anchor_features).sigmoid() * 8.0

        device, dtype = anchor_depth.device, anchor_depth.dtype
        batch_size, _, height, width = anchor_depth.shape
        image_height, image_width = imgs.shape[-2:]
        u, v = torch.meshgrid(
            torch.arange(width, device=device),
            torch.arange(height, device=device),
            indexing='xy',
        )
        uv = torch.stack([u, v, torch.ones_like(u)], dim=0).float()
        uv = uv.unsqueeze(0).repeat(batch_size, 1, 1, 1).to(dtype)
        intrinsics = torch.stack([meta['cam_k'] for meta in metas]).to(
            device=device, dtype=dtype
        )
        fx = intrinsics[:, 0, 0, None, None]
        fy = intrinsics[:, 1, 1, None, None]
        cx = intrinsics[:, 0, 2, None, None]
        cy = intrinsics[:, 1, 2, None, None]
        x = (uv[:, 0] / width * image_width - cx) / fx
        y = (uv[:, 1] / height * image_height - cy) / fy
        directions = F.normalize(
            torch.stack([x, y, torch.ones_like(x)], dim=1), dim=1, eps=1e-6
        )

        xyz = directions * anchor_depth
        directions = directions.unsqueeze(1).expand(
            -1, self.num_bins, -1, -1, -1
        )
        depth_scale = self.depth_scale_layer(anchor_features).sigmoid()
        depth_offset = (
            torch.linspace(0, 5, self.num_bins, device=device, dtype=dtype)[
                None, :, None, None
            ]
            * depth_scale
        )
        depth_offset_3d = depth_offset.unsqueeze(2)
        gaussian_xyz = xyz.unsqueeze(1) + directions * depth_offset_3d
        bin_depth = anchor_depth + depth_offset
        pe_features = torch.stack(
            [
                bin_depth / 8.0,
                depth_offset / 5.0,
                depth_scale.expand(-1, self.num_bins, -1, -1),
            ],
            dim=-1,
        )
        pe_features = rearrange(pe_features, 'b n h w c -> b (h w) n c')

        gaussian_points = rearrange(gaussian_xyz, 'b n c h w -> b (h w) n c')
        reference_points = self.project_gaussian_reference(
            gaussian_points, intrinsics, image_height, image_width
        )
        decoder_features = self.ray_anchor_decoder(
            anchor_feat=anchor_features,
            bin_embed=self.bins_emb.weight,
            memory_pyramid=[
                feature.flatten(0, 1)
                for feature in memory_pyramid[: self.ray_anchor_decoder.num_levels]
            ],
            reference_points=reference_points,
            gaussian_points=gaussian_points,
            pe_features=pe_features,
        )
        features = rearrange(decoder_features, 'b hw n c -> b (n hw) c')
        attributes = self.decoder_attr_head(features)
        xyz = rearrange(gaussian_xyz, 'b n c h w -> b (n h w) c')
        scales = safe_sigmoid(attributes[..., :3])
        scales = self.scale_range[0] + (self.scale_range[1] - self.scale_range[0]) * scales
        gaussian = GaussianPrediction(
            means=xyz,
            scales=scales,
            rotations=attributes[..., 3:7],
            opacities=safe_sigmoid(attributes[..., 7:8]),
            semantics=attributes[..., 8 : 8 + self.semantic_dim],
            feat=features,
            conf=None,
        )
        return gaussian, anchor_depth

    def forward(
        self,
        imgs=None,
        metas=None,
        points=None,
        label=None,
        grad_frames=None,
        test_mode=False,
        return_gaussian=False,
        **kwargs,
    ):
        assert imgs.shape[2] == 1, f'#view == 1, but got {imgs.shape[2]}'
        imgs = rearrange(imgs.squeeze(2), 'b f h w c -> b f c h w')
        gaussian, anchor_depth = self._decode_gaussians(imgs, metas)
        if return_gaussian:
            return dict(gaussian=gaussian), None, None

        sampled_xyz = torch.stack([
            meta['occ_xyz']
            if isinstance(meta['occ_xyz'], torch.Tensor)
            else torch.from_numpy(meta['occ_xyz']).cuda()
            for meta in metas
        ]).to(device=anchor_depth.device, dtype=torch.float32)
        scene_origin = torch.stack([meta['vox_origin'] for meta in metas]).cuda()
        scene_size = torch.stack([meta['scene_size'] for meta in metas]).cuda()
        scene_max = scene_origin + scene_size
        means, opacities, semantics, scales, covariance_inv = self.prepare_gaussian_args(
            gaussian, metas
        )

        predictions = []
        labels = []
        fov_masks = []
        for batch_index in range(len(sampled_xyz)):
            epsilon = 1e-3
            inside = (
                (means[batch_index, :, 0] > scene_origin[batch_index, 0] + epsilon)
                & (means[batch_index, :, 0] < scene_max[batch_index, 0] - epsilon)
                & (means[batch_index, :, 1] > scene_origin[batch_index, 1] + epsilon)
                & (means[batch_index, :, 1] < scene_max[batch_index, 1] - epsilon)
                & (means[batch_index, :, 2] > scene_origin[batch_index, 2] + epsilon)
                & (means[batch_index, :, 2] < scene_max[batch_index, 2] - epsilon)
            )
            if self.training and inside.sum() < 100:
                print(f'skip due to only {inside.sum()} points inside range')
                continue
            if not self.training:
                inside &= opacities[batch_index].squeeze(-1) > self.opacities_threshold

            if not self.training and not inside.any():
                semantic = torch.zeros(
                    sampled_xyz[batch_index].numel() // 3,
                    semantics.shape[-1],
                    device=semantics.device,
                    dtype=semantics.dtype,
                )
                occupancy = torch.zeros_like(semantic[:, 0])
            else:
                semantic, occupancy, _ = self.aggregator(
                    sampled_xyz[batch_index : batch_index + 1].flatten(1, 3),
                    means[batch_index][inside][None],
                    opacities[batch_index][inside][None],
                    semantics[batch_index][inside][None],
                    scales[batch_index][inside][None],
                    covariance_inv[batch_index][inside][None],
                    metas[batch_index],
                    scene_origin[batch_index],
                )

            semantic = semantic[:, :-1] * occupancy.unsqueeze(-1)
            empty = 1.0 - occupancy.unsqueeze(-1)
            predictions.append(
                torch.cat([-10.0 * torch.ones_like(empty), semantic, empty], dim=-1)
            )
            labels.append(label[batch_index])
            fov_masks.append(metas[batch_index]['fov_mask'])

        result = dict(
            depth_pred=anchor_depth,
            depth_gt=torch.stack([meta['depth_gt'] for meta in metas]),
            gaussian=gaussian,
        )
        if predictions:
            spatial_shape = label.shape[2:]
            result.update(
                ce_input=torch.stack(predictions).transpose(1, 2).unflatten(
                    -1, spatial_shape
                ),
                ce_label=torch.stack(labels).flatten(0, 1),
                fov_mask=torch.stack(fov_masks).bool(),
            )
        return result, None, None


@MODELS.register_module()
class VGGTGaussianSegmentorOnlineVoxel(VGGTGaussianSegmentor):
    """Training-free sparse Dirichlet mapping over transient frame Gaussians."""

    def __init__(self, *args, global_cuda_kwargs=None, voxel_bayes_cfg=None, **kwargs):
        super().__init__(*args, **kwargs)
        from gpocc.model.head.gaussian_occ_head.ops.localagg_prob_gf2.local_aggregate_prob_gf2 import LocalAggregator

        self.global_aggregator = LocalAggregator(**global_cuda_kwargs)
        self.voxel_bayes_cfg = voxel_bayes_cfg or {}
        self.scene_voxel_memories = None

    def scene_init(self, scene_metas):
        self.global_scene_dim = [meta['global_scene_dim'] for meta in scene_metas]
        self.global_scene_size = [meta['global_scene_size'] for meta in scene_metas]
        self.global_labels = [meta['global_labels'] for meta in scene_metas]
        self.global_xyz = [meta['global_pts'].float() for meta in scene_metas]
        self.global_scene_origin = [meta['global_scene_origin'] for meta in scene_metas]
        self.global_mask_thistime = [
            torch.zeros_like(meta['global_mask'], dtype=torch.bool, device='cuda')
            for meta in scene_metas
        ]

        self.scene_voxel_memories = []
        for batch_index, scene_meta in enumerate(scene_metas):
            storage_to_canonical, canonical_to_storage = build_scene_storage_mapping(
                self.global_xyz[batch_index].cuda(),
                torch.as_tensor(self.global_scene_origin[batch_index], device='cuda'),
                voxel_size=0.08,
            )
            self.scene_voxel_memories.append(
                SceneVoxelBayesMemory(
                    scene_dim=scene_meta['global_scene_dim'],
                    num_sem_classes=self.semantic_dim - 1,
                    device=torch.device('cuda'),
                    storage_to_canonical_ijk=storage_to_canonical,
                    canonical_to_storage_ijk=canonical_to_storage,
                    voxel_size=0.08,
                    **self.voxel_bayes_cfg,
                )
            )

    def update_global_mask(self, scene_metas, frame_idx=0):
        frame_masks = [
            meta[frame_idx]['mask_in_global_from_this'].bool().cuda()
            for meta in scene_metas
        ]
        self.global_mask_thistime = [
            previous | current
            for previous, current in zip(self.global_mask_thistime, frame_masks)
        ]

    def _aggregate_frame_gaussian_to_global(self, gaussian, metas):
        means, opacities, semantics, scales, covariance_inv = self.prepare_gaussian_args(
            gaussian, metas
        )
        frame_scores = []
        for batch_index, sampled_xyz in enumerate(self.global_xyz):
            sampled_xyz = sampled_xyz.to(device=means.device, dtype=torch.float32)
            scene_origin = metas[batch_index]['global_scene_origin'].to(
                device=means.device, dtype=torch.float32
            )
            scene_max = scene_origin + metas[batch_index]['global_scene_size'].to(
                device=means.device, dtype=torch.float32
            )
            epsilon = 1e-3
            inside = (
                (means[batch_index, :, 0] > scene_origin[0] + epsilon)
                & (means[batch_index, :, 0] < scene_max[0] - epsilon)
                & (means[batch_index, :, 1] > scene_origin[1] + epsilon)
                & (means[batch_index, :, 1] < scene_max[1] - epsilon)
                & (means[batch_index, :, 2] > scene_origin[2] + epsilon)
                & (means[batch_index, :, 2] < scene_max[2] - epsilon)
                & (opacities[batch_index].squeeze(-1) > self.opacities_threshold)
            )

            if inside.any():
                semantic, occupancy, _ = self.global_aggregator(
                    sampled_xyz[None].flatten(1, 3),
                    means[batch_index][inside][None],
                    opacities[batch_index][inside][None],
                    semantics[batch_index][inside][None],
                    scales[batch_index][inside][None],
                    covariance_inv[batch_index][inside][None],
                    metas[batch_index],
                    scene_origin,
                )
            else:
                semantic = torch.zeros(
                    sampled_xyz.numel() // 3,
                    semantics.shape[-1],
                    device=means.device,
                    dtype=semantics.dtype,
                )
                occupancy = torch.zeros_like(semantic[:, 0])

            semantic = semantic[:, :-1] * occupancy.unsqueeze(-1)
            empty = 1.0 - occupancy.unsqueeze(-1)
            scores = torch.cat(
                [-10.0 * torch.ones_like(empty), semantic, empty], dim=-1
            )
            frame_scores.append(
                scores.transpose(0, 1).unflatten(1, sampled_xyz.shape[:3]).contiguous()
            )
        return frame_scores

    def _build_global_result_dict(self, metas):
        predictions = [memory.export_labels() for memory in self.scene_voxel_memories]
        labels = []
        masks = []
        for batch_index, prediction in enumerate(predictions):
            label = self.global_labels[batch_index]
            if not isinstance(label, torch.Tensor):
                label = torch.from_numpy(label)
            label = label.to(device=prediction.device).clone()
            label[label == 0] = 12
            labels.append(label.long())
            masks.append(metas[batch_index]['mask_in_global_from_this'].bool())
        return dict(voxel_pred=predictions, ce_label=labels, fov_mask=masks)

    def forward(
        self,
        scenemeta=None,
        imgs=None,
        metas=None,
        points=None,
        label=None,
        frame_idx=0,
        grad_frames=False,
        test_mode=False,
        only_global=False,
    ):
        result, _, _ = super().forward(
            imgs=imgs,
            metas=metas,
            points=points,
            label=label,
            grad_frames=grad_frames,
            test_mode=test_mode,
        )
        if self.scene_voxel_memories is None:
            raise RuntimeError('scene_init must be called before forward')

        frame_scores = self._aggregate_frame_gaussian_to_global(result['gaussian'], metas)
        self.last_voxel_update_stats = []
        for batch_index, memory in enumerate(self.scene_voxel_memories):
            device = frame_scores[batch_index].device
            dtype = frame_scores[batch_index].dtype
            stats = memory.update_from_global_frame(
                global_ce_input=frame_scores[batch_index],
                global_valid_mask=metas[batch_index]['mask_in_global_from_this'].to(
                    device=device, dtype=torch.bool
                ),
                cam_world=metas[batch_index]['cam2world'][:3, 3].to(
                    device=device, dtype=dtype
                ),
                global_origin=metas[batch_index]['global_scene_origin'].to(
                    device=device, dtype=dtype
                ),
            )
            stats['frame_idx'] = int(frame_idx)
            self.last_voxel_update_stats.append(stats)
        return result, self._build_global_result_dict(metas)
