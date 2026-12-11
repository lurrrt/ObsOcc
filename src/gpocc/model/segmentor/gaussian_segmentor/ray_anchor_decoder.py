import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryMLPPE(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, pe_features):
        return self.mlp(pe_features)


class RayDeformableCrossAttention(nn.Module):
    def __init__(
        self,
        embed_dims,
        memory_dims,
        num_levels=4,
        num_points=4,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_points = num_points
        self.memory_proj = nn.ModuleList([nn.Conv2d(dim, embed_dims, kernel_size=1) for dim in memory_dims])
        self.offset_proj = nn.Linear(embed_dims, num_levels * num_points * 2)
        self.weight_proj = nn.Linear(embed_dims, num_levels * num_points)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.norm = nn.LayerNorm(embed_dims)

    def forward(self, query, memory_pyramid, reference_points):
        residual = query
        batch_size, num_query, _ = query.shape
        offsets = self.offset_proj(query).view(batch_size, num_query, self.num_levels, self.num_points, 2)
        weights = self.weight_proj(query).view(batch_size, num_query, self.num_levels, self.num_points)
        weights = weights.softmax(dim=-1).softmax(dim=-2)

        sampled = query.new_zeros(batch_size, num_query, self.embed_dims)
        for level_idx, memory in enumerate(memory_pyramid):
            memory = self.memory_proj[level_idx](memory)
            _, _, level_h, level_w = memory.shape
            level_offsets = torch.tanh(offsets[:, :, level_idx])
            scale = level_offsets.new_tensor([max(level_w - 1, 1), max(level_h - 1, 1)])
            level_points = reference_points[:, :, None, :] + level_offsets / scale
            level_points = level_points.clamp(0.0, 1.0)
            grid = level_points * 2.0 - 1.0

            level_value = query.new_zeros(batch_size, num_query, self.embed_dims)
            for point_idx in range(self.num_points):
                point_grid = grid[:, :, point_idx].unsqueeze(2)
                point_feat = F.grid_sample(
                    memory,
                    point_grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                ).squeeze(-1).transpose(1, 2)
                point_weight = weights[:, :, level_idx, point_idx].unsqueeze(-1)
                level_value = level_value + point_feat * point_weight
            sampled = sampled + level_value

        output = self.output_proj(sampled)
        return self.norm(residual + output)


class RayAnchorDecoderLayer(nn.Module):
    def __init__(
        self,
        embed_dims,
        num_heads,
        ffn_dim,
        memory_dims,
        num_levels=4,
        num_points=4,
        ray_self_attn=True,
        ray_self_attn_causal=False,
        ray_cross_attn='deformable',
    ):
        super().__init__()
        self.ray_self_attn = ray_self_attn
        self.ray_self_attn_causal = ray_self_attn_causal
        if ray_self_attn:
            self.self_attn = nn.MultiheadAttention(embed_dims, num_heads, batch_first=True)
            self.self_attn_norm = nn.LayerNorm(embed_dims)
        else:
            self.self_attn = None
            self.self_attn_norm = None
        if ray_cross_attn == 'deformable':
            self.cross_attn = RayDeformableCrossAttention(
                embed_dims=embed_dims,
                memory_dims=memory_dims,
                num_levels=num_levels,
                num_points=num_points,
            )
        elif ray_cross_attn is None:
            self.cross_attn = None
        else:
            raise ValueError(f'Unsupported ray cross attention: {ray_cross_attn}')
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ffn_dim, embed_dims),
        )
        self.ffn_norm = nn.LayerNorm(embed_dims)

    def forward(self, query, memory_pyramid, reference_points):
        if self.ray_self_attn:
            residual = query
            batch_size, num_ray, num_bins, embed_dims = query.shape
            query = query.flatten(0, 1)
            attn_mask = None
            if self.ray_self_attn_causal:
                attn_mask = torch.triu(
                    torch.ones(num_bins, num_bins, device=query.device, dtype=torch.bool),
                    diagonal=1,
                )
            attn_output, _ = self.self_attn(query, query, query, attn_mask=attn_mask, need_weights=False)
            query = self.self_attn_norm(residual.flatten(0, 1) + attn_output).unflatten(0, residual.shape[:2])

        batch_size, num_ray, num_bins, embed_dims = query.shape
        flat_query = query.reshape(batch_size, num_ray * num_bins, embed_dims)
        if self.cross_attn is not None:
            flat_reference = reference_points.reshape(batch_size, num_ray * num_bins, 2)
            flat_query = self.cross_attn(flat_query, memory_pyramid, flat_reference)
        flat_query = self.ffn_norm(flat_query + self.ffn(flat_query))
        return flat_query.view(batch_size, num_ray, num_bins, embed_dims)


class RayAnchorTransformerDecoder(nn.Module):
    def __init__(
        self,
        embed_dims,
        num_layers,
        num_heads,
        ffn_dim,
        memory_dims,
        num_levels=4,
        num_points=4,
        use_geom_pos=False,
        ray_self_attn=True,
        ray_self_attn_causal=False,
        ray_cross_attn='deformable',
        query_use_anchor_proj=True,
        query_use_bin_embed=True,
        query_use_mlp_pe=False,
        query_pe_hidden_dim=256,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.num_points = num_points
        self.use_geom_pos = use_geom_pos
        self.query_use_anchor_proj = query_use_anchor_proj
        self.query_use_bin_embed = query_use_bin_embed
        self.query_use_mlp_pe = query_use_mlp_pe
        self.anchor_proj = nn.Linear(embed_dims, embed_dims) if query_use_anchor_proj else nn.Identity()
        self.geom_proj = nn.Linear(3, embed_dims) if use_geom_pos else None
        self.mlp_pe = QueryMLPPE(3, query_pe_hidden_dim, embed_dims) if query_use_mlp_pe else None
        self.layers = nn.ModuleList(
            [
                RayAnchorDecoderLayer(
                    embed_dims=embed_dims,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    memory_dims=memory_dims,
                    num_levels=num_levels,
                    num_points=num_points,
                    ray_self_attn=ray_self_attn,
                    ray_self_attn_causal=ray_self_attn_causal,
                    ray_cross_attn=ray_cross_attn,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, anchor_feat, bin_embed, memory_pyramid, reference_points, gaussian_points=None, pe_features=None):
        batch_size, channels, height, width = anchor_feat.shape
        num_bins = bin_embed.shape[0]
        anchor_tokens = anchor_feat.permute(0, 2, 3, 1).reshape(batch_size, height * width, channels)
        anchor_tokens = self.anchor_proj(anchor_tokens)
        query = anchor_tokens[:, :, None, :].expand(-1, -1, num_bins, -1)
        if self.query_use_bin_embed:
            query = query + bin_embed[None, None]
        if self.query_use_mlp_pe and pe_features is not None:
            query = query + self.mlp_pe(pe_features)
        if self.use_geom_pos and gaussian_points is not None:
            query = query + self.geom_proj(gaussian_points)

        for layer in self.layers:
            query = layer(query, memory_pyramid, reference_points)
        return query
