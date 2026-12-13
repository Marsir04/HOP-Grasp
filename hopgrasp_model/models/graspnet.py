import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from loss_utils import GRASP_MAX_TOLERANCE, GRASP_MAX_WIDTH, batch_viewpoint_params_to_matrix
from modules import ApproachNet, CloudCrop, OperationNet, ToleranceNet
from pct_zh import PointTransformerBackbone_light
from pointnet2_utils import three_interpolate, three_nn


class GraspNetStage1(nn.Module):
    def __init__(self, input_feature_dim=0, num_view=300, **unused):
        super().__init__()
        self.backbone = PointTransformerBackbone_light(input_feature_dim)
        self.vpmodule = ApproachNet(num_view, 256)

    def forward(self, end_points):
        pointcloud = end_points["point_clouds"]
        seed_features, seed_xyz, end_points = self.backbone(pointcloud, end_points)
        guided_indices = end_points["stage1_seed_inds"].long()
        guided_xyz = torch.gather(pointcloud[:, :, :3], 1, guided_indices.unsqueeze(-1).expand(-1, -1, 3))
        distance, indices = three_nn(guided_xyz, seed_xyz)
        reciprocal = 1.0 / (distance + 1e-8)
        weights = reciprocal / torch.sum(reciprocal, dim=2, keepdim=True)
        guided_features = three_interpolate(seed_features, indices, weights)
        end_points["fp2_xyz"] = guided_xyz
        end_points["fp2_features"] = guided_features
        end_points["fp2_inds"] = guided_indices
        return self.vpmodule(guided_xyz, guided_features, end_points)


class SAM3DLatentCrossAttention(nn.Module):
    def __init__(
        self,
        local_dim=256,
        latent_dim=8,
        hidden_dim=256,
        num_heads=4,
        dropout=0.1,
        residual_logit_init=-8.0,
        use_seed_object_pos=False,
    ):
        super().__init__()
        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, local_dim),
        )
        self.use_seed_object_pos = use_seed_object_pos
        self.seed_pos_mlp = (
            nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, local_dim),
            )
            if use_seed_object_pos
            else None
        )
        self.query_norm = nn.LayerNorm(local_dim)
        self.latent_norm = nn.LayerNorm(local_dim)
        self.attn = nn.MultiheadAttention(local_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(local_dim),
            nn.Linear(local_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, local_dim),
        )
        self.residual_logit = nn.Parameter(torch.tensor(float(residual_logit_init)))

    @staticmethod
    def quaternion_to_matrix(quaternion):
        quaternion = F.normalize(quaternion, dim=-1)
        w, x, y, z = quaternion.unbind(-1)
        ww, xx, yy, zz = w * w, x * x, y * y, z * z
        wx, wy, wz = w * x, w * y, w * z
        xy, xz, yz = x * y, x * z, y * z
        return torch.stack(
            [
                torch.stack([ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)], dim=-1),
                torch.stack([2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)], dim=-1),
                torch.stack([2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz], dim=-1),
            ],
            dim=-2,
        )

    def object_local_position(self, seed_xyz, scale, translation, rotation):
        seed_xyz = seed_xyz * seed_xyz.new_tensor([-1.0, -1.0, 1.0])
        rotation = self.quaternion_to_matrix(rotation)
        centered = seed_xyz - translation
        local = torch.matmul(centered.unsqueeze(1), rotation.transpose(0, 1)).squeeze(1)
        return local / torch.clamp(scale, min=1e-4)

    def forward(self, features, end_points):
        batch, _, seed_count, depth_count = features.shape
        device = features.device
        local_features = features.mean(dim=3).transpose(1, 2).contiguous()
        seed_xyz = end_points["fp2_xyz"]
        point_instances = end_points["object_instance_label"].long()
        seed_indices = end_points["fp2_inds"].long()
        seed_instances = torch.gather(point_instances, 1, seed_indices)
        latents = end_points["sam3d_latents"].to(device=device, dtype=features.dtype)
        latent_masks = end_points["sam3d_latent_mask"].to(device=device).bool()
        valid_instances = end_points["sam3d_valid_inst_ids"].to(device=device).long()
        scales = end_points["sam3d_scales"].to(device=device, dtype=features.dtype)
        translations = end_points["sam3d_translations"].to(device=device, dtype=features.dtype)
        rotations = end_points["sam3d_rotations"].to(device=device, dtype=features.dtype)
        prior = torch.zeros_like(local_features)
        for batch_index in range(batch):
            for object_index in range(valid_instances.shape[1]):
                instance = valid_instances[batch_index, object_index]
                if instance.item() < 0:
                    continue
                selected = seed_instances[batch_index] == instance
                token_mask = latent_masks[batch_index, object_index]
                if not torch.any(selected) or not torch.any(token_mask):
                    continue
                query = local_features[batch_index, selected]
                if self.use_seed_object_pos:
                    local_position = self.object_local_position(
                        seed_xyz[batch_index, selected],
                        scales[batch_index, object_index],
                        translations[batch_index, object_index],
                        rotations[batch_index, object_index],
                    )
                    query = query + self.seed_pos_mlp(torch.clamp(local_position, min=-2.0, max=2.0))
                query = self.query_norm(query).unsqueeze(0)
                memory = self.latent_proj(latents[batch_index, object_index, token_mask])
                memory = self.latent_norm(memory).unsqueeze(0)
                attended, _ = self.attn(query, memory, memory, need_weights=False)
                prior[batch_index, selected] = (attended + self.ffn(attended)).squeeze(0)
        gate = torch.sigmoid(self.residual_logit)
        prior = prior.transpose(1, 2).unsqueeze(3).expand(-1, -1, -1, depth_count)
        return features + gate * prior


class GraspNetStage2_seed_features_multi_scale(nn.Module):
    def __init__(
        self,
        num_angle,
        num_depth,
        cylinder_radius,
        minimum_height,
        maximum_heights,
        sam3d_latent_dim=8,
        sam3d_latent_heads=4,
        sam3d_latent_gate_init=-8.0,
        use_sam3d_seed_pos=False,
        **unused,
    ):
        super().__init__()
        radii = [cylinder_radius * 0.25, cylinder_radius * 0.5, cylinder_radius * 0.75, cylinder_radius]
        self.crop1, self.crop2, self.crop3, self.crop4 = [
            CloudCrop(64, 3, radius, minimum_height, maximum_heights) for radius in radii
        ]
        self.operation = OperationNet(num_angle, num_depth)
        self.tolerance = ToleranceNet(num_angle, num_depth)
        self.fuse_multi_scale = nn.Conv1d(256 * 4, 256, 1)
        self.sam3d_latent_fusion = SAM3DLatentCrossAttention(
            local_dim=256,
            latent_dim=sam3d_latent_dim,
            hidden_dim=256,
            num_heads=sam3d_latent_heads,
            residual_logit_init=sam3d_latent_gate_init,
            use_seed_object_pos=use_sam3d_seed_pos,
        )
        self.gate_fusion = nn.Sequential(nn.Conv1d(256, 256, 1), nn.Sigmoid())

    def forward(self, end_points):
        pointcloud = end_points["input_xyz"]
        rotations = end_points["grasp_top_view_rot"]
        seed_xyz = end_points["fp2_xyz"]
        scales = [self.crop1, self.crop2, self.crop3, self.crop4]
        features = [crop(seed_xyz, pointcloud, rotations) for crop in scales]
        batch, _, seed_count, depth_count = features[0].size()
        fused = torch.cat(features, dim=1).view(batch, -1, seed_count * depth_count)
        fused = self.fuse_multi_scale(fused).view(batch, -1, seed_count, depth_count)
        seed_features = self.gate_fusion(end_points["fp2_features"]) * end_points["fp2_features"]
        fused = fused + seed_features.unsqueeze(3).repeat(1, 1, 1, depth_count)
        fused = self.sam3d_latent_fusion(fused, end_points)
        end_points = self.operation(fused, end_points)
        return self.tolerance(fused, end_points)


class GraspNet_MSCQ(nn.Module):
    def __init__(
        self,
        input_feature_dim=0,
        num_view=300,
        num_angle=12,
        num_depth=4,
        cylinder_radius=0.08,
        hmin=-0.02,
        hmax_list=None,
        sam3d_latent_dim=8,
        sam3d_latent_heads=4,
        sam3d_latent_gate_init=-8.0,
        use_sam3d_seed_pos=False,
        **unused,
    ):
        super().__init__()
        maximum_heights = hmax_list or [0.01, 0.02, 0.03, 0.04]
        self.view_estimator = GraspNetStage1(input_feature_dim, num_view)
        self.grasp_generator = GraspNetStage2_seed_features_multi_scale(
            num_angle,
            num_depth,
            cylinder_radius,
            hmin,
            maximum_heights,
            sam3d_latent_dim=sam3d_latent_dim,
            sam3d_latent_heads=sam3d_latent_heads,
            sam3d_latent_gate_init=sam3d_latent_gate_init,
            use_sam3d_seed_pos=use_sam3d_seed_pos,
        )

    def forward(self, end_points):
        return self.grasp_generator(self.view_estimator(end_points))


def pred_decode(end_points):
    predictions = []
    point_indices = []
    for batch_index in range(len(end_points["point_clouds"])):
        objectness = end_points["objectness_score"][batch_index].float()
        scores = end_points["grasp_score_pred"][batch_index].float()
        centers = end_points["fp2_xyz"][batch_index].float()
        approaches = -end_points["grasp_top_view_xyz"][batch_index].float()
        angle_logits = end_points["grasp_angle_cls_pred"][batch_index]
        widths = torch.clamp(1.2 * end_points["grasp_width_pred"][batch_index], 0, GRASP_MAX_WIDTH)
        tolerances = end_points["grasp_tolerance_pred"][batch_index]
        seed_indices = end_points["fp2_inds"][batch_index].long()
        angle_classes = torch.argmax(angle_logits, 0)
        angles = angle_classes.float() / 12 * np.pi
        gather_angles = angle_classes.unsqueeze(0)
        scores = torch.gather(scores, 0, gather_angles).squeeze(0)
        widths = torch.gather(widths, 0, gather_angles).squeeze(0)
        tolerances = torch.gather(tolerances, 0, gather_angles).squeeze(0)
        depth_classes = torch.argmax(scores, 1, keepdims=True)
        depths = (depth_classes.float() + 1) * 0.01
        scores = torch.gather(scores, 1, depth_classes)
        angles = torch.gather(angles, 1, depth_classes)
        widths = torch.gather(widths, 1, depth_classes)
        tolerances = torch.gather(tolerances, 1, depth_classes)
        foreground = torch.argmax(objectness, 0) == 1
        confidence = torch.softmax(objectness, dim=0)[1].unsqueeze(1)
        scores = scores * confidence
        scores = scores[foreground] * tolerances[foreground] / GRASP_MAX_TOLERANCE
        widths = widths[foreground]
        depths = depths[foreground]
        approaches = approaches[foreground]
        angles = angles[foreground]
        centers = centers[foreground]
        point_indices.append(seed_indices[foreground])
        count = angles.size(0)
        rotations = batch_viewpoint_params_to_matrix(approaches.view(count, 3), angles.view(count)).view(count, 9)
        heights = 0.02 * torch.ones_like(scores)
        object_ids = -torch.ones_like(scores)
        predictions.append(
            torch.cat([scores, widths, heights, depths, rotations, centers, object_ids], dim=-1)
        )
    return predictions, point_indices
