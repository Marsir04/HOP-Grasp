import torch
import torch.nn as nn
import torch.nn.functional as F

import pytorch_utils
from loss_utils import batch_viewpoint_params_to_matrix, generate_grasp_views
from pointnet2_utils import CylinderQueryAndGroup


class ApproachNet(nn.Module):
    def __init__(self, num_view, seed_feature_dim):
        super().__init__()
        self.num_view = num_view
        self.in_dim = seed_feature_dim
        self.conv1 = nn.Conv1d(self.in_dim, self.in_dim, 1)
        self.conv2 = nn.Conv1d(self.in_dim, 2 + self.num_view, 1)
        self.conv3 = nn.Conv1d(2 + self.num_view, 2 + self.num_view, 1)
        self.bn1 = nn.BatchNorm1d(self.in_dim)
        self.bn2 = nn.BatchNorm1d(2 + self.num_view)

    def forward(self, seed_xyz, seed_features, end_points):
        batch, seed_count, _ = seed_xyz.size()
        features = F.relu(self.bn1(self.conv1(seed_features)), inplace=True)
        features = F.relu(self.bn2(self.conv2(features)), inplace=True)
        features = self.conv3(features)
        objectness = features[:, :2]
        view_scores = features[:, 2 : 2 + self.num_view].transpose(1, 2).contiguous()
        top_scores, top_indices = torch.max(view_scores, dim=2)
        gather_indices = top_indices.view(batch, seed_count, 1, 1).expand(-1, -1, -1, 3)
        views = generate_grasp_views(self.num_view).to(features.device)
        views = views.view(1, 1, self.num_view, 3).expand(batch, seed_count, -1, -1)
        top_views = torch.gather(views, 2, gather_indices).squeeze(2)
        angles = torch.zeros(batch * seed_count, dtype=top_views.dtype, device=top_views.device)
        rotations = batch_viewpoint_params_to_matrix(-top_views.reshape(-1, 3), angles)
        end_points["objectness_score"] = objectness
        end_points["view_score"] = view_scores
        end_points["grasp_top_view_inds"] = top_indices
        end_points["grasp_top_view_score"] = top_scores
        end_points["grasp_top_view_xyz"] = top_views
        end_points["grasp_top_view_rot"] = rotations.view(batch, seed_count, 3, 3)
        return end_points


class CloudCrop(nn.Module):
    def __init__(self, sample_count, seed_feature_dim, cylinder_radius, minimum_height, maximum_heights):
        super().__init__()
        self.nsample = sample_count
        self.in_dim = seed_feature_dim
        self.cylinder_radius = cylinder_radius
        self.groupers = [
            CylinderQueryAndGroup(cylinder_radius, minimum_height, height, sample_count, use_xyz=True)
            for height in maximum_heights
        ]
        self.mlps = pytorch_utils.SharedMLP([self.in_dim, 64, 128, 256], bn=True)

    def forward(self, seed_xyz, pointcloud, rotations):
        batch, seed_count, _, _ = rotations.size()
        grouped = torch.stack(
            [grouper(pointcloud, seed_xyz, rotations) for grouper in self.groupers],
            dim=3,
        )
        grouped = grouped.view(batch, -1, seed_count * len(self.groupers), self.nsample)
        features = self.mlps(grouped)
        features = F.max_pool2d(features, kernel_size=[1, features.size(3)])
        return features.view(batch, -1, seed_count, len(self.groupers))


class OperationNet(nn.Module):
    def __init__(self, num_angle, num_depth):
        super().__init__()
        self.num_angle = num_angle
        self.num_depth = num_depth
        self.conv1 = nn.Conv1d(256, 128, 1)
        self.conv2 = nn.Conv1d(128, 128, 1)
        self.conv3 = nn.Conv1d(128, 3 * num_angle, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)

    def forward(self, features, end_points):
        batch, _, seed_count, depth_count = features.size()
        features = features.view(batch, -1, seed_count * depth_count)
        features = F.relu(self.bn1(self.conv1(features)), inplace=True)
        features = F.relu(self.bn2(self.conv2(features)), inplace=True)
        features = self.conv3(features).view(batch, -1, seed_count, depth_count)
        end_points["grasp_score_pred"] = features[:, : self.num_angle]
        end_points["grasp_angle_cls_pred"] = features[:, self.num_angle : 2 * self.num_angle]
        end_points["grasp_width_pred"] = features[:, 2 * self.num_angle : 3 * self.num_angle]
        return end_points


class ToleranceNet(nn.Module):
    def __init__(self, num_angle, num_depth):
        super().__init__()
        self.conv1 = nn.Conv1d(256, 128, 1)
        self.conv2 = nn.Conv1d(128, 128, 1)
        self.conv3 = nn.Conv1d(128, num_angle, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)

    def forward(self, features, end_points):
        batch, _, seed_count, depth_count = features.size()
        features = features.view(batch, -1, seed_count * depth_count)
        features = F.relu(self.bn1(self.conv1(features)), inplace=True)
        features = F.relu(self.bn2(self.conv2(features)), inplace=True)
        end_points["grasp_tolerance_pred"] = self.conv3(features).view(
            batch,
            -1,
            seed_count,
            depth_count,
        )
        return end_points
