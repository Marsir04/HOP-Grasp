import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pointnet2_modules import PointnetSAModuleVotes
from pointnet2_util import index_points, square_distance


class TransformerBlock(nn.Module):
    def __init__(self, point_dim, model_dim, neighbors):
        super().__init__()
        self.fc1 = nn.Linear(point_dim, model_dim)
        self.fc2 = nn.Linear(model_dim, point_dim)
        self.fc_delta = nn.Sequential(
            nn.Linear(3, model_dim),
            nn.ReLU(),
            nn.Linear(model_dim, model_dim),
        )
        self.fc_gamma = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Linear(model_dim, model_dim),
        )
        self.w_qs = nn.Linear(model_dim, model_dim, bias=False)
        self.w_ks = nn.Linear(model_dim, model_dim, bias=False)
        self.w_vs = nn.Linear(model_dim, model_dim, bias=False)
        self.k = neighbors

    def forward(self, xyz, features):
        features = features.permute(0, 2, 1)
        neighbor_indices = square_distance(xyz, xyz).argsort()[:, :, : self.k]
        neighbor_xyz = index_points(xyz, neighbor_indices)
        residual = features
        encoded = self.fc1(features)
        query = self.w_qs(encoded)
        key = index_points(self.w_ks(encoded), neighbor_indices)
        value = index_points(self.w_vs(encoded), neighbor_indices)
        position = self.fc_delta(xyz[:, :, None] - neighbor_xyz)
        attention = self.fc_gamma(query[:, :, None] - key + position)
        attention = F.softmax(attention / np.sqrt(key.size(-1)), dim=-2)
        output = torch.einsum("bmnf,bmnf->bmf", attention, value + position)
        return (self.fc2(output) + residual).permute(0, 2, 1).contiguous()


class PointTransformerBackbone_light(nn.Module):
    def __init__(self, input_feature_dim=0):
        super().__init__()
        self.sa1 = PointnetSAModuleVotes(
            npoint=2048,
            radius=0.04,
            nsample=64,
            mlp=[input_feature_dim, 64, 64, 128],
            use_xyz=True,
            normalize_xyz=True,
        )
        self.sa2 = PointnetSAModuleVotes(
            npoint=1024,
            radius=0.1,
            nsample=32,
            mlp=[128, 128, 128, 256],
            use_xyz=True,
            normalize_xyz=True,
        )
        self.transformer1 = TransformerBlock(128, 128, 16)
        self.transformer2 = TransformerBlock(256, 256, 16)

    def forward(self, pointcloud, end_points):
        xyz = pointcloud[..., :3].contiguous()
        features = pointcloud[..., 3:].transpose(1, 2).contiguous() if pointcloud.size(-1) > 3 else None
        end_points["input_xyz"] = xyz
        xyz, features, first_indices = self.sa1(xyz, features)
        features = self.transformer1(xyz, features)
        xyz, features, second_indices = self.sa2(xyz, features)
        features = self.transformer2(xyz, features)
        end_points["fp2_features"] = features
        end_points["fp2_xyz"] = xyz
        end_points["fp2_inds"] = torch.gather(first_indices, 1, second_indices.long())
        return features, xyz, end_points
