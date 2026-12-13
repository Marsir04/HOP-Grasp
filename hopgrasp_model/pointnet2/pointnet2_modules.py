from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

import pointnet2_utils
import pytorch_utils


class PointnetSAModuleVotes(nn.Module):
    def __init__(
        self,
        mlp: List[int],
        npoint=None,
        radius=None,
        nsample=None,
        bn=True,
        use_xyz=True,
        pooling="max",
        normalize_xyz=False,
        **unused,
    ):
        super().__init__()
        self.npoint = npoint
        self.pooling = pooling
        self.grouper = pointnet2_utils.QueryAndGroup(
            radius,
            nsample,
            use_xyz=use_xyz,
            ret_grouped_xyz=True,
            normalize_xyz=normalize_xyz,
        )
        channels = list(mlp)
        if use_xyz:
            channels[0] += 3
        self.mlp_module = pytorch_utils.SharedMLP(channels, bn=bn)

    def forward(self, xyz, features=None, inds=None):
        if inds is None:
            inds = pointnet2_utils.furthest_point_sample(xyz, self.npoint)
        new_xyz = pointnet2_utils.gather_operation(
            xyz.transpose(1, 2).contiguous(),
            inds,
        ).transpose(1, 2).contiguous()
        grouped_features, _ = self.grouper(xyz, new_xyz, features)
        new_features = self.mlp_module(grouped_features)
        if self.pooling != "max":
            raise ValueError(f"Unsupported pooling mode: {self.pooling}")
        new_features = F.max_pool2d(new_features, kernel_size=[1, new_features.size(3)])
        return new_xyz, new_features.squeeze(-1), inds
