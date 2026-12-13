import torch
import torch.nn as nn
from torch.autograd import Function

import pointnet2._ext as _ext


class FurthestPointSampling(Function):
    @staticmethod
    def forward(ctx, xyz, count):
        return _ext.furthest_point_sampling(xyz, count)

    @staticmethod
    def backward(ctx, gradient=None):
        return None, None


furthest_point_sample = FurthestPointSampling.apply


class GatherOperation(Function):
    @staticmethod
    def forward(ctx, features, indices):
        _, channels, count = features.size()
        ctx.saved_dimensions = indices, channels, count
        return _ext.gather_points(features, indices)

    @staticmethod
    def backward(ctx, gradient):
        indices, _, count = ctx.saved_dimensions
        return _ext.gather_points_grad(gradient.contiguous(), indices, count), None


gather_operation = GatherOperation.apply


class ThreeNN(Function):
    @staticmethod
    def forward(ctx, unknown, known):
        squared_distance, indices = _ext.three_nn(unknown, known)
        return torch.sqrt(squared_distance), indices

    @staticmethod
    def backward(ctx, first=None, second=None):
        return None, None


three_nn = ThreeNN.apply


class ThreeInterpolate(Function):
    @staticmethod
    def forward(ctx, features, indices, weights):
        source_count = features.size(2)
        ctx.saved_values = indices, weights, source_count
        return _ext.three_interpolate(features, indices, weights)

    @staticmethod
    def backward(ctx, gradient):
        indices, weights, source_count = ctx.saved_values
        return _ext.three_interpolate_grad(gradient.contiguous(), indices, weights, source_count), None, None


three_interpolate = ThreeInterpolate.apply


class GroupingOperation(Function):
    @staticmethod
    def forward(ctx, features, indices):
        source_count = features.size(2)
        ctx.saved_values = indices, source_count
        return _ext.group_points(features, indices)

    @staticmethod
    def backward(ctx, gradient):
        indices, source_count = ctx.saved_values
        return _ext.group_points_grad(gradient.contiguous(), indices, source_count), None


grouping_operation = GroupingOperation.apply


class BallQuery(Function):
    @staticmethod
    def forward(ctx, radius, count, xyz, centers):
        return _ext.ball_query(centers, xyz, radius, count)

    @staticmethod
    def backward(ctx, gradient=None):
        return None, None, None, None


ball_query = BallQuery.apply


class QueryAndGroup(nn.Module):
    def __init__(self, radius, count, use_xyz=True, ret_grouped_xyz=False, normalize_xyz=False, **unused):
        super().__init__()
        self.radius = radius
        self.count = count
        self.use_xyz = use_xyz
        self.ret_grouped_xyz = ret_grouped_xyz
        self.normalize_xyz = normalize_xyz

    def forward(self, xyz, centers, features=None):
        indices = ball_query(self.radius, self.count, xyz, centers)
        grouped_xyz = grouping_operation(xyz.transpose(1, 2).contiguous(), indices)
        grouped_xyz -= centers.transpose(1, 2).unsqueeze(-1)
        if self.normalize_xyz:
            grouped_xyz /= self.radius
        if features is None:
            grouped_features = grouped_xyz
        else:
            grouped_features = grouping_operation(features, indices)
            if self.use_xyz:
                grouped_features = torch.cat([grouped_xyz, grouped_features], dim=1)
        if self.ret_grouped_xyz:
            return grouped_features, grouped_xyz
        return grouped_features


class CylinderQuery(Function):
    @staticmethod
    def forward(ctx, radius, minimum_height, maximum_height, count, xyz, centers, rotations):
        return _ext.cylinder_query(
            centers,
            xyz,
            rotations,
            radius,
            minimum_height,
            maximum_height,
            count,
        )

    @staticmethod
    def backward(ctx, gradient=None):
        return (None,) * 7


cylinder_query = CylinderQuery.apply


class CylinderQueryAndGroup(nn.Module):
    def __init__(self, radius, minimum_height, maximum_height, count, use_xyz=True):
        super().__init__()
        self.radius = radius
        self.minimum_height = minimum_height
        self.maximum_height = maximum_height
        self.count = count
        self.use_xyz = use_xyz

    def forward(self, xyz, centers, rotations, features=None):
        batch, center_count, _ = centers.size()
        indices = cylinder_query(
            self.radius,
            self.minimum_height,
            self.maximum_height,
            self.count,
            xyz,
            centers,
            rotations.view(batch, center_count, 9),
        )
        grouped_xyz = grouping_operation(xyz.transpose(1, 2).contiguous(), indices)
        grouped_xyz -= centers.transpose(1, 2).unsqueeze(-1)
        grouped_xyz = torch.matmul(
            grouped_xyz.permute(0, 2, 3, 1).contiguous(),
            rotations,
        ).permute(0, 3, 1, 2).contiguous()
        if features is None:
            return grouped_xyz
        grouped_features = grouping_operation(features, indices)
        if self.use_xyz:
            return torch.cat([grouped_xyz, grouped_features], dim=1)
        return grouped_features
