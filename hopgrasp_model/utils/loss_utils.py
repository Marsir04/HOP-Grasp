import numpy as np
import torch

GRASP_MAX_WIDTH = 0.1
GRASP_MAX_TOLERANCE = 0.05

def generate_grasp_views(count=300, phi=(np.sqrt(5) - 1) / 2, center=np.zeros(3), radius=1):
    views = []
    for index in range(count):
        z = (2 * index + 1) / count - 1
        x = np.sqrt(1 - z**2) * np.cos(2 * index * np.pi * phi)
        y = np.sqrt(1 - z**2) * np.sin(2 * index * np.pi * phi)
        views.append([x, y, z])
    return torch.from_numpy((radius * np.asarray(views) + center).astype(np.float32))

def batch_viewpoint_params_to_matrix(towards, angles):
    axis_x = towards
    ones = torch.ones(axis_x.shape[0], dtype=axis_x.dtype, device=axis_x.device)
    zeros = torch.zeros(axis_x.shape[0], dtype=axis_x.dtype, device=axis_x.device)
    axis_y = torch.stack([-axis_x[:, 1], axis_x[:, 0], zeros], dim=-1)
    axis_y[torch.norm(axis_y, dim=-1) == 0, 1] = 1
    axis_x = axis_x / torch.norm(axis_x, dim=-1, keepdim=True)
    axis_y = axis_y / torch.norm(axis_y, dim=-1, keepdim=True)
    axis_z = torch.cross(axis_x, axis_y, dim=-1)
    sine = torch.sin(angles)
    cosine = torch.cos(angles)
    rotation_x = torch.stack(
        [ones, zeros, zeros, zeros, cosine, -sine, zeros, sine, cosine], dim=-1
    ).reshape(-1, 3, 3)
    basis = torch.stack([axis_x, axis_y, axis_z], dim=-1)
    return torch.matmul(basis, rotation_x)
