import torch


def square_distance(source, target):
    return torch.sum((source[:, :, None] - target[:, None]) ** 2, dim=-1)


def index_points(points, indices):
    shape = indices.size()
    flat = indices.reshape(shape[0], -1)
    gathered = torch.gather(points, 1, flat[..., None].expand(-1, -1, points.size(-1)))
    return gathered.reshape(*shape, -1)
