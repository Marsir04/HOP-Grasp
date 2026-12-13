from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, value):
        return self.net(value)

class GatedFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(channels * 2, channels, 1), nn.Sigmoid())
        self.out = nn.Conv2d(channels * 2, channels, 1, bias=False)

    def forward(self, rgb_feature, geometry_feature):
        gate = self.gate(torch.cat([rgb_feature, geometry_feature], dim=1))
        fused = rgb_feature + gate * geometry_feature
        return self.out(torch.cat([fused, rgb_feature], dim=1))

class GeometrySeedUNet(nn.Module):
    def __init__(self, out_channels=2, base=32):
        super().__init__()
        self.rgb1 = ConvBlock(3, base)
        self.rgb2 = ConvBlock(base, base * 2)
        self.rgb3 = ConvBlock(base * 2, base * 4)
        self.rgb4 = ConvBlock(base * 4, base * 8)
        self.geo1 = ConvBlock(7, base)
        self.geo2 = ConvBlock(base, base * 2)
        self.geo3 = ConvBlock(base * 2, base * 4)
        self.geo4 = ConvBlock(base * 4, base * 8)
        self.fuse1 = GatedFusion(base)
        self.fuse2 = GatedFusion(base * 2)
        self.fuse3 = GatedFusion(base * 4)
        self.fuse4 = GatedFusion(base * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, out_channels, 1)

    def forward(self, rgb, geometry):
        rgb1 = self.rgb1(rgb)
        geo1 = self.geo1(geometry)
        fused1 = self.fuse1(rgb1, geo1)
        rgb2 = self.rgb2(self.pool(fused1))
        geo2 = self.geo2(self.pool(geo1))
        fused2 = self.fuse2(rgb2, geo2)
        rgb3 = self.rgb3(self.pool(fused2))
        geo3 = self.geo3(self.pool(geo2))
        fused3 = self.fuse3(rgb3, geo3)
        rgb4 = self.rgb4(self.pool(fused3))
        geo4 = self.geo4(self.pool(geo3))
        fused4 = self.fuse4(rgb4, geo4)
        up3 = F.interpolate(self.up3(fused4), size=fused3.shape[-2:], mode="bilinear", align_corners=False)
        dec3 = self.dec3(torch.cat([up3, fused3], dim=1))
        up2 = F.interpolate(self.up2(dec3), size=fused2.shape[-2:], mode="bilinear", align_corners=False)
        dec2 = self.dec2(torch.cat([up2, fused2], dim=1))
        up1 = F.interpolate(self.up1(dec2), size=fused1.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.dec1(torch.cat([up1, fused1], dim=1)))

def compute_xyz(depth, intrinsic):
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x = (u - intrinsic[0, 2]) / intrinsic[0, 0] * depth
    y = (v - intrinsic[1, 2]) / intrinsic[1, 1] * depth
    return np.stack([x, y, depth], axis=-1).astype(np.float32)

def compute_normals(xyz, valid):
    dx = np.zeros_like(xyz)
    dy = np.zeros_like(xyz)
    dx[:, 1:-1] = xyz[:, 2:] - xyz[:, :-2]
    dy[1:-1] = xyz[2:] - xyz[:-2]
    normals = np.cross(dx, dy)
    normals /= np.clip(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6, None)
    normals[~valid] = 0
    normals[~np.isfinite(normals)] = 0
    return normals.astype(np.float32)

def compute_rays(height, width, intrinsic):
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    rays = np.stack(
        [(u - intrinsic[0, 2]) / intrinsic[0, 0], (v - intrinsic[1, 2]) / intrinsic[1, 1], np.ones_like(u)],
        axis=-1,
    )
    return (rays / np.clip(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-6, None)).astype(np.float32)

def resize(array, size):
    return np.asarray(Image.fromarray(array).resize((size[1], size[0]), Image.BILINEAR))

def preprocess(rgb, depth, intrinsic, size=(360, 640), depth_clip=1.5):
    rgb_small = np.asarray(Image.fromarray(rgb).resize((size[1], size[0]), Image.BILINEAR), dtype=np.float32) / 255.0
    rgb_small = (rgb_small - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    valid = depth > 0
    xyz = compute_xyz(depth, intrinsic)
    depth_normalized = np.clip(depth, 0, depth_clip) / depth_clip
    depth_normalized[~valid] = 0
    normals = compute_normals(xyz, valid)
    rays = compute_rays(*depth.shape, intrinsic)
    geometry = np.concatenate(
        [
            resize(depth_normalized.astype(np.float32), size)[..., None],
            np.stack([resize(normals[..., index], size) for index in range(3)], axis=-1),
            np.stack([resize(rays[..., index], size) for index in range(3)], axis=-1),
        ],
        axis=-1,
    ).astype(np.float32)
    rgb_tensor = torch.from_numpy(rgb_small.transpose(2, 0, 1))[None].float()
    geometry_tensor = torch.from_numpy(geometry.transpose(2, 0, 1))[None].float()
    return rgb_tensor, geometry_tensor

def allocate_quotas(instances, areas, scores, total=1024, minimum=16, epsilon=1e-3):
    base = minimum if minimum * len(instances) <= total else max(1, total // len(instances))
    quotas = {int(instance): base for instance in instances}
    remaining = total - base * len(instances)
    if remaining <= 0:
        return quotas
    weights = np.array(
        [np.sqrt(max(float(areas[int(instance)]), 1.0)) * (epsilon + max(float(scores[int(instance)]), 0.0)) for instance in instances],
        dtype=np.float64,
    )
    if weights.sum() <= 0:
        weights[:] = 1
    raw = weights / weights.sum() * remaining
    extra = np.floor(raw).astype(np.int64)
    order = np.argsort(-(raw - extra))
    extra[order[: remaining - int(extra.sum())]] += 1
    for instance, value in zip(instances, extra):
        quotas[int(instance)] += int(value)
    return quotas

def nms_select(candidates, quota, coordinates, scores, radius=8):
    order = candidates[np.argsort(-scores[candidates])]
    selected = []
    for index in order:
        if len(selected) == quota:
            break
        if all(float(np.sum((coordinates[index] - coordinates[other]) ** 2)) >= radius * radius for other in selected):
            selected.append(int(index))
    used = set(selected)
    for index in order:
        if len(selected) == quota:
            break
        if int(index) not in used:
            selected.append(int(index))
            used.add(int(index))
    return selected

class HeatmapSeedSelector:
    def __init__(self, checkpoint, device, total=1024):
        self.device = torch.device(device)
        self.total = total
        self.model = GeometrySeedUNet(out_channels=2).to(self.device)
        self.model.load_state_dict(torch.load(Path(checkpoint), map_location=self.device, weights_only=True))
        self.model.eval()

    @torch.no_grad()
    def select(self, rgb, depth, intrinsic, pixel_indices, instance_ids):
        rgb_tensor, geometry_tensor = preprocess(rgb, depth, intrinsic)
        logits = self.model(rgb_tensor.to(self.device), geometry_tensor.to(self.device))
        probability = torch.sigmoid(logits)
        probability = F.interpolate(probability, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        heatmap = probability[0].amax(dim=0).cpu().numpy()
        valid = (pixel_indices >= 0) & (pixel_indices < heatmap.size)
        scores = np.zeros(len(pixel_indices), dtype=np.float32)
        scores[valid] = heatmap.reshape(-1)[pixel_indices[valid]]
        routing_ids = np.asarray(instance_ids, dtype=np.int64)
        candidates = np.flatnonzero(valid & (routing_ids > 0))
        if len(candidates) == 0:
            return np.resize(np.arange(len(pixel_indices), dtype=np.int64), self.total)
        width = heatmap.shape[1]
        coordinates = np.stack([pixel_indices % width, pixel_indices // width], axis=1).astype(np.int32)
        instances = np.unique(routing_ids[candidates])
        areas = {int(instance): int(np.sum(routing_ids[candidates] == instance)) for instance in instances}
        top_scores = {}
        for instance in instances:
            values = scores[candidates[routing_ids[candidates] == instance]]
            count = max(1, min(64, len(values)))
            top_scores[int(instance)] = float(np.partition(values, -count)[-count:].mean())
        quotas = allocate_quotas(instances, areas, top_scores, self.total)
        selected = []
        selected_set = set()
        for instance in instances:
            local = candidates[routing_ids[candidates] == instance]
            for index in nms_select(local, quotas[int(instance)], coordinates, scores):
                if index not in selected_set:
                    selected.append(index)
                    selected_set.add(index)
        for index in candidates[np.argsort(-scores[candidates])]:
            if len(selected) == self.total:
                break
            if int(index) not in selected_set:
                selected.append(int(index))
                selected_set.add(int(index))
        if len(selected) < self.total:
            selected.extend(np.resize(np.asarray(selected or candidates, dtype=np.int64), self.total - len(selected)).tolist())
        return np.asarray(selected[: self.total], dtype=np.int64)
