import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "hopgrasp_model"
for path in (MODEL_ROOT, MODEL_ROOT / "models", MODEL_ROOT / "pointnet2", MODEL_ROOT / "utils"):
    sys.path.insert(0, str(path))

from collision_detector import ModelFreeCollisionDetector
from graspnet import GraspNet_MSCQ, pred_decode
from heatmap import HeatmapSeedSelector, compute_xyz

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/scene350_ann1")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "predictions.npy")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-collision", action="store_true")
    return parser.parse_args()

def load_frame(data_dir, seed, point_count=20000):
    rgb = np.asarray(Image.open(data_dir / "rgb.png").convert("RGB"))
    depth_raw = np.asarray(Image.open(data_dir / "depth.png"))
    with (data_dir / "camera.json").open() as stream:
        camera = json.load(stream)
    intrinsic = np.asarray(camera["intrinsic"], dtype=np.float64)
    depth_scale = float(camera["depth_scale"])
    with np.load(data_dir / "instances.npz", allow_pickle=False) as item:
        object_map = item["object_map"].astype(np.int64)
        instance_map = item["instance_map"].astype(np.int64)
        sampling_mask = item["sampling_mask"].astype(bool)
    if any(x.shape != depth_raw.shape for x in (object_map, instance_map, sampling_mask)):
        raise ValueError("RGB-D and routing map shapes do not match")
    depth = depth_raw.astype(np.float32) / depth_scale
    cloud = compute_xyz(depth, intrinsic)
    valid = (depth_raw > 0) & sampling_mask
    raw_cloud = cloud[valid]
    raw_objects = object_map[valid]
    raw_instances = instance_map[valid]
    raw_pixels = np.flatnonzero(valid.reshape(-1))
    key = f"gc6d:{seed}:000350:0"
    frame_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
    rng = np.random.RandomState(frame_seed)
    if len(raw_cloud) >= point_count:
        indices = rng.choice(len(raw_cloud), point_count, replace=False)
    else:
        indices = np.concatenate(
            [np.arange(len(raw_cloud)), rng.choice(len(raw_cloud), point_count - len(raw_cloud), replace=True)]
        )
    return (
        rgb,
        depth,
        intrinsic,
        raw_cloud,
        raw_cloud[indices],
        raw_objects[indices],
        raw_instances[indices],
        raw_pixels[indices],
    )

def load_priors(path, max_objects=64, max_tokens=512):
    with np.load(path, allow_pickle=False) as item:
        source_ids = item["instance_ids"].astype(np.int64)
        source_latents = item["latents"].astype(np.float32)
        source_scales = item["scales"].astype(np.float32)
        source_translations = item["translations"].astype(np.float32)
        source_rotations = item["rotations"].astype(np.float32)
    count = min(len(source_ids), max_objects)
    latents = np.zeros((max_objects, max_tokens, 8), dtype=np.float32)
    mask = np.zeros((max_objects, max_tokens), dtype=bool)
    instance_ids = np.full(max_objects, -1, dtype=np.int64)
    scales = np.ones((max_objects, 3), dtype=np.float32)
    translations = np.zeros((max_objects, 3), dtype=np.float32)
    rotations = np.zeros((max_objects, 4), dtype=np.float32)
    rotations[:, 0] = 1
    token_count = min(source_latents.shape[1], max_tokens)
    latents[:count, :token_count] = source_latents[:count, :token_count]
    mask[:count, :token_count] = True
    instance_ids[:count] = source_ids[:count]
    scales[:count] = source_scales[:count]
    translations[:count] = source_translations[:count]
    rotations[:count] = source_rotations[:count]
    return latents, mask, instance_ids, scales, translations, rotations

def main():
    args = parse_args()
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("A CUDA-capable PyTorch installation is required")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rgb, depth, intrinsic, raw_cloud, points, objects, instances, pixels = load_frame(args.data, args.seed)
    selector = HeatmapSeedSelector(args.checkpoints / "heatmap.pth", args.device)
    guided_indices = selector.select(rgb, depth, intrinsic.astype(np.float32), pixels, objects)
    priors = load_priors(args.data / "object_priors.npz")
    batch = {
        "point_clouds": torch.from_numpy(points[None]).to(args.device),
        "object_instance_label": torch.from_numpy(instances[None]).to(args.device),
        "stage1_seed_inds": torch.from_numpy(guided_indices[None]).to(args.device),
        "sam3d_latents": torch.from_numpy(priors[0][None]).to(args.device),
        "sam3d_latent_mask": torch.from_numpy(priors[1][None]).to(args.device),
        "sam3d_valid_inst_ids": torch.from_numpy(priors[2][None]).to(args.device),
        "sam3d_scales": torch.from_numpy(priors[3][None]).to(args.device),
        "sam3d_translations": torch.from_numpy(priors[4][None]).to(args.device),
        "sam3d_rotations": torch.from_numpy(priors[5][None]).to(args.device),
    }
    model = GraspNet_MSCQ(
        input_feature_dim=0,
        num_view=300,
        num_angle=12,
        num_depth=4,
        cylinder_radius=0.08,
        hmin=-0.02,
        hmax_list=[0.01, 0.02, 0.03, 0.04],
        is_training=False,
        use_sam3d_latent_attention=True,
        sam3d_latent_dim=8,
        sam3d_latent_heads=4,
        sam3d_latent_gate_init=-8.0,
        use_sam3d_seed_pos=True,
    ).to(args.device)
    state = torch.load(args.checkpoints / "detector.pth", map_location=args.device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    with torch.no_grad():
        predictions = pred_decode(model(batch))[0][0].cpu().numpy().astype(np.float32)
    before_collision = len(predictions)
    if not args.no_collision and len(predictions):
        detector = ModelFreeCollisionDetector(raw_cloud, voxel_size=0.01)
        predictions = predictions[~detector.detect(predictions, approach_dist=0.05, collision_thresh=0.01)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, np.ascontiguousarray(predictions, dtype=np.float32))
    print(f"saved {len(predictions)} grasps ({before_collision} before collision filtering) to {args.output}")

if __name__ == "__main__":
    main()
