<h1 align="center">HOP-Grasp</h1>

<p align="center">
  <strong>Heatmap-Guided Seed Allocation and Object-Prior Feature Fusion<br>
  for 6-DoF Grasp Detection under Heavy Occlusion</strong>
</p>

<p align="center">
  Tianxiao Xu and Youze Wang<br>
  Fudan University · <strong>AAAI 2027</strong>
</p>

<p align="center">
  <a href="appendix.pdf">Online appendix (PDF)</a> ·
  <a href="#environment">Setup</a> ·
  <a href="#inference">Inference</a>
</p>

![HOP-Grasp pipeline showing heatmap-guided seed allocation, coarse-shape prior construction, object-prior feature fusion, and grasp prediction](assets/hop_grasp_pipeline.png)

## TODO

- [ ] Upload the complete training code.

## Online appendix

| Section | Topic | Page |
| --- | --- | --- |
| A.1 | Heatmap inputs, architecture, training targets and seed allocation | [1](appendix.pdf#page=1) |
| A.2 | Coarse-shape priors, point sampling and coordinate conventions | [2](appendix.pdf#page=2) |
| A.3 | Object-prior feature fusion, projection MLPs and optimization | [2–3](appendix.pdf#page=2) |

## Inference example

This repository contains a single-frame inference example and one
GraspClutter6D sample: scene 350, annotation 1
(`scene=000350`, `image_id=000001`, RealSense D415).

The sample includes RGB-D input, camera intrinsics, precomputed object-routing
maps, and SAM 3D coarse-shape priors. The script executes
geometry-aware heatmap seed allocation, multi-scale grasp detection,
object-prior feature fusion, grasp decoding, and model-free collision
filtering.

## Environment

The package was tested with Python 3.9.25, PyTorch 2.1.0 + CUDA 11.8,
NumPy 1.23.4, Pillow 11.3.0, and Open3D 0.19.0. A CUDA GPU and a CUDA compiler
compatible with the installed PyTorch build are required. Install a CUDA-enabled
PyTorch build before compiling the PointNet++ extension. Run the following
commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install ./hopgrasp_model/pointnet2
```

No network access or external dataset path is required at inference time.

## Inference

```bash
python infer.py
```

The default output is `predictions.npy`, a contiguous `float32` array of
shape `(N, 17)`. Each row stores score, width, height, depth, a flattened
3-by-3 rotation matrix, translation, and object ID. Use `--no-collision` to
save predictions before collision filtering. `--seed` controls the
deterministic point sampling and defaults to zero.

On the environment listed above, the default command produces 385 decoded
grasps and retains 225 after collision filtering.

## Package contents

```text
appendix.pdf                 additional method details (Sections A.1–A.3)
checkpoints/                 inference-only model state dictionaries
data/scene350_ann1/          one RGB-D frame and precomputed priors
hopgrasp_model/              detector, heatmap, and PointNet++ sources
infer.py                     single-frame inference entry point
```

The checkpoints contain tensors only. Training histories, optimizer states,
absolute paths, source-control metadata, and user information have been
removed.
