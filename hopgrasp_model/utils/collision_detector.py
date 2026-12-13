import numpy as np
import open3d as o3d

class ModelFreeCollisionDetector:
    def __init__(self, scene_points, voxel_size=0.005):
        self.finger_width = 0.01
        self.finger_length = 0.06
        self.voxel_size = voxel_size
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(scene_points)
        self.scene_points = np.asarray(cloud.voxel_down_sample(voxel_size).points)

    def detect(self, grasps, approach_dist=0.03, collision_thresh=0.05):
        approach_dist = max(approach_dist, self.finger_width)
        translations = grasps[:, 13:16]
        rotations = grasps[:, 4:13].reshape(-1, 3, 3)
        heights = grasps[:, 2, None]
        depths = grasps[:, 3, None]
        widths = grasps[:, 1, None]
        targets = np.matmul(self.scene_points[None] - translations[:, None], rotations)
        height_mask = (targets[:, :, 2] > -heights / 2) & (targets[:, :, 2] < heights / 2)
        finger_depth = (targets[:, :, 0] > depths - self.finger_length) & (targets[:, :, 0] < depths)
        beyond_left = targets[:, :, 1] > -(widths / 2 + self.finger_width)
        inside_left = targets[:, :, 1] < -widths / 2
        before_right = targets[:, :, 1] < widths / 2 + self.finger_width
        inside_right = targets[:, :, 1] > widths / 2
        bottom = (targets[:, :, 0] <= depths - self.finger_length) & (
            targets[:, :, 0] > depths - self.finger_length - self.finger_width
        )
        approach = (targets[:, :, 0] <= depths - self.finger_length - self.finger_width) & (
            targets[:, :, 0] > depths - self.finger_length - self.finger_width - approach_dist
        )
        left = height_mask & finger_depth & beyond_left & inside_left
        right = height_mask & finger_depth & before_right & inside_right
        lower = height_mask & beyond_left & before_right & bottom
        shifting = height_mask & beyond_left & before_right & approach
        occupied = (left | right | lower | shifting).sum(axis=1)
        voxel_volume = self.voxel_size**3
        finger_volume = heights * self.finger_length * self.finger_width / voxel_volume
        bottom_volume = heights * (widths + 2 * self.finger_width) * self.finger_width / voxel_volume
        approach_volume = heights * (widths + 2 * self.finger_width) * approach_dist / voxel_volume
        total_volume = (finger_volume * 2 + bottom_volume + approach_volume).reshape(-1)
        return occupied / (total_volume + 1e-6) > collision_thresh
