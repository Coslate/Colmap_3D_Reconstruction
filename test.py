import open3d as o3d
import numpy as np

pcd = o3d.io.read_point_cloud("./gaussian-splatting/output/b64a9023-1/point_cloud/iteration_5000/point_cloud.ply")
pts = np.asarray(pcd.points)
colors = np.asarray(pcd.colors)

print(pts.shape)
print(colors.shape)
print(colors[:5] if len(colors) > 0 else "no colors")