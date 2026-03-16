import os
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)
    radius = 0.5 * max(x_range, y_range, z_range)
    ax.set_xlim3d([x_middle - radius, x_middle + radius])
    ax.set_ylim3d([y_middle - radius, y_middle + radius])
    ax.set_zlim3d([z_middle - radius, z_middle + radius])

os.makedirs("outputs", exist_ok=True)

pcd = o3d.io.read_point_cloud(
    "./gaussian-splatting/output/b64a9023-1/point_cloud/iteration_5000/point_cloud.ply"
)
pts = np.asarray(pcd.points)
colors = np.asarray(pcd.colors)

print("num points:", len(pts))

max_points = 30000
if len(pts) > max_points:
    idx = np.random.choice(len(pts), max_points, replace=False)
    pts = pts[idx]
    if len(colors) == len(np.asarray(pcd.points)):
        colors = colors[idx]

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

if len(colors) == len(pts) and len(colors) > 0:
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, s=0.5)
else:
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.5)

ax.set_title("Gaussian Splat Point Cloud")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
set_axes_equal(ax)

plt.tight_layout()
plt.savefig("./outputs/gaussian_point_cloud.png", dpi=200)
print("saved to ./outputs/gaussian_point_cloud.png")