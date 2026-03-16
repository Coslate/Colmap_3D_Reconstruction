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

pcd = o3d.io.read_point_cloud("./outputs/sparse_points.ply")
#pcd = o3d.io.read_point_cloud("./gaussian-splatting/output/b64a9023-1/point_cloud/iteration_5000/point_cloud.ply")
pts_all = np.asarray(pcd.points)
colors_all = np.asarray(pcd.colors)

print("num points before filtering:", len(pts_all))

# 1.remove outliers
lo = np.percentile(pts_all, 1, axis=0)
hi = np.percentile(pts_all, 99, axis=0)
mask = np.all((pts_all >= lo) & (pts_all <= hi), axis=1)

pts = pts_all[mask]
colors = colors_all[mask] if len(colors_all) == len(pts_all) else np.array([])

print("num points after percentile filtering:", len(pts))

# 2. optional downsample
max_points = 20000
if len(pts) > max_points:
    idx = np.random.choice(len(pts), max_points, replace=False)
    pts = pts[idx]
    if len(colors) == len(mask.nonzero()[0]):
        colors = colors[idx]

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

if len(colors) == len(pts) and len(colors) > 0:
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, s=1.0)
else:
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.0)

ax.set_title("Sparse Reconstruction (Filtered)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
set_axes_equal(ax)

plt.tight_layout()
plt.savefig("./outputs/reconstruction_filtered.png", dpi=200)
print("saved to ./outputs/reconstruction_filtered.png")