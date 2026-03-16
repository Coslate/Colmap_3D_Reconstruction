import os
import numpy as np
import matplotlib.pyplot as plt


def load_poses(poses_txt_path: str):
    """
    Load poses.txt produced by export_poses.py

    Each line format:
        image_name + 16 numbers (4x4 camera-to-world matrix flattened row-major)

    Returns:
        names: list[str]
        poses: list[np.ndarray] each shape (4,4)
    """
    names = []
    poses = []

    with open(poses_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 17:
                continue

            name = parts[0]
            mat = np.array(list(map(float, parts[1:])), dtype=np.float64).reshape(4, 4)

            names.append(name)
            poses.append(mat)

    return names, poses


def set_axes_equal(ax):
    """
    Make 3D plot axes have equal scale.
    """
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


def main():
    poses_txt_path = "./outputs/poses.txt"
    output_dir = "./outputs"
    output_path = os.path.join(output_dir, "camera_poses.png")

    os.makedirs(output_dir, exist_ok=True)

    names, poses = load_poses(poses_txt_path)

    if len(poses) == 0:
        raise RuntimeError("No poses found in poses.txt")

    centers = np.array([pose[:3, 3] for pose in poses], dtype=np.float64)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        marker="o",
        markersize=2,
        linewidth=1,
    )

    # Draw sparse orientation axes for every k cameras
    step = max(1, len(poses) // 20)
    axis_len = 0.05 * np.linalg.norm(centers.max(axis=0) - centers.min(axis=0) + 1e-8)

    for i in range(0, len(poses), step):
        pose = poses[i]
        origin = pose[:3, 3]
        R = pose[:3, :3]

        x_axis = origin + axis_len * R[:, 0]
        y_axis = origin + axis_len * R[:, 1]
        z_axis = origin + axis_len * R[:, 2]

        ax.plot([origin[0], x_axis[0]], [origin[1], x_axis[1]], [origin[2], x_axis[2]])
        ax.plot([origin[0], y_axis[0]], [origin[1], y_axis[1]], [origin[2], y_axis[2]])
        ax.plot([origin[0], z_axis[0]], [origin[1], z_axis[1]], [origin[2], z_axis[2]])

    ax.set_title("Recovered Camera Poses")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    set_axes_equal(ax)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Saved pose visualization to {output_path}")


if __name__ == "__main__":
    main()