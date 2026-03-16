import os
import numpy as np


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """
    Convert COLMAP quaternion [qw, qx, qy, qz] to rotation matrix R (world-to-camera).

    Args:
        qvec: shape (4,)

    Returns:
        R: shape (3, 3)
    """
    qw, qx, qy, qz = qvec
    return np.array([
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qw * qz,     2 * qx * qz + 2 * qw * qy],
        [2 * qx * qy + 2 * qw * qz,     1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qw * qx],
        [2 * qx * qz - 2 * qw * qy,     2 * qy * qz + 2 * qw * qx,     1 - 2 * qx * qx - 2 * qy * qy],
    ], dtype=np.float64)


def parse_images_txt(images_txt_path: str):
    """
    Parse COLMAP images.txt.

    COLMAP images.txt alternates:
      line 1: image metadata
      line 2: 2D observations

    We only need line 1.

    Returns:
        records: list of dict with keys:
            image_id, qvec, tvec, camera_id, image_name
    """
    records = []

    with open(images_txt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        parts = line.split()

        # Metadata line must have at least:
        # IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
        if len(parts) < 10:
            continue

        # Second lines of images.txt are 2D points, usually much longer and do not fit the format.
        try:
            image_id = int(parts[0])
            qvec = np.array(list(map(float, parts[1:5])), dtype=np.float64)
            tvec = np.array(list(map(float, parts[5:8])), dtype=np.float64)
            camera_id = int(parts[8])
            image_name = parts[9]
        except ValueError:
            continue

        records.append({
            "image_id": image_id,
            "qvec": qvec,
            "tvec": tvec,
            "camera_id": camera_id,
            "image_name": image_name,
        })

    return records


def main():
    images_txt_path = "./colmap/sparse_txt/images.txt"
    output_dir = "./outputs"
    output_path = os.path.join(output_dir, "poses.txt")

    os.makedirs(output_dir, exist_ok=True)

    records = parse_images_txt(images_txt_path)

    # Sort by image name for cleaner output
    records = sorted(records, key=lambda x: x["image_name"])

    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            qvec = rec["qvec"]
            tvec = rec["tvec"]

            # COLMAP stores world-to-camera:
            # x_cam = R * x_world + t
            R_wc = qvec2rotmat(qvec)
            t_wc = tvec.reshape(3, 1)

            # Convert to camera-to-world
            R_cw = R_wc.T
            C = -R_wc.T @ t_wc   # camera center in world coordinates

            T_cw = np.eye(4, dtype=np.float64)
            T_cw[:3, :3] = R_cw
            T_cw[:3, 3] = C[:, 0]

            flat = T_cw.reshape(-1)

            f.write(
                rec["image_name"] + " " + " ".join(f"{x:.12f}" for x in flat) + "\n"
            )

    print(f"Saved {len(records)} poses to {output_path}")


if __name__ == "__main__":
    main()