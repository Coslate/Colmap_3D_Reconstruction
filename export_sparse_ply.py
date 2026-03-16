import os


def parse_points3d_txt(points3d_txt_path: str):
    """
    Parse COLMAP points3D.txt.

    Each valid line typically looks like:
    POINT3D_ID X Y Z R G B ERROR TRACK...

    We only need:
      X Y Z R G B

    Returns:
        points: list of (x, y, z, r, g, b)
    """
    points = []

    with open(points3d_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 7:
                continue

            try:
                x = float(parts[1])
                y = float(parts[2])
                z = float(parts[3])
                r = int(parts[4])
                g = int(parts[5])
                b = int(parts[6])
            except ValueError:
                continue

            points.append((x, y, z, r, g, b))

    return points


def write_ply_ascii(points, ply_path: str):
    """
    Write ASCII PLY with xyz + rgb.
    """
    with open(ply_path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for x, y, z, r, g, b in points:
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")


def main():
    points3d_txt_path = "./colmap/sparse_txt/points3D.txt"
    output_dir = "./outputs"
    output_path = os.path.join(output_dir, "sparse_points.ply")

    os.makedirs(output_dir, exist_ok=True)

    points = parse_points3d_txt(points3d_txt_path)
    write_ply_ascii(points, output_path)

    print(f"Saved {len(points)} sparse points to {output_path}")


if __name__ == "__main__":
    main()