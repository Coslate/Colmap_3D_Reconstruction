# Homekey CV Technical Challenge

## Overview
This project reconstructs a small indoor living-room scene from a short handheld monocular video.

Pipeline:
1. Extract frames from the input video
2. Run COLMAP sparse Structure-from-Motion
3. Recover camera poses and sparse 3D points
4. Visualize the reconstructed camera trajectory
5. Convert the COLMAP reconstruction into a PLY point cloud
6. Undistort the COLMAP scene for Gaussian Splatting compatibility
7. Train the official 3D Gaussian Splatting pipeline
8. Render reconstructed scene views

## Deliverables
- `outputs/poses.txt`: recovered camera poses in camera-to-world format
- `outputs/sparse_points.ply`: sparse COLMAP point cloud
- `outputs/camera_poses.png`: camera trajectory visualization
- `outputs/reconstruction_filtered.png`: filtered sparse reconstruction screenshot
- `outputs/gaussian_splatting_output/ours_5000/render/*.png`: Gaussian Splatting rendered views
- `outputs/gaussian_splatting_output/b64a9023-1/point_cloud/iteration_5000/point_cloud.ply`: [Google Drive link](https://drive.google.com/file/d/1m13Js_IqT8l5shAw48ZWspipsPBYQ6cy/view?usp=sharing)

## Input Video
Input handheld video used for reconstruction.

Video file: [input_video.mp4](https://drive.google.com/file/d/1ejkkaPrTAibgYhMfCdt-NbJS3aCQ_hZm/view?usp=sharing)

## Pipeline Choices
I used COLMAP for feature extraction, sequential matching, and incremental mapping because it is a robust and well-established pipeline for monocular indoor reconstruction. Since the input comes from a video sequence, sequential matching was more appropriate than exhaustive matching.

For Gaussian Splatting, I used the official implementation, and I trained with 5000 iterations for the time and resource constraints. Because the loader expects undistorted PINHOLE-style cameras, I added a COLMAP image-undistortion step before training.

## Reconstruction Quality
The recovered camera trajectory is continuous and the sparse point cloud forms a coherent scene structure, which suggests that pose estimation is generally stable. The Gaussian Splatting training also completed successfully and produced realistic rendered scene views.

### 1. Recovered camera poses visualized from the COLMAP reconstruction.

![Camera Trajectory](outputs/camera_poses.png)

### 2. Sparse Reconstruction Point Cloud
Filtered sparse point cloud exported from COLMAP.

![Sparse Reconstruction](outputs/reconstruction_filtered.png)

### 3. Gaussian Splat Reconstructed 3D Point Cloud
Gaussian centers exported from the trained Gaussian Splatting model.

![Gaussian Splat Point Cloud](outputs/gaussian_point_cloud.png)

### 4. Final Gaussian Splat Render vs Ground Truth

### View 1
**Rendered**
![GS Render 1](outputs/gaussian_splatting_output/ours_5000/render/00000.png)

**Ground Truth**
![Ground Truth 1](outputs/gaussian_splatting_output/ours_5000/gt/00000.png)

### View 2
**Rendered**
![GS Render 2](outputs/gaussian_splatting_output/ours_5000/render/00049.png)

**Ground Truth**
![Ground Truth 2](outputs/gaussian_splatting_output/ours_5000/gt/00049.png)

### View 3
**Rendered**
![GS Render 3](outputs/gaussian_splatting_output/ours_5000/render/00162.png)

**Ground Truth**
![Ground Truth 3](outputs/gaussian_splatting_output/ours_5000/gt/00162.png)

## Issues / Limitations
- The reconstruction is based on monocular video, so it does not recover true metric scale.
- Some local error may remain in low-texture or reflective regions.
- The COLMAP reconstruction used here is sparse.
- The exported Gaussian `point_cloud.ply` is best interpreted as Gaussian center geometry, while the rendered PNG outputs better represent the final visual scene quality.

## Practical Engineering Notes
During the process, I encountered a few setup issues:
- Initial PNG frame extraction was not readable by COLMAP, so I switched to JPEG frames.
- Gaussian Splatting required additional CUDA extension setup (`diff-gaussian-rasterization` and `simple-knn`).
- The scene had to be undistorted before it could be loaded by the official Gaussian Splatting pipeline.

## Future Improvements
With more time, I would:
- filter frames more carefully
- run COLMAP dense reconstruction as an additional baseline
- train Gaussian Splatting longer
- add a lightweight interactive viewer for the exported scene
