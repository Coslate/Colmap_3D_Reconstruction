
# Select frames from video
ffmpeg -i IMG_1824.MOV -vf "fps=3" -q:v 2 frames/frame_%04d.jpg

# COLMAP for sparse reconstruction
colmap feature_extractor \
    --database_path ./colmap/database.db \
    --image_path ./frames \
    --ImageReader.single_camera 1 \
    --SiftExtraction.use_gpu 0 2>&1 | tee ./logs/feature_extractor.log    

colmap sequential_matcher \
    --database_path ./colmap/database.db \
    --SiftMatching.use_gpu 0 2>&1 | tee ./logs/sequential_matcher.log

colmap mapper \
    --database_path ./colmap/database.db \
    --image_path ./frames \
    --output_path ./colmap/sparse 2>&1 | tee ./logs/mapper.log

colmap model_converter \
    --input_path ./colmap/sparse/0 \
    --output_path ./colmap/sparse_txt \
    --output_type TXT

colmap image_undistorter \
    --image_path ./frames \
    --input_path ./colmap/sparse/0 \
    --output_path ./dense \
    --output_type COLMAP    

# GS training
cd ./gaussian-splatting
python train.py -s ../dense --iterations 5000

# GS rendering
python render.py -m ./output/b64a9023-1 -s ../dense
