TASKS=(
    tidy_house_pick
    tidy_house_place
    prepare_groceries_pick
    prepare_groceries_place
)

PROPRIO_DIM=(
    31
    42
    31
    42
)

DATA=(
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/tidy_house/pick
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/tidy_house/place
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/prepare_groceries/pick
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/prepare_groceries/place
)

for i in "${!TASKS[@]}"; do
    python geohat/scripts/train_multi.py \
        algo.data_dir_fp="${DATA[$i]}" \
        algo.max_image_cache_size="all" \
        algo.num_iterations="100_000" \
        task="${TASKS[$i]}" \
        proprio_dim="${PROPRIO_DIM[$i]}"
done