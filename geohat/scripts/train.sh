TASKS=(
    pick_013_apple
    pick_024_bowl
    open_fridge
    open_kitchen_counter
    close_kitchen_counter
    place_013_apple
    place_024_bowl
)

PROPRIO_DIM=(
    31
    31
    31
    31
    31
    42
    42
)

DATA=(
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/set_table/pick/013_apple.h5
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/set_table/pick/024_bowl.h5
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/set_table/open/fridge.h5
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/set_table/open/kitchen_counter.h5
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/set_table/close/kitchen_counter.h5
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/set_table/place/013_apple.h5
    ~/.maniskill/data/scene_datasets/replica_cad_dataset/rearrange-dataset/set_table/place/024_bowl.h5
)

for i in "${!TASKS[@]}"; do
    python geohat/scripts/train.py \
        algo.data_dir_fp="${DATA[$i]}" \
        task="${TASKS[$i]}" \
        proprio_dim="${PROPRIO_DIM[$i]}"
done