<h1 align="center">
GeoHAT: Geometry-Adaptive Hybrid Action Transformer for Mobile Manipulation
</h1>

<p align="center">
    Xiangyu Zhu<sup>1,*</sup>, Renjun Wu<sup>1,*</sup>, Luzhou Ge<sup>1,*</sup>, Jinyan Liu<sup>1,✉</sup>, Xuesong Li<sup>1,✉</sup>
</p>
<p align="center">
    <sup>1</sup> Beijing Institute of Technology<br>
    <sup>*</sup> Equal Contribution, <sup>✉</sup> Corresponding Authors.
</p>

<p align="center">
    <a href="https://icr-lab.github.io/GeoHAT/">Project Page</a> |
    <a href="https://arxiv.org/abs/2606.13394">arXiv</a> |
    <a href="https://www.youtube.com/watch?v=rqo1u7kcMUc&t=1s">Video</a> |
    <a href="https://huggingface.co/zzzxyyyyxxx/GeoHAT">Checkpoints</a>
</p>

<p align="center">
    <img src="assets/Teaser.png" alt="GeoHAT overview" width="100%">
</p>

## Overview

GeoHAT is an end-to-end, diffusion-based framework for mobile manipulation. It follows a simple principle: inject geometry where it is reliable and attend to it where it is needed. The framework adaptively integrates geometric and semantic features and decouples the action space to predict arm and base actions separately.

## TODO List

  ✅  Release training code.

  ✅  Release evaluation code.

  ✅  Release model checkpoints.

## Installation

GeoHAT has been tested with Python 3.10 and the following PyTorch/CUDA configurations:

| PyTorch | CUDA |
| --- | --- |
| 2.0.1 | 11.8 |
| 2.9.1 | 12.9 |

Create a Conda environment and clone the repository:

```bash
conda create -n geohat python=3.10
conda activate geohat
conda install cudatoolkit==11.8.0 -c conda-forge
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

git clone https://github.com/XiangyuZhu0995/GeoHAT.git
cd GeoHAT
```

Install ManiSkill from the `mshab` branch, followed by the ManiSkill-HAB and GeoHAT dependencies:

```bash
git clone https://github.com/haosulab/ManiSkill.git -b mshab --single-branch
pip install -e ManiSkill --no-build-isolation

pip install -e ".[train,geohat]"
```

## Download

### Assets and Datasets

[ManiSkill-HAB](https://github.com/arth-shukla/mshab#:~:text=%5BOptional%5D%20Checkpoints%2C%20Dataset%2C%20and%20Data%20Generation) stores assets under `~/.maniskill` by default. Set the asset and dataset directories before downloading:

```bash
export MS_ASSET_DIR="$HOME/.maniskill"
export MSHAB_DATASET_DIR="$MS_ASSET_DIR/data/scene_datasets/replica_cad_dataset/rearrange-dataset"
```

Download the simulation assets and the agent checkpoints used for data generation:

```bash
for dataset in ycb ReplicaCAD ReplicaCADRearrange; do
    python -m mani_skill.utils.download_asset "$dataset"
done

huggingface-cli download arth-shukla/mshab_checkpoints --local-dir mshab_checkpoints
```

Download the datasets for Set Table, Tidy House, and Prepare Groceries:

```bash
huggingface-cli download --repo-type dataset arth-shukla/MS-HAB-SetTable --local-dir "$MSHAB_DATASET_DIR/set_table"

huggingface-cli download --repo-type dataset arth-shukla/MS-HAB-TidyHouse --local-dir "$MSHAB_DATASET_DIR/tidy_house"

huggingface-cli download --repo-type dataset arth-shukla/MS-HAB-PrepareGroceries --local-dir "$MSHAB_DATASET_DIR/prepare_groceries"
```

### Generate Your Own Data (Optional)

To generate sequential-task demonstrations, run:

```bash
bash scripts/gen_dataset_sequential_task.sh
```

To generate demonstrations for a specific task, subtask, and target object, use the following command. This example generates task pick_013_apple in SetTable scene:

```bash
# Arguments: <task> <subtask> <target_object>
python -m mshab.utils.gen.gen_data set_table pick 013_apple
```

### Weights

GeoHAT uses `facebook/dinov2-base` as its visual encoder. Download the pretrained weights to the directory:

```bash
huggingface-cli download facebook/dinov2-base --local-dir weights/dinov2-base
```

## Usage

### 1. Compute Normalization Statistics

Before training, compute the normalization statistics with `geohat/normalize.py`.

For SetTable scene, generate one JSON file covering its subtasks:

```bash
python geohat/normalize.py "$MSHAB_DATASET_DIR/set_table" \
    -o geohat/set_table.json
```
  
For TidyHouse and PrepareGroceries scenes, generate a separate JSON file for each pick/place subtask:

```bash
for task in tidy_house prepare_groceries; do
    for subtask in pick place; do
        python geohat/normalize.py "$MSHAB_DATASET_DIR/$task/$subtask" \
            -o "geohat/${task}_${subtask}.json"
    done
done
```

### 2. Training

Before training:
- Set the configuration and corresponding paths in `configs/geohat.yaml` for your own environment.

For single task training (SetTable), run:
```bash
python geohat/scripts/train.py
# or batch
bash geohat/scripts/train.sh
```
For multi tasks training (TidyHouse, PrepareGroceries), run:
```bash
python geohat/scripts/train_multi.py
# or batch
bash geohat/scripts/train_multi.sh
```

### 3. Evaluation

Before evaluation:
- Set the `TASK`, `SUBTASK`, `OBJ`, and `SPLIT` to match the task you want to evaluate.
- Set `EVAL_CKPT` to get the target model checkpoint.
- Set `PROPRIO_DIM` to match the trained model (only to distinguish `place` tasks).

The evaluation script loads checkpoints from `<model_path>/<eval_task>/<eval_ckpt>.pt` by default.

```bash
# SetTable scene
bash geohat/scripts/evaluate.sh

# Tidy House and Prepare Groceries scenes
bash geohat/scripts/evaluate_multi.sh
```

## Acknowledgments

This work is built on many amazing research works and open-source projects, thanks a lot to all the authors for sharing!
* [DiT](https://github.com/facebookresearch/dit)
* [DSPv2](https://github.com/Selen-Suyue/DSPv2)

## Citation

If you find our paper and code useful, please cite us:

```bibtex
@misc{zhu2026geohatgeometryadaptivehybridaction,
      title={GeoHAT: Geometry-Adaptive Hybrid Action Transformer for Mobile Manipulation},
      author={Xiangyu Zhu and Renjun Wu and Luzhou Ge and Jinyan Liu and Xuesong Li},
      year={2026},
      eprint={2606.13394},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2606.13394},
}
```