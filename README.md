# L-ROPE

**L-ROPE: Tackling 3D Continual Test-Time Domain Shifts via LoRA Routing and Progressive Expansion**

Jichun Zhao, Jun Xiao, and Haiyong Jiang

PyTorch implementation of L-ROPE for continual test-time adaptation of 3D point-cloud classifiers. This repository includes experiments on ModelNet40-C and ShapeNet-C with a Point-MAE backbone.

## Overview

![L-ROPE framework](fig_framework.png)

[Framework PDF](fig_framework.pdf)

L-ROPE adapts a pretrained classifier to a stream of unlabeled corrupted point clouds while retaining knowledge of previously encountered domains.

- **Outlier-aware FPS grouping** removes isolated points from the candidate set for FPS centers and constructs local neighborhoods from the original point cloud.
- **Prototype-guided LoRA routing and progressive expansion** match incoming batch features to stored expert prototypes, combine the selected experts through Top-k routing, and instantiate new experts when persistent similarity drops indicate a domain shift.
- **Decomposed Dynamic Low-Rank Adaptation (DD-LoRA)** divides the low-rank update into orthogonal exploration and residual correction subspaces. Their rank allocation changes as the expert pool expands.
- **Rank-budget consolidation** compresses frozen experts with QR-SVD rank pruning and removes experts according to routing usage and prototype redundancy when further reduction is needed.

The model retains its adapted state across the corruption sequence. Adaptation uses prediction entropy and regularization losses. Ground-truth labels are used to report classification accuracy.

## Installation

The local environment used to check this code has Python 3.8, PyTorch 1.10.0, torchvision 0.11.0, CUDA 11.3, and timm 0.4.5. A CUDA-capable GPU and a CUDA toolkit compatible with PyTorch are required for the point-cloud extensions.

```bash
git clone https://github.com/ZhaoJichun1/L-ROPE.git
cd L-ROPE

conda create -n lrope python=3.8 -y
conda activate lrope
conda install pytorch==1.10.0 torchvision==0.11.0 cudatoolkit=11.3 -c pytorch

pip install -r requirements.txt
```

Install PointNet++ operations and GPU kNN using the dependencies adopted by Point-MAE.

```bash
pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
pip install https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl
```

Build the bundled Chamfer Distance extension from the repository root.

```bash
pip install ./extensions/chamfer_dist
```

The bundled Earth Mover's Distance extension can also be built when needed for the retained Point-MAE experiments.

```bash
pip install ./extensions/emd
```

The retained BTFF3D implementation additionally imports Open3D. The locally installed version is `open3d==0.10.0.0`.

## Datasets

| Dataset | Classes | Download |
| --- | --- | --- |
| ModelNet40-C | 40 | |
| ShapeNet-C | 55 | |

Set `TEST_DATA_PATH` in the corresponding dataset configuration to your local dataset directory.

| Dataset | Dataset configuration | Adaptation configuration |
| --- | --- | --- |
| ModelNet40-C | `cfgs/dataset_configs/ModelNet40C.yaml` | `cfgs/test_modelnet.yaml` |
| ShapeNet-C | `cfgs/dataset_configs/ShapeNetC.yaml` | `cfgs/test_shapenet.yaml` |

The classification loaders read NumPy arrays organized as follows.

```text
/path/to/modelnet40_c/
    label.npy
    data_uniform_5.npy
    data_gaussian_5.npy
    ...

/path/to/shapenet_c/shapenetcore_c/
    label.npy
    data_uniform_5.npy
    data_gaussian_5.npy
    ...
```

Each corruption array contains point clouds with shape `[num_samples, num_points, 3]`, paired with `label.npy`. The severity suffix follows `dataset.severity` in the adaptation configuration.

Both supplied configurations evaluate severity 5 over the following corruption sequence.

```text
uniform, gaussian, background, impulse, upsampling,
distortion_rbf, distortion_rbf_inv, density, density_inc,
shear, rotation, cutout, distortion, occlusion, lidar
```

## Pretrained checkpoints

| Dataset | Suggested local filename | Download |
| --- | --- | --- |
| ModelNet40 | `checkpoints/modelnet_1k.pth` | |
| ShapeNet | `checkpoints/shapenet.pth` | |

Pass the source-trained classification checkpoint through `--ckpts`. The loader expects a Point-MAE checkpoint containing the `base_model` state dictionary. Place the downloaded checkpoints under `checkpoints/` using the filenames above, or supply their actual paths in the commands below.

## Continual test-time adaptation

Run commands from the repository root after setting the dataset paths and placing the checkpoints.

### ModelNet40-C

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --tta \
    --method lrope \
    --config cfgs/test_modelnet.yaml \
    --exp_name lrope_modelnet40c \
    --ckpts checkpoints/modelnet_1k.pth
```

### ShapeNet-C

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --tta \
    --method lrope \
    --config cfgs/test_shapenet.yaml \
    --exp_name lrope_shapenetc \
    --ckpts checkpoints/shapenet.pth
```

`method: lrope` is already set in both configurations. The command-line `--method` argument overrides this value.

Each corruption is evaluated using every sample in every batch, including the final incomplete batch. The current classification implementation enables training-mode BatchNorm during adaptation and requires at least two samples per batch. With the supplied datasets and batch sizes, the final batches contain 4 samples for ModelNet40-C and 21 for ShapeNet-C.

Logs and adapted weights are written under `experiments/<config-name>/cfgs/<exp-name>/`. With the default saving settings, adapted weights are written to `checkpoints/tta_weights.pth` inside that experiment directory.

## Results

Classification results reported in Tables 2 and 3 of the paper under continual test-time adaptation. All methods use Point-MAE. Values are overall accuracy (%) at corruption severity 5, and Mean averages the 15 corruption results. Best results in each column are bold.

### ModelNet40-C

| Method | Uni | Gauss | Backg | Impul | Upsam | RBF | RBF-Inv | Den-Dec | Den-Inc | Shear | Rot | Cut | Distort | Occlusion | LiDAR | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source | 70.02 | 63.17 | 17.10 | 53.53 | 78.77 | 75.53 | 77.27 | 84.40 | 88.41 | 81.56 | 47.73 | 84.60 | 78.44 | 42.54 | 28.89 | 64.80 |
| ViDA | 70.22 | 63.74 | 16.86 | 53.32 | 78.97 | 75.85 | 77.51 | 84.48 | 88.37 | 81.77 | 48.01 | 84.77 | 78.69 | 42.46 | 29.17 | 64.95 |
| PAID | 74.39 | 78.57 | 35.43 | 75.28 | **85.01** | 79.42 | 82.86 | 87.72 | **90.36** | 84.44 | 60.13 | 87.88 | 83.27 | 47.93 | 49.64 | 73.49 |
| MATE | 82.29 | 84.76 | 61.79 | 77.96 | 81.48 | 78.57 | 80.35 | 71.07 | 79.90 | 75.81 | 67.63 | 69.57 | 75.00 | 48.66 | 44.65 | 71.97 |
| btff3d | 70.42 | 63.74 | 16.94 | 54.01 | 65.60 | 75.53 | 77.43 | 86.87 | **90.36** | 81.56 | 47.77 | 87.20 | 78.36 | 42.59 | 32.09 | 64.70 |
| Purge-Gate | 75.20 | 71.72 | 60.45 | 80.23 | 71.76 | 77.31 | 76.99 | 86.43 | 88.45 | 79.98 | 53.04 | 86.79 | 78.73 | 43.84 | 42.02 | 71.53 |
| CloudFixer | **82.41** | 82.13 | 70.87 | 84.67 | 83.71 | 75.61 | 77.07 | 74.68 | 82.17 | 74.88 | 62.40 | 77.76 | 73.50 | 35.70 | 38.21 | 71.72 |
| **L-ROPE (Ours)** | 77.47 | **85.13** | **82.74** | **86.95** | 84.00 | **83.63** | **85.78** | **89.42** | 89.87 | **85.82** | **74.23** | **88.25** | **86.30** | **51.18** | **54.05** | **80.32** |

### ShapeNet-C

| Method | Uni | Gauss | Backg | Impul | Upsam | RBF | RBF-Inv | Den-Dec | Den-Inc | Shear | Rot | Cut | Distort | Occlusion | LiDAR | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source | 77.37 | 71.84 | 8.63 | 54.39 | 77.85 | 75.46 | 76.03 | 85.28 | 76.50 | 80.47 | 57.07 | 85.13 | 76.02 | 10.98 | 7.14 | 61.34 |
| ViDA | 77.60 | 73.11 | 1.76 | 54.89 | 77.93 | 77.68 | 78.82 | 85.52 | 83.17 | 80.04 | 56.11 | **85.87** | 77.76 | 9.25 | 7.01 | 61.77 |
| PAID | 78.58 | 76.02 | 20.12 | 73.27 | 79.41 | 78.91 | 80.84 | **85.54** | 83.91 | **81.22** | 68.73 | 85.42 | 79.84 | 14.05 | **15.09** | 66.73 |
| MATE | **81.20** | **80.17** | 51.27 | 77.80 | **79.68** | 77.61 | 78.00 | 80.45 | **86.15** | 75.98 | 69.62 | 75.47 | 71.98 | **16.41** | 13.58 | 67.03 |
| btff3d | 77.61 | 73.37 | 2.09 | 56.30 | 77.90 | 77.65 | 78.76 | **85.54** | 83.11 | 79.96 | 56.71 | 85.82 | 77.59 | 9.27 | 7.07 | 61.92 |
| Purge-Gate | 76.11 | 72.44 | 28.24 | 73.37 | 75.99 | 77.25 | 77.92 | 85.34 | 83.43 | 79.09 | 59.08 | 85.27 | 77.26 | 12.30 | 13.99 | 65.14 |
| CloudFixer | 78.19 | 78.91 | 41.75 | **80.55** | 77.96 | 71.88 | 73.04 | 81.01 | 76.82 | 70.78 | 50.01 | 81.00 | 71.10 | 11.06 | 10.73 | 63.65 |
| **L-ROPE (Ours)** | 78.30 | 76.55 | **58.58** | 75.28 | 79.46 | **80.76** | **81.33** | 84.91 | 84.08 | 81.00 | **72.38** | 83.80 | **80.37** | 11.84 | 13.55 | **69.48** |

## Code structure

```text
cfgs/                    Dataset and experiment configurations
models/Point_MAE.py      Point-MAE backbone and point grouping
tools/lrope.py          L-ROPE routing, expansion, adaptation, and pruning
tools/runner_tta.py     Method construction and continual evaluation
datasets/               Dataset loaders
extensions/             CUDA extension sources
main.py                 Experiment entry point
```

## Acknowledgements

This implementation is based on Point-MAE and uses PointNet++ operations and KNN-CUDA. We thank the authors for releasing their code.

- [Point-MAE](https://github.com/Pang-Yatian/Point-MAE)
- [PointNet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch)
- [KNN-CUDA](https://github.com/unlimblue/KNN_CUDA)

The original Point-MAE MIT license is retained in `LICENSE`.
