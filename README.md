# L-ROPE

**L-ROPE: Tackling 3D Continual Test-Time Domain Shifts via LoRA Routing and Progressive Expansion**

Jichun Zhao, Jun Xiao, and Haiyong Jiang

PyTorch implementation of L-ROPE for continual test-time adaptation of 3D point-cloud classifiers. This repository includes experiments on ModelNet40-C and ShapeNet-C with a Point-MAE backbone.

## Overview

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

pip install numpy==1.24.3 scipy==1.10.1 scikit-learn==1.3.2 timm==0.4.5
pip install easydict h5py matplotlib opencv-python pyyaml tensorboardX tqdm transforms3d termcolor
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

## Configuration

Method parameters are defined in `tta.lrope`, with dataset-specific values in the two adaptation configurations.

| Parameter | ModelNet40-C | ShapeNet-C | Purpose |
| --- | --- | --- | --- |
| `total_bs` | 32 | 128 | Test batch size |
| `tta.lrope.r` | 16 | 16 | Initial rank of each expert |
| `tta.lrope.base_lr` | 0.0005 | 0.0003 | Adaptation learning rate |
| `tta.lrope.entropy_threshold` | 1.0 | 0.5 | Confidence selection for entropy minimization |
| `tta.lrope.ortho_lambda` | 0.1 | 0.0 | Orthogonal regularization weight |
| `tta.lrope.l2_lambda` | 0.1 | 0.0 | Residual correction regularization weight |
| `tta.lrope.layer_kwargs.drop_margin` | 0.1 | 0.05 | Similarity drop needed to accumulate expansion evidence |
| `tta.lrope.layer_kwargs.patience_limit` | 3 | 3 | Consecutive similarity drops before expansion |
| `tta.lrope.layer_kwargs.top_k` | 2 | 2 | Number of routed experts |
| `tta.sample_points` | `false` | `true` | Apply FPS to `npoints` before model input |

Additional settings in `tta.lrope.layer_kwargs` control LoRA scaling, prototype and similarity moving averages, routing temperature, orthogonal rank scheduling, and usage statistics. `tta.lrope.optimizer` selects the optimizer and its keyword arguments. `tta.lrope.train_encoder_bn` controls adaptation of encoder BatchNorm affine parameters.

### FPS grouping

```yaml
model:
  use_fps_filter: true
  group_filter:
    k: 2
    alpha: 2.5
    min_points: 128
    fps_seed: 42
```

Set `model.use_fps_filter` to `true` to use outlier-aware `GroupFilter`. Set it to `false` to use the original FPS + KNN `Group` implementation. This grouping option operates inside the backbone. `tta.sample_points` controls the separate input sampling step.

### Pruning

```yaml
tta:
  pruning:
    enabled: true
    every_n_corruptions: 1
    max_rank: 3000
    energy_threshold: 0.99
    min_rank: 1
    usage_mode: count
    usage_weight: 1.0
    uniqueness_weight: 0.0
    min_experts_per_layer: 1
    protect_trainable: true
    verbose: true
```

Pruning runs at the configured corruption boundaries. It returns immediately when the actual total expert rank is within `max_rank`. Above this threshold, it first compresses frozen full-rank experts and then removes eligible experts until the target budget is reached or no eligible experts remain. Trainable experts and per-layer minimum expert counts are protected by the default settings.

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
