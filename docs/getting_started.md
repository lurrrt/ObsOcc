# Getting Started

## Repository layout

```text
config/
  mono.py                          # monocular ObsOcc
  embodied.py                      # sparse Dirichlet streaming configuration
data/                              # official split files; datasets are symlinked here
scripts/
  train_mono.py
  train_embodied.py
  train_mono.sh
  eval_mono.sh
  eval_embodied.sh
src/gpocc/                         # model, datasets, losses, metrics, CUDA operators
```

Run every command below from the repository root.

## Installation

The tested environment uses Python 3.11, CUDA 12.1, GCC 11, PyTorch 2.1.0,
MMCV 2.1.0, MMDetection 3.2.0, MMSegmentation 1.2.2, and MMDetection3D 1.4.0.

```bash
conda create -n obsocc python=3.11 -y
conda activate obsocc

pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
  --index-url https://download.pytorch.org/whl/cu121

pip install -U openmim
mim install mmcv==2.1.0
mim install mmdet==3.2.0
mim install mmsegmentation==1.2.2
mim install mmdet3d==1.4.0

pip install -r requirements.txt
pip install torch-scatter torch-cluster \
  -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
conda install pytorch3d==0.7.8 -c pytorch3d -y
```

Build the Gaussian aggregation and fused DDA CUDA operator:

```bash
cd src/gpocc/model/head/gaussian_occ_head/ops/localagg_prob_gf2
python setup.py build_ext --inplace
cd ../../../../../../../
```

VGGT-1B is loaded from [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B). For offline use, point
`VGGT_MODEL` to a local Hugging Face model directory:

```bash
export VGGT_MODEL=/path/to/VGGT-1B
```

## Data

Download [OccScanNet](https://huggingface.co/datasets/hongxiaoy/OccScanNet) and
[EmbodiedOcc-ScanNet](https://huggingface.co/datasets/YkiWu/EmbodiedOcc-ScanNet),
then create the following links. The exact train/test split files are already
included.

```text
data/
├── occscannet/
│   ├── train_final.txt
│   ├── test_final.txt
│   ├── train_mini_final.txt
│   ├── test_mini_final.txt
│   ├── gathered_data -> /path/to/OccScanNet/gathered_data
│   └── posed_images  -> /path/to/OccScanNet/posed_images
└── scene_occ/
    ├── train_online.txt
    ├── test_online.txt
    ├── train_mini_online.txt
    ├── test_mini_online.txt
    ├── global_occ_package     -> /path/to/EmbodiedOcc-ScanNet/global_occ_package
    └── streme_occ_new_package -> /path/to/EmbodiedOcc-ScanNet/streme_occ_new_package
```

Example:

```bash
ln -s /path/to/OccScanNet/gathered_data data/occscannet/gathered_data
ln -s /path/to/OccScanNet/posed_images data/occscannet/posed_images
ln -s /path/to/EmbodiedOcc-ScanNet/global_occ_package data/scene_occ/global_occ_package
ln -s /path/to/EmbodiedOcc-ScanNet/streme_occ_new_package data/scene_occ/streme_occ_new_package
```

## Monocular training

The paper setting trains the Ray Decoder for 16 epochs:

```bash
bash scripts/train_mono.sh 6 work_dirs/obsocc
```

The latest checkpoint is written to `work_dirs/obsocc/latest.pth`.

## Monocular evaluation

```bash
bash scripts/eval_mono.sh work_dirs/obsocc/latest.pth 1 work_dirs/mono_eval
```

The script reports occupancy IoU, semantic mIoU, and per-class IoU on the
OccScanNet test split.

## Embodied evaluation

Streaming mapping is training-free and uses the same monocular checkpoint:

```bash
bash scripts/eval_embodied.sh work_dirs/obsocc/latest.pth 1 work_dirs/embodied_eval
```

This evaluates 30-frame scenes with transient frame Gaussians, endpoint-and-path
updates, fused CUDA DDA traversal, and sparse Dirichlet voxel beliefs. The script
reports global occupancy IoU, semantic mIoU, and per-class IoU on
EmbodiedOcc-ScanNet.
