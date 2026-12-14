<h1 align="center">ObsOcc: Observation-Structured Gaussian Occupancy for Embodied Scenes</h1>

<p align="center">Yanheng Wen, Jing Yang, Yuehai Chen, Yuewen Liu, Badong Chen, Shaoyi Du</p>
<p align="center">Xi'an Jiaotong University</p>
<p align="center"><img src="https://img.shields.io/badge/AAAI-2027-red" alt="AAAI 2027" align="absmiddle">&nbsp; | &nbsp;<a href="https://arxiv.org/abs/2612.18211">Paper</a>&nbsp; | &nbsp;<a href="https://lurrrt.github.io/obsocc/">Project Page</a></p>

<p align="center"><img src="assets/streaming.gif" alt="ObsOcc streaming mapping" width="100%"></p>

## Overview

Semantic occupancy prediction enables embodied agents to build 3D scene representations by integrating single-frame predictions into a streaming map. Existing ray-based Gaussian methods use rays for candidate sampling before independent regression, overlooking the relationships among candidates originating from the same pixel. For streaming mapping, dense Gaussian memory represents unknown space at high cost, while sparse variants leave primitive-free regions ambiguous between empty and unknown. We present ObsOcc, which preserves the projective structure of observations from decoding to mapping. Its Ray Decoder treats geometry-anchored ray candidates as structured Gaussian queries, allowing ray-wise interaction and query-specific multi-scale feature retrieval through self-attention and deformable cross-attention. For streaming mapping, ObsOcc voxelizes and discards frame Gaussians, then accumulates categorical predictions within an endpoint-and-path update range using a training-free Dirichlet update. A fixed voxel grid provides exact cross-frame correspondence without learned temporal refinement, and the update range separates supported empty voxels from unknown regions. ObsOcc achieves state-of-the-art performance, reaching 66.96 IoU and 61.74 mIoU on Occ-ScanNet, and 63.31 IoU and 57.12 mIoU on EmbodiedOcc-ScanNet.

<p align="center"><img src="assets/overview.png" alt="Overview of ObsOcc" width="100%"></p>

## Method

ObsOcc preserves camera-observation structure at two stages:

1. The monocular Ray Decoder treats depth candidates from each pixel ray as a
   query group and decodes transient semantic Gaussians.
2. During streaming, the Gaussians are projected onto a global voxel grid and
   discarded. Occupied endpoints and their camera-to-endpoint paths define the
   update range, and the resulting categorical observations update a sparse
   Dirichlet belief.

ObsOcc separates transient Gaussian predictions from persistent voxel memory, bridging the representation gap between Gaussian prediction and voxel-based mapping. This separation may also allow training-free extension of the streaming method to other Gaussian-based monocular occupancy methods.

## Getting Started

See [Getting Started](docs/getting_started.md) for installation, data preparation, training, and evaluation.

## Related Projects

This implementation builds on [GPOcc](https://github.com/JuIvyy/GPOcc), [VGGT](https://github.com/facebookresearch/vggt), [GaussianFormer](https://github.com/huang-yh/GaussianFormer), [OccScanNet](https://github.com/hongxiaoy/ISO), and [EmbodiedOcc](https://github.com/YkiWu/EmbodiedOcc).

## Citation

```bibtex
@article{wen2026obsocc,
  title={ObsOcc: Observation-Structured Gaussian Occupancy for Embodied Scenes},
  author={Yanheng Wen and Jing Yang and Yuehai Chen and Yuewen Liu and Badong Chen and Shaoyi Du},
  journal={arXiv preprint arXiv:2612.18211},
  year={2026}
}
```
