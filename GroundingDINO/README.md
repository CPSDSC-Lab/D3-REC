# GroundingDINO for D3-REC

This directory contains the inference components of [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) adapted for referring expression counting. The [Apache 2.0 license](LICENSE) and upstream copyright notices are included.

Install the dependencies from the [project root](../README.md#installation). The demo and evaluation scripts import the bundled package directly. Multi-scale deformable attention uses the PyTorch implementation on both CPU and GPU.

The Swin-T configuration in [`groundingdino/config/`](groundingdino/config/) matches both published checkpoints. The [model loader](groundingdino/util/base_api.py) ignores the unused diffusion prior weights from the original REC-8K checkpoint and checks the remaining state against the inference architecture.
