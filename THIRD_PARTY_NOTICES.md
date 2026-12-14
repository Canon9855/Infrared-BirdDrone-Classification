# Scope of the licence and dataset access

The MIT licence applies to the author-owned software in this snapshot (classification and split-tool source, plus the replay script, including its identical copy in ESM_2). It does not relicense the article, statistical data, supplementary PDF, dataset materials, or checkpoints. The statistics and two ESMs are provided for study and verification with attribution. No third-party images, labels, pretrained weights, trained checkpoint tensors or full window manifests are distributed by this repository.

Obtain the original datasets from their providers and check the applicable terms: the [Multisensor-IR provider repository](https://github.com/DroneDetectionThesis/Drone-detection-dataset) and the [LAT-BirdDrone data report](https://pmc.ncbi.nlm.nih.gov/articles/PMC12769828/), which links the ScienceDB entry.

Historical scripts import Torch, TorchVision, OpenCV, SciPy, NumPy, psutil, and the separately installed `mcos_decoder` parser. The development-only YOLO26n baseline also names Ultralytics (AGPL-3.0 or separately licensed); its source and weights are not vendored. Use those dependencies under their own terms. No third-party package or checkpoint is included.
