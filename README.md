# Infrared bird–drone video classification

Statistical reproducibility materials for **Accuracy, efficiency and synthetic corruption robustness of CPU-constrained infrared bird–drone video classification** (under revision at *Signal, Image and Video Processing*). Yucheng Wang and Yu Wang, Nanjing University of Science and Technology.

This snapshot provides the frozen protocol, pseudonymous source-group support, supplementary methods and results, and a standalone statistical replay. The six-configuration comparison uses already localized infrared crops and synthetic perturbations; the original holdout and reviewer-requested supplements are identified separately.

## Reproduce the statistics

Run from this checkout with Python 3.9 or later; no extra packages, original videos, weights or GPU are required:

```sh
python -I -S -B supplementary/replay.py supplementary/ESM_2.zip
```

- [Protocol](configs/PROTOCOL.md) and [anonymized held-out group table](splits/HELD_OUT_GROUP_MANIFEST_PSEUDONYMIZED.csv)
- [ESM_1: supplementary methods and results](supplementary/ESM_1.pdf)
- [ESM_2: anonymized statistics, field definitions and replay](supplementary/ESM_2.zip)
- [Versioned release and checksums](https://github.com/Canon9855/Infrared-BirdDrone-Classification/releases/tag/v1.0.0)

The script verifies the per-dataset and joint point estimates, sensitivity analysis and ROI-timing arithmetic. The reported bootstrap intervals are distributed as frozen outputs, not recalculated by this script. This release is not an end-to-end model-reproduction package: full split manifests, training/inference implementation and checkpoint binaries are not included. No model training or inference was rerun for this release. See [third-party terms and scope](THIRD_PARTY_NOTICES.md) and [citation](CITATION.cff). Correspondence: 1455691502@qq.com.
