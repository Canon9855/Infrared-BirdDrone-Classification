# Infrared bird–drone video classification — v1.2.0

SIVP reproducibility material by Yucheng Wang and Yu Wang. See the [v1.2.0 release](https://github.com/Canon9855/Infrared-BirdDrone-Classification/releases/tag/v1.2.0) for the source snapshot and Online Resources 1 and 2. The 33 historical classification modules cover training, inference, ROI materialization, and evaluation. This version adds frozen protocol settings, checkpoint provenance and a non-executing runtime inventory.

The full exact split metadata have been reconstructed locally but are not published in this snapshot. Checkpoint identities are listed; all 18 checkpoint binaries are withheld pending clarification of downstream redistribution rights. Request gated access from the corresponding author subject to those rights.

```sh
python -I -S -B supplementary/replay.py supplementary/ESM_2.zip
python -I -S -B docs/inspect_source.py
python -I -S -B docs/check_runtime.py
```

See [runtime contract](docs/RUNTIME_CONTRACT.md), [dataset and dependency notices](THIRD_PARTY_NOTICES.md), and [checkpoint index](configs/MODEL_WEIGHT_INDEX.csv). No dataset binaries are hosted here. Statistical replay is independent of model artifacts; no training or inference was rerun for this release.
