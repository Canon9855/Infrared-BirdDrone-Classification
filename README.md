# Infrared bird–drone video classification — v1.3.0

SIVP reproducibility materials by Yucheng Wang and Yu Wang. See the [v1.3.0 release](https://github.com/Canon9855/Infrared-BirdDrone-Classification/releases/tag/v1.3.0) and [exact split attachment](https://github.com/Canon9855/Infrared-BirdDrone-Classification/releases/download/v1.3.0/exact_window_splits_v1.3.0.zip). The release includes the complete study-level split of **9,190 windows** (5,732 LAT-BirdDrone and 3,458 Multisensor-IR), 327 source mappings, 16 recorded frame indices per window, and five metadata-only reconstruction inputs. It also contains 33 historical model, training, inference, ROI, corruption and evaluation modules, the original sampler plans, frozen configurations, supplements and statistical replay. No source media or original annotation payloads are bundled.

```sh
python -I -S -B supplementary/replay.py supplementary/ESM_2.zip
python -I -S -B docs/inspect_source.py
python -I -S -B docs/check_runtime.py
```

To rebuild exact manifests, extract the split attachment and follow its README; no private indices are required. For legacy training, ROI processing and model evaluation, see [historical runtime contract](docs/RUNTIME_CONTRACT.md), [frozen settings](configs/FROZEN_PROTOCOL_SETTINGS.json) and [model dependencies](requirements-model.txt). The archived commands require the original bound media/annotation inputs and experiment cache layout; the guards are retained. Statistical and split replay were verified independently. No model training or inference was rerun for this release.

**Checkpoint binaries: 0 of 18.** The complete [checkpoint index](configs/MODEL_WEIGHT_INDEX.csv), official initializer URLs and the [asset-specific redistribution evidence](configs/WEIGHT_REDISTRIBUTION_EVIDENCE.csv) identify all 18. Public evidence did not establish redistribution permissions for the exact fine-tuned binaries. This is not an asserted prohibition or a promise of author-mediated distribution. See the [third-party notices](THIRD_PARTY_NOTICES.md).
