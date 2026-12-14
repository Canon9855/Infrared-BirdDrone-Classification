# Infrared bird–drone video classification — v1.1.0

Released research source and statistical artifacts for the SIVP manuscript under revision by Yucheng Wang and Yu Wang. Relative to v1.0.0, this release adds the historical classification training, inference, ROI and corruption source; the split reconstruction/verification tools; and source provenance.

## Run now: offline statistical replay and static source validation

```sh
python -I -S -B supplementary/replay.py supplementary/ESM_2.zip
python -I -S -B docs/inspect_source.py
python -I -S -B splits/build_splits.py --help
python -I -S -B splits/verify_splits.py --help
```

No model is loaded by these commands. Exact 9,190-window manifests and 18 checkpoints are **not distributed**. The split tool needs five historical indices supplied through an authorized channel, not simply a dataset download. The archived scripts reference additional historical inputs and are not an independently validated raw-data-to-prediction pipeline. See [runtime contract](docs/RUNTIME_CONTRACT.md) before configuring any model run. See [supplements and binaries-free release](https://github.com/Canon9855/Infrared-BirdDrone-Classification/releases/tag/v1.1.0). The Git project source is MIT; see third-party notices and the provider terms for materials outside the code.
