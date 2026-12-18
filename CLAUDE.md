# CLAUDE.md

Guidance for coding agents working in this repository. `README.md` is the
reference for the pipeline, the data and the figures; this file only adds what
an agent needs to work safely.

## Project

AxialPolCap: P-wave first-motion polarity classification for the ocean-bottom
seismometers of the OOI Regional Cabled Array at Axial Seamount, and composite
focal mechanisms from those polarities (manuscript for *Geophysical Journal
International*). Seven stations: AS1, AS2, CC1, EC1, EC2, EC3, ID1.

## Environment

```bash
conda env create -f environment.yml   # Python 3.10, TensorFlow 2.16.2, Keras 3.11.3
conda activate axialpolcap
```

Run every script from the repository root. There is no test suite or linter;
`01-scripts/checks/` holds the checks of the Python port.

## Pipeline

One numbered pipeline in `01-scripts/` (details and commands in README.md):

| Step | Script | Output |
|---|---|---|
| 0 | `00_check_data.py` | checks inputs against `data_manifest.csv` |
| 1 | `01_prepare_inputs.py` | `02-data/prepared/inputs.h5` |
| 2 | `02_augment.py` | `02-data/augmented/*.h5` |
| 3 | `03_build_datasets.py` | `02-data/K_aug/<set>/*.npy` |
| 4 | `04_train.py`, `04_run_all_training.sh` | `06-models/retrain_20261122/` |
| 5 | `05_apply_to_catalog.py` | catalogue predictions `.mat` |
| 6 | `06_compare_with_cc.py` | `02-data/section41_agreement.json` |
| 7 | `07_focal_mechanisms.py` | `02-data/focal_mechanisms_2015_2021/mechanisms.csv` |
| 8 | `08_export_results.py` | `02-data/results/AxialPolCap_polarities_2015_2021.csv` |

`benchmark/score_benchmark.py` scores four published classifiers (Fig. 3,
Fig. S1, Table S2); `benchmark/provenance/` holds the scripts that ran them.
`figures/` holds one script per manuscript figure; each writes its `GJI_*`
file into `03-figs/`.

## Data and models

- `02-data/` and `07-files/` are not tracked. They come from the Zenodo data
  archive (README, Data availability) and are listed with SHA-256 in
  `data_manifest.csv`. If you add, move or rename an input, update the
  manifest and the README file count.
- `03-figs/` tracks only `GJI_*` figures and the CSV/JSON/MD tables behind them.
- `06-models/` tracks the final model and the weights and `.json` scores of
  all 45 runs of Figs 4-7 and S3. The `probe`, `finetune` and `freezecls`
  weights derive from PolarCAP and are GPL-3.0-or-later, not MIT
  (`06-models/NOTICE.md`); any new weights trained from `PolarCAP.h5` must be
  listed there too. `PolarCAP.h5` itself is not committed; README
  (Environment) gives its pinned source.

## Conventions

- Windows are 64 samples at 100 Hz centred on the P pick (±0.32 s), each
  max-normalized (`X / max(|X|)`) before training or inference.
- Labels: 0 = negative (down), 1 = positive (up) in `.npy`; -1/+1 in the
  MATLAB catalogue files.
- Load models with `keras.models.load_model(path, compile=False)`; polarity
  probabilities are `model.predict(X)[1]`.
- Load MATLAB structs with
  `scipy.io.loadmat(path, struct_as_record=False, squeeze_me=True)`.
- The TensorFlow Metal plugin crashes in `model.predict` and fine-tuning on
  macOS: inference and training scripts call
  `tf.config.set_visible_devices([], 'GPU')`. Keep that in new scripts.
- No absolute or user-specific paths; resolve paths from the repository root.
