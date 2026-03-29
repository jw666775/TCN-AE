# TCN-AE
Minimal working example of a (baseline) Temporal Convolutional Autoencoder (TCN-AE) for anomaly detection in time series, based on the paper:

Thill, Markus; Konen, Wolfgang; Bäck, Thomas (2020)
[Time Series Encodings with Temporal Convolutional Networks Inproceedings](http://www.gm.fh-koeln.de/ciopwebpub/Thill20a.d/bioma2020-tcn.pdf)
In: Vasile, Massimiliano; Filipic, Bogdan (Ed.): 9th International Conference on Bioinspired Optimisation Methods and Their Applications (BIOMA), Bruxelles.

This example was tested with the package versions specified in `requirements.txt`. We use the excellent [keras-tcn](https://github.com/philipperemy/keras-tcn) package for our TCN blocks.

## Suggested experiment order

For this repository, the safest way to start is:

1. Put `pmsm.csv` under `data/PMSM/`.
2. Train the unchanged TCN-AE on PMSM to establish a reproducible baseline.
3. Use `TCN-AE` as the primary baseline entry for PMSM experiments.
4. Compare later variants against the fixed baseline and score-bias variants on the same PMSM profiles.

## PMSM CSV support

This repository now includes a PMSM loader in [src/pmsm_data.py](src/pmsm_data.py). It is designed for the first baseline stage:

- read `pmsm.csv`
- inspect columns and missing values
- select a first set of torque / speed / temperature related variables
- apply basic cleaning and `StandardScaler`
- generate sliding windows shaped as `(num_windows, window_length, num_features)`
- split train/test either by `profile_id` or by time order

Place your CSV here:

```text
data/PMSM/pmsm.csv
```

## Unified experiment script

Use [src/run_experiment.py](src/run_experiment.py) for PMSM baseline, score-bias variants, and the proxy comparison suite.

Run PMSM after placing the CSV:

```bash
cd src
python3 run_experiment.py --dataset pmsm --pmsm-csv ../data/PMSM/pmsm.csv --epochs 5 --batch-size 32
```

If you want to explicitly choose PMSM variables:

```bash
python3 run_experiment.py \
  --dataset pmsm \
  --pmsm-csv ../data/PMSM/pmsm.csv \
  --pmsm-input-columns torque,motor_speed,stator_yoke,stator_tooth,stator_winding \
  --epochs 5
```

Outputs are written to `outputs/pmsm/` and include:

- `training_loss.png`
- anomaly score plots
- `run_summary.json`

For PMSM you can now choose the model family. The working path is now intentionally narrowed to:

- `tcn_ae`: original TCN-AE baseline
- `tcn_coupling_ae`: TCN-AE with lightweight variable coupling enhancement
- `all`: run the baseline and coupling pair for direct comparison

## PMSM Five-Variable Baseline

The formal PMSM baseline for the mixing-pot proxy study is now available as a preset:

```bash
python3 src/run_experiment.py \
  --dataset pmsm \
  --preset pmsm-baseline-v1 \
  --pmsm-csv /home/jw/projects/bioma-tcn-ae/data/PMSM/pmsm.csv
```

This preset fixes:

- `torque,motor_speed,stator_yoke,stator_tooth,stator_winding`
- `window_length=128`
- `window_stride=16`
- `error_window_length=64`
- `batch_size=8`
- explicit fixed `train_groups` / `test_groups`
- `epochs=35`
- `max_train_windows=4000`
- `kernel_size=5`
- `latent_sample_rate=16`
- `validation_split=0.05`

Representative profile figures are limited to `42,65,79` and the output folder becomes:

```text
outputs/pmsm/pmsm_baseline_v1/
```

The folder includes:

- `training_loss.png`
- `training_history.csv`
- `run_summary.json`
- representative `anomaly_score_*.png` plots
- `reconstruction_normal_window.png`
- `reconstruction_anomalous_window.png`
- `dataset_summary.csv`
- `hyperparameters.csv`
- `anomaly_score_statistics.csv`
- `analysis_template.md`
- `formal_experiment_description.md`

## PMSM proxy comparison suite

To compare the baseline and coupling-enhanced TCN on the same PMSM split:

```bash
python3 src/run_experiment.py \
  --dataset pmsm \
  --preset pmsm-baseline-v1 \
  --model-family all \
  --experiment-name proxy_compare_v1 \
  --pmsm-csv /home/jw/projects/bioma-tcn-ae/data/PMSM/pmsm.csv
```

This produces:

- `outputs/pmsm/proxy_compare_v1/tcn_ae/`
- `outputs/pmsm/proxy_compare_v1/tcn_coupling_ae/`
- `outputs/pmsm/proxy_compare_v1/comparison_summary.json`

Each model summary records proxy-study metadata, the condition vector definition, and profile-level statistics including:

- overall anomaly-score mean / std / max
- stable-segment mean / std
- transition-region peak response

## Baseline stabilization suite

To compare kernel size and latent sample rate without changing other baseline settings:

```bash
python3 src/run_stability_suite.py
```

This produces experiment folders such as:

- `outputs/pmsm/kernel_5/`
- `outputs/pmsm/kernel_7/`
- `outputs/pmsm/kernel_9/`
- `outputs/pmsm/latent_8/`
- `outputs/pmsm/latent_16/`
- `outputs/pmsm/latent_32/`

Each folder stores the same artifacts as the formal baseline, so the results can be compared directly.

## PMSM proxy fault injection

To build a labeled proxy-fault version of PMSM for the mixing-pot study:

```bash
python3 src/inject_pmsm_faults.py \
  --input-csv /home/jw/projects/bioma-tcn-ae/data/PMSM/pmsm.csv \
  --output-csv /home/jw/projects/bioma-tcn-ae/data/PMSM/pmsm_injected_v1.csv
```

This injects three proxy fault families on the default PMSM test profiles:

- `load_increase`: torque rises while speed drops, approximating heavy-load / viscosity increase
- `thermal_drift`: thermal proxy variables drift upward, approximating heating imbalance
- `coupling_mismatch`: torque-speed-temperature relation is broken, approximating abnormal state coupling

The script writes:

- `data/PMSM/pmsm_injected_v1.csv`
- `data/PMSM/pmsm_injected_v1_injection_summary.csv`
- `data/PMSM/pmsm_injected_v1_injection_summary.json`

You can then run any PMSM experiment with labels enabled:

```bash
python3 src/run_experiment.py \
  --dataset pmsm \
  --preset pmsm-baseline-v1 \
  --model-family tcn_coupling_ae \
  --pmsm-csv /home/jw/projects/bioma-tcn-ae/data/PMSM/pmsm_injected_v1.csv \
  --pmsm-label-column injected_fault \
  --experiment-name pmsm_coupling_injected_v1
```

When `--pmsm-label-column` is provided, the output summaries additionally record point-level and event-level detection metrics.

## Notes

- The current repository still depends on the versions in `requirements.txt`.
- The first PMSM stage is intentionally minimal and unsupervised so that you can establish a clean TCN-AE baseline before adding condition modulation, transfer learning, or interpretability modules.
- For PMSM, the anomaly score should be interpreted as a state-deviation response under changing operating conditions, not as a confirmed fault label.
