import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy
import pandas

import utilities
from experiment_configs import PMSM_BASELINE_V1
from pmsm_data import PMSMData

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PMSM_MODEL_SPECS = {
    "tcn_ae": {
        "label": "TCN-AE baseline",
        "family": "tcn",
        "condition_mode": "none",
        "coupling_mode": "none",
    },
    "tcn_coupling_ae": {
        "label": "TCN-AE + variable coupling",
        "family": "tcn",
        "condition_mode": "none",
        "coupling_mode": "channel_mix",
    },
    "lstm_ae": {
        "label": "LSTM-AE",
        "family": "lstm",
        "condition_mode": "none",
        "coupling_mode": "none",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run PMSM anomaly detection experiments.")
    parser.add_argument("--dataset", choices=["pmsm"], default="pmsm")
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "outputs"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--window-length", type=int, default=None)
    parser.add_argument("--window-stride", type=int, default=None)
    parser.add_argument("--error-window-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-train-windows", type=int, default=None)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--latent-sample-rate", type=int, default=None)
    parser.add_argument("--kernel-size", type=int, default=None)
    parser.add_argument("--validation-split", type=float, default=None)
    parser.add_argument("--covariance-reg", type=float, default=None)
    parser.add_argument("--score-smoothing-window", type=int, default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--representative-profiles", default=None)
    parser.add_argument(
        "--preset",
        choices=[
            "none",
            "pmsm-baseline-v1",
        ],
        default="none",
    )
    parser.add_argument(
        "--model-family",
        choices=[
            "tcn_ae",
            "tcn_coupling_ae",
            "lstm_ae",
            "all",
        ],
        default="tcn_ae",
    )

    parser.add_argument("--pmsm-csv", default=os.path.join(PROJECT_ROOT, "data", "PMSM", "pmsm.csv"))
    parser.add_argument("--pmsm-input-columns", default=None)
    parser.add_argument("--pmsm-condition-columns", default=None)
    parser.add_argument("--pmsm-condition-stats", default="mean,std")
    parser.add_argument("--pmsm-group-column", default="profile_id")
    parser.add_argument("--pmsm-time-column", default=None)
    parser.add_argument("--pmsm-label-column", default=None)
    parser.add_argument("--pmsm-train-split", type=float, default=0.7)
    parser.add_argument("--pmsm-train-profiles", default=None)
    parser.add_argument("--pmsm-test-profiles", default=None)
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used for reproducible PMSM profile shuffling when train/test profiles are not explicitly set.",
    )
    parser.add_argument("--condition-hidden-units", type=int, default=32)
    parser.add_argument("--coupling-hidden-units", type=int, default=32)
    return parser.parse_args()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): to_jsonable(val) for key, val in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, numpy.integer):
        return int(value)
    if isinstance(value, numpy.floating):
        return float(value)
    if isinstance(value, numpy.ndarray):
        return value.tolist()
    return value


def maybe_limit_train_windows(train_X, max_train_windows):
    if max_train_windows is None or train_X.shape[0] <= max_train_windows:
        return train_X
    return train_X[:max_train_windows]


def parse_int_list(raw_value):
    if raw_value is None or raw_value.strip() == "":
        return None
    return [int(item.strip()) for item in raw_value.split(",") if item.strip()]


def parse_input_columns(raw_columns):
    if raw_columns is None or raw_columns.strip() == "":
        return None
    return [column.strip() for column in raw_columns.split(",") if column.strip()]


def parse_float_list(raw_value):
    if raw_value is None or raw_value.strip() == "":
        return None
    return [float(item.strip()) for item in raw_value.split(",") if item.strip()]


def parse_condition_stats(raw_stats):
    if raw_stats is None or raw_stats.strip() == "":
        return ("mean",)
    return tuple(item.strip() for item in raw_stats.split(",") if item.strip())


def apply_preset_defaults(args):
    if args.preset != "pmsm-baseline-v1":
        return

    preset = PMSM_BASELINE_V1

    if args.pmsm_input_columns is None:
        args.pmsm_input_columns = ",".join(preset["input_columns"])
    if args.window_length is None:
        args.window_length = preset["window_length"]
    if args.window_stride is None:
        args.window_stride = preset["window_stride"]
    if args.error_window_length == 128:
        args.error_window_length = preset["error_window_length"]
    if args.batch_size == 32:
        args.batch_size = preset["batch_size"]
    if args.epochs == 5:
        args.epochs = preset["epochs"]
    if args.max_train_windows is None:
        args.max_train_windows = preset["max_train_windows"]
    if args.kernel_size is None:
        args.kernel_size = preset["kernel_size"]
    if args.latent_sample_rate is None:
        args.latent_sample_rate = preset["latent_sample_rate"]
    if args.validation_split is None:
        args.validation_split = preset["validation_split"]
    if args.covariance_reg is None:
        args.covariance_reg = preset["covariance_reg"]
    if args.score_smoothing_window is None:
        args.score_smoothing_window = preset["score_smoothing_window"]
    if args.representative_profiles is None:
        args.representative_profiles = ",".join(str(p) for p in preset["representative_profiles"])
    if args.experiment_name is None:
        args.experiment_name = preset.get("experiment_name", "pmsm_baseline_v1")
    if args.pmsm_train_profiles is None:
        args.pmsm_train_profiles = ",".join(str(p) for p in preset["train_groups"])
    if args.pmsm_test_profiles is None:
        args.pmsm_test_profiles = ",".join(str(p) for p in preset["test_groups"])


def resolve_pmsm_batch_size(args):
    return args.batch_size


def resolve_pmsm_max_train_windows(args):
    if args.max_train_windows is not None:
        return args.max_train_windows
    return 12000


def resolve_latent_sample_rate(args, window_length, dataset_name):
    if args.latent_sample_rate is not None:
        return args.latent_sample_rate
    return max(4, min(32, window_length // 4))


def resolve_validation_split(args, dataset_name):
    if args.validation_split is not None:
        return args.validation_split
    return 0.05


def resolve_kernel_size(args, dataset_name):
    if args.kernel_size is not None:
        return args.kernel_size
    return 5


def resolve_covariance_reg(args):
    if args.covariance_reg is not None:
        return args.covariance_reg
    return 1e-6


def resolve_score_smoothing_window(args):
    if args.score_smoothing_window is not None:
        return args.score_smoothing_window
    return 50


def resolve_output_dir(args, dataset_name):
    if args.experiment_name is not None:
        return os.path.join(args.output_dir, dataset_name, args.experiment_name)
    return os.path.join(args.output_dir, dataset_name)


def save_training_plot(history, output_path):
    if history is None:
        return
    losses = history.history.get("loss", [])
    val_losses = history.history.get("val_loss", [])
    plt.figure(figsize=(8, 4))
    if len(losses) > 0:
        plt.plot(losses, label="train_loss")
    if len(val_losses) > 0:
        plt.plot(val_losses, label="val_loss")
    if len(losses) > 0 or len(val_losses) > 0:
        plt.legend(loc="best")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_training_history(history, output_path):
    if history is None:
        return
    pandas.DataFrame(history.history).to_csv(output_path, index_label="epoch")


def moving_average(values, window_size):
    window_size = max(1, int(window_size))
    kernel = numpy.ones((window_size,), dtype="float32") / float(window_size)
    return numpy.convolve(values, kernel, mode="valid")


def rolling_median(values, window_size):
    if len(values) == 0:
        return numpy.empty((0,), dtype="float32")
    window_size = max(1, int(window_size))
    if window_size % 2 == 0:
        window_size += 1
    series = pandas.Series(values)
    return (
        series.rolling(window=window_size, center=True, min_periods=1)
        .median()
        .to_numpy(dtype="float32", copy=False)
    )


def subtract_score_background(values, window_size):
    if len(values) == 0:
        return numpy.empty((0,), dtype="float32")
    baseline = rolling_median(values, window_size)
    adjusted = values - baseline
    adjusted = numpy.maximum(adjusted, 0.0)
    return adjusted.astype("float32", copy=False)


def resolve_background_window(args):
    return max(51, resolve_score_smoothing_window(args) * 4 + 1)


def aggregate_overlapping_windows(window_scores, window_starts, window_length, series_length):
    aggregated = numpy.zeros(series_length, dtype="float32")
    counts = numpy.zeros(series_length, dtype="float32")
    for idx, start in enumerate(window_starts):
        end = start + window_length
        aggregated[start:end] += float(window_scores[idx])
        counts[start:end] += 1.0
    valid = counts > 0
    if numpy.any(valid):
        aggregated[valid] = aggregated[valid] / counts[valid]
    return aggregated, valid


def smooth_score_series(aggregated, valid_mask, error_window_length, smoothing_window):
    if not numpy.any(valid_mask):
        return numpy.empty((0,), dtype="float32")
    effective_length = int(valid_mask.sum())
    aggregated = aggregated[:effective_length]
    rolling = moving_average(aggregated, error_window_length)
    if rolling.shape[0] == 0:
        return numpy.empty((0,), dtype="float32")
    smoothed = moving_average(rolling, min(smoothing_window, rolling.shape[0]))
    return smoothed.astype("float32", copy=False)


def reconstruct_sequence_scores(model, sequence, window_length, error_window_length, smoothing_window, random_seed=42):
    from tcnae import compute_mahalanobis_reconstruction_score

    windows = sequence["window_values"]
    if windows.shape[0] == 0:
        return numpy.empty((0,), dtype="float32")

    condition = sequence.get("window_conditions")
    if not getattr(model, "requires_condition", False):
        condition = None
    reconstructed = model.reconstruct(windows, condition=condition, verbose=0)
    # Baseline anomaly score uses the original TCN-AE Mahalanobis reconstruction error score.
    return compute_mahalanobis_reconstruction_score(
        reconstructed=reconstructed,
        reference=windows,
        error_window_length=error_window_length,
        smoothing_window=smoothing_window,
        covariance_reg=getattr(model, "covariance_reg", 1e-6),
        random_seed=random_seed,
    )


def derive_operating_masks(series_values, score_length, error_window_length):
    if score_length == 0:
        return numpy.zeros((0,), dtype=bool), numpy.zeros((0,), dtype=bool)

    diffs = numpy.diff(series_values, axis=0)
    if diffs.shape[0] == 0:
        return numpy.zeros((score_length,), dtype=bool), numpy.ones((score_length,), dtype=bool)

    change_signal = numpy.linalg.norm(diffs, axis=1)
    smooth_window = min(5, max(1, change_signal.shape[0]))
    change_signal = moving_average(change_signal, smooth_window)
    aligned = change_signal[:score_length]
    if aligned.shape[0] < score_length:
        aligned = numpy.pad(aligned, (0, score_length - aligned.shape[0]), mode="edge")

    high_threshold = numpy.quantile(aligned, 0.9) if aligned.shape[0] > 0 else 0.0
    low_threshold = numpy.quantile(aligned, 0.4) if aligned.shape[0] > 0 else 0.0
    transition_mask = aligned >= high_threshold
    stable_mask = aligned <= low_threshold
    return transition_mask, stable_mask


def summarize_anomaly_score(sequence, anomaly_score, error_window_length):
    transition_mask, stable_mask = derive_operating_masks(
        sequence.get("score_series", sequence["scaled_series"]).values,
        len(anomaly_score),
        error_window_length,
    )
    summary = {
        "score_mean": float(numpy.mean(anomaly_score)) if len(anomaly_score) > 0 else 0.0,
        "score_std": float(numpy.std(anomaly_score)) if len(anomaly_score) > 0 else 0.0,
        "score_max": float(numpy.max(anomaly_score)) if len(anomaly_score) > 0 else 0.0,
        "transition_peak": float(numpy.max(anomaly_score[transition_mask])) if numpy.any(transition_mask) else 0.0,
        "stable_mean": float(numpy.mean(anomaly_score[stable_mask])) if numpy.any(stable_mask) else 0.0,
        "stable_std": float(numpy.std(anomaly_score[stable_mask])) if numpy.any(stable_mask) else 0.0,
    }
    return summary


def longest_exceed_run(anomaly_score, threshold):
    if len(anomaly_score) == 0:
        return 0
    exceed = numpy.asarray(anomaly_score > threshold, dtype=bool)
    best = 0
    current = 0
    for flag in exceed:
        if flag:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def compute_threshold_metrics(sequence, anomaly_score, threshold, error_window_length):
    if len(anomaly_score) == 0:
        return {
            "exceed_ratio": 0.0,
            "longest_exceed_run": 0,
            "normal_above_threshold_ratio": 0.0,
            "labeled_point_count": 0,
            "anomaly_point_count": 0,
            "predicted_positive_count": 0,
            "true_positive_count": 0,
            "point_precision": None,
            "point_recall": None,
            "point_f1": None,
            "event_count": 0,
            "detected_event_count": 0,
            "predicted_event_count": 0,
            "event_recall": None,
            "event_precision": None,
            "event_f1": None,
            "mean_detection_delay": None,
        }
    transition_mask, stable_mask = derive_operating_masks(
        sequence.get("score_series", sequence["scaled_series"]).values,
        len(anomaly_score),
        error_window_length,
    )
    exceed_ratio = float(numpy.mean(anomaly_score > threshold))
    if numpy.any(stable_mask):
        normal_above_threshold_ratio = float(numpy.mean(anomaly_score[stable_mask] > threshold))
    else:
        normal_above_threshold_ratio = 0.0
    labels = numpy.asarray(sequence.get("is_anomaly", []), dtype=int)[: len(anomaly_score)]
    predictions = numpy.asarray(anomaly_score > threshold, dtype=int)
    labeled_metrics = compute_labeled_detection_metrics(labels, predictions)
    return {
        "exceed_ratio": exceed_ratio,
        "longest_exceed_run": longest_exceed_run(anomaly_score, threshold),
        "normal_above_threshold_ratio": normal_above_threshold_ratio,
        **labeled_metrics,
    }


def compute_window_reconstruction_scores(model, windows, condition=None):
    if windows.shape[0] == 0:
        return numpy.empty((0,), dtype="float32"), numpy.empty_like(windows)
    reconstructed = model.reconstruct(windows, condition=condition, verbose=0)
    scores = numpy.sqrt(numpy.mean(numpy.square(reconstructed - windows), axis=(1, 2))).astype("float32", copy=False)
    return scores, reconstructed


def estimate_threshold(train_scores):
    if train_scores.shape[0] == 0:
        return 0.0
    return float(numpy.quantile(train_scores, 0.995))


def compute_training_baseline_scores(model, train_sequences, error_window_length, smoothing_window, random_seed=42):
    all_scores = []
    for sequence in train_sequences:
        sequence_scores = reconstruct_sequence_scores(
            model,
            sequence,
            window_length=sequence["window_values"].shape[1] if sequence["window_values"].ndim >= 2 else 0,
            error_window_length=error_window_length,
            smoothing_window=smoothing_window,
            random_seed=random_seed,
        )
        if sequence_scores.shape[0] > 0:
            all_scores.append(sequence_scores)
    if len(all_scores) == 0:
        return numpy.empty((0,), dtype="float32")
    return numpy.concatenate(all_scores).astype("float32", copy=False)


def safe_ratio(numerator, denominator):
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def compute_labeled_detection_metrics(labels, predictions):
    labels = numpy.asarray(labels, dtype=int)
    predictions = numpy.asarray(predictions, dtype=int)
    aligned_length = min(len(labels), len(predictions))
    labels = labels[:aligned_length]
    predictions = predictions[:aligned_length]
    if aligned_length == 0:
        return {
            "labeled_point_count": 0,
            "anomaly_point_count": 0,
            "predicted_positive_count": 0,
            "true_positive_count": 0,
            "point_precision": None,
            "point_recall": None,
            "point_f1": None,
            "event_count": 0,
            "detected_event_count": 0,
            "predicted_event_count": 0,
            "event_recall": None,
            "event_precision": None,
            "event_f1": None,
            "mean_detection_delay": None,
        }

    anomaly_point_count = int(labels.sum())
    predicted_positive_count = int(predictions.sum())
    true_positive_count = int(numpy.sum((labels == 1) & (predictions == 1)))
    point_precision = safe_ratio(true_positive_count, predicted_positive_count)
    point_recall = safe_ratio(true_positive_count, anomaly_point_count)
    if point_precision is None or point_recall is None or (point_precision + point_recall) == 0.0:
        point_f1 = None
    else:
        point_f1 = float(2.0 * point_precision * point_recall / (point_precision + point_recall))

    real_events = utilities.get_anomaly_windows(labels)
    predicted_events = utilities.get_anomaly_windows(predictions)
    detected_event_count = 0
    matched_predicted_events = 0
    detection_delays = []

    for start, end in real_events:
        detected_here = False
        for pred_start, pred_end in predicted_events:
            if pred_end < start or pred_start > end:
                continue
            detected_here = True
            detection_delays.append(max(0, int(pred_start) - int(start)))
            break
        if detected_here:
            detected_event_count += 1

    for pred_start, pred_end in predicted_events:
        for start, end in real_events:
            if pred_end < start or pred_start > end:
                continue
            matched_predicted_events += 1
            break

    event_count = int(len(real_events))
    predicted_event_count = int(len(predicted_events))
    event_recall = safe_ratio(detected_event_count, event_count)
    event_precision = safe_ratio(matched_predicted_events, predicted_event_count)
    if event_precision is None or event_recall is None or (event_precision + event_recall) == 0.0:
        event_f1 = None
    else:
        event_f1 = float(2.0 * event_precision * event_recall / (event_precision + event_recall))

    return {
        "labeled_point_count": int(aligned_length),
        "anomaly_point_count": anomaly_point_count,
        "predicted_positive_count": predicted_positive_count,
        "true_positive_count": true_positive_count,
        "point_precision": point_precision,
        "point_recall": point_recall,
        "point_f1": point_f1,
        "event_count": event_count,
        "detected_event_count": detected_event_count,
        "predicted_event_count": predicted_event_count,
        "event_recall": event_recall,
        "event_precision": event_precision,
        "event_f1": event_f1,
        "mean_detection_delay": float(numpy.mean(detection_delays)) if detection_delays else None,
    }


def summarize_optional_metric(statistics_rows, key):
    values = [row[key] for row in statistics_rows if row.get(key) is not None]
    if not values:
        return None
    return float(numpy.mean(values))


def summarize_statistics_rows(statistics_rows, prefix):
    if not statistics_rows:
        return {
            "score_mean_avg": 0.0,
            "stable_mean_avg": 0.0,
            "transition_peak_avg": 0.0,
            "peak_gap_avg": 0.0,
            "exceed_ratio_avg": 0.0,
            "longest_exceed_run_avg": 0.0,
            "normal_above_threshold_ratio_avg": 0.0,
            "labeled_point_count_avg": 0.0,
            "anomaly_point_count_avg": 0.0,
            "predicted_positive_count_avg": 0.0,
            "true_positive_count_avg": 0.0,
            "point_precision_avg": None,
            "point_recall_avg": None,
            "point_f1_avg": None,
            "event_count_avg": 0.0,
            "detected_event_count_avg": 0.0,
            "predicted_event_count_avg": 0.0,
            "event_recall_avg": None,
            "event_precision_avg": None,
            "event_f1_avg": None,
            "mean_detection_delay_avg": None,
        }
    return {
        "score_mean_avg": float(numpy.mean([row["{}_score_mean".format(prefix)] for row in statistics_rows])),
        "stable_mean_avg": float(numpy.mean([row["{}_stable_mean".format(prefix)] for row in statistics_rows])),
        "transition_peak_avg": float(numpy.mean([row["{}_transition_peak".format(prefix)] for row in statistics_rows])),
        "peak_gap_avg": float(numpy.mean([row["{}_peak_gap".format(prefix)] for row in statistics_rows])),
        "exceed_ratio_avg": float(numpy.mean([row["{}_exceed_ratio".format(prefix)] for row in statistics_rows])),
        "longest_exceed_run_avg": float(numpy.mean([row["{}_longest_exceed_run".format(prefix)] for row in statistics_rows])),
        "normal_above_threshold_ratio_avg": float(
            numpy.mean([row["{}_normal_above_threshold_ratio".format(prefix)] for row in statistics_rows])
        ),
        "labeled_point_count_avg": float(numpy.mean([row["{}_labeled_point_count".format(prefix)] for row in statistics_rows])),
        "anomaly_point_count_avg": float(numpy.mean([row["{}_anomaly_point_count".format(prefix)] for row in statistics_rows])),
        "predicted_positive_count_avg": float(
            numpy.mean([row["{}_predicted_positive_count".format(prefix)] for row in statistics_rows])
        ),
        "true_positive_count_avg": float(
            numpy.mean([row["{}_true_positive_count".format(prefix)] for row in statistics_rows])
        ),
        "point_precision_avg": summarize_optional_metric(statistics_rows, "{}_point_precision".format(prefix)),
        "point_recall_avg": summarize_optional_metric(statistics_rows, "{}_point_recall".format(prefix)),
        "point_f1_avg": summarize_optional_metric(statistics_rows, "{}_point_f1".format(prefix)),
        "event_count_avg": float(numpy.mean([row["{}_event_count".format(prefix)] for row in statistics_rows])),
        "detected_event_count_avg": float(
            numpy.mean([row["{}_detected_event_count".format(prefix)] for row in statistics_rows])
        ),
        "predicted_event_count_avg": float(
            numpy.mean([row["{}_predicted_event_count".format(prefix)] for row in statistics_rows])
        ),
        "event_recall_avg": summarize_optional_metric(statistics_rows, "{}_event_recall".format(prefix)),
        "event_precision_avg": summarize_optional_metric(statistics_rows, "{}_event_precision".format(prefix)),
        "event_f1_avg": summarize_optional_metric(statistics_rows, "{}_event_f1".format(prefix)),
        "mean_detection_delay_avg": summarize_optional_metric(statistics_rows, "{}_mean_detection_delay".format(prefix)),
    }


def save_key_value_table(rows, output_path, columns):
    pandas.DataFrame(rows, columns=columns).to_csv(output_path, index=False)


def save_reconstruction_examples(model, built, output_dir):
    best_example = None
    worst_example = None

    for sequence in built["eval_sequences"]:
        condition = sequence["window_conditions"] if getattr(model, "requires_condition", False) else None
        scores, reconstructed = compute_window_reconstruction_scores(
            model,
            sequence["window_values"],
            condition=condition,
        )
        if scores.shape[0] == 0:
            continue

        low_idx = int(numpy.argmin(scores))
        high_idx = int(numpy.argmax(scores))
        low_candidate = {
            "profile_id": sequence["profile_id"],
            "score": float(scores[low_idx]),
            "original": sequence["window_values"][low_idx],
            "reconstructed": reconstructed[low_idx],
        }
        high_candidate = {
            "profile_id": sequence["profile_id"],
            "score": float(scores[high_idx]),
            "original": sequence["window_values"][high_idx],
            "reconstructed": reconstructed[high_idx],
        }

        if best_example is None or low_candidate["score"] < best_example["score"]:
            best_example = low_candidate
        if worst_example is None or high_candidate["score"] > worst_example["score"]:
            worst_example = high_candidate

    examples = []
    if best_example is not None:
        normal_path = os.path.join(output_dir, "reconstruction_normal_window.png")
        utilities.plot_reconstruction_window(
            best_example["original"],
            best_example["reconstructed"],
            built["input_columns"],
            title="Representative low-score reconstruction | profile {} | score {:.4f}".format(
                best_example["profile_id"],
                best_example["score"],
            ),
            output_path=normal_path,
        )
        plt.close()
        examples.append(
            {
                "type": "normal",
                "profile_id": best_example["profile_id"],
                "score": best_example["score"],
                "figure_path": normal_path,
            }
        )

    if worst_example is not None:
        anomaly_path = os.path.join(output_dir, "reconstruction_anomalous_window.png")
        utilities.plot_reconstruction_window(
            worst_example["original"],
            worst_example["reconstructed"],
            built["input_columns"],
            title="Representative high-score reconstruction | profile {} | score {:.4f}".format(
                worst_example["profile_id"],
                worst_example["score"],
            ),
            output_path=anomaly_path,
        )
        plt.close()
        examples.append(
            {
                "type": "anomalous",
                "profile_id": worst_example["profile_id"],
                "score": worst_example["score"],
                "figure_path": anomaly_path,
            }
        )
    return examples


def build_formal_experiment_description(metrics):
    return """# PMSM Baseline Formal Description

为验证改进 TCN 模型在混合锅状态评估任务中的可行性，本实验首先在 PMSM 公开数据集上建立基础对照实验。选择该数据集的原因在于，当前尚缺乏真实混合锅状态数据，而 PMSM 数据中包含与扭矩、转速和温度相关的多变量时序信号，可用于近似模拟混合锅运行过程中的关键状态变化。

在数据预处理阶段，实验固定选取 {input_columns} 共 {feature_count} 个变量作为输入特征，并以 `profile_id` 作为工况分组标识。训练集固定为 {train_group_count} 个 profile，测试集固定为 {test_group_count} 个 profile。原始数据经缺失值检查与数值化后，采用 `StandardScaler` 进行标准化，再以窗口长度 {window_length}、步长 {window_stride} 构造形状为 `{train_shape}` 的多变量时间窗样本。

模型采用原始 TCN-AE 结构，仅将输入维度调整为当前 PMSM 特征维度。训练阶段使用 batch size={batch_size}、学习率={learning_rate}、卷积核大小={kernel_size}、latent sample rate={latent_sample_rate}，共训练 {epochs} 个 epoch，验证集比例为 {validation_split}。训练与测试阶段统一采用基于 Mahalanobis reconstruction error 的 baseline anomaly score，并使用训练序列分数的 99.5% 分位数作为统计阈值。

实验结果从训练/验证损失曲线、多个代表性 profile 的 anomaly score 曲线、典型低分与高分窗口重构图，以及各测试 profile 的异常分数统计表四个方面进行分析。该 baseline 用于后续 `原始 TCN-AE`、`concat` 和 `FiLM` 三类模型的公平对照，后续实验保持相同输入变量、数据划分和训练配置，仅改变条件信息注入方式。
""".format(
        input_columns=", ".join(metrics["input_columns"]),
        feature_count=len(metrics["input_columns"]),
        train_group_count=len(metrics["train_groups"]),
        test_group_count=len(metrics["test_groups"]),
        window_length=metrics["window_length"],
        window_stride=metrics["window_stride"],
        train_shape=metrics["train_X_shape"],
        batch_size=metrics["batch_size"],
        learning_rate=metrics["learning_rate"],
        kernel_size=metrics["kernel_size"],
        latent_sample_rate=metrics["latent_sample_rate"],
        epochs=metrics["epochs_ran"],
        validation_split=metrics["validation_split"],
    )


def create_model(model_name, train_X, args, condition_dim=0):
    from tcnae import LSTMAE
    from tcnae import TCNAE

    if model_name == "lstm_ae":
        latent_units = max(16, min(64, resolve_latent_sample_rate(args, train_X.shape[1], "pmsm") * 2))
        return LSTMAE(
            ts_dimension=train_X.shape[-1],
            latent_units=latent_units,
            decoder_units=latent_units,
            lr=args.learning_rate,
            validation_split=resolve_validation_split(args, "pmsm"),
            verbose=args.verbose,
        )

    spec = PMSM_MODEL_SPECS[model_name]
    return TCNAE(
        ts_dimension=train_X.shape[-1],
        lr=args.learning_rate,
        latent_sample_rate=resolve_latent_sample_rate(args, train_X.shape[1], "pmsm"),
        kernel_size=resolve_kernel_size(args, "pmsm"),
        validation_split=resolve_validation_split(args, "pmsm"),
        covariance_reg=resolve_covariance_reg(args),
        score_smoothing_window=resolve_score_smoothing_window(args),
        error_window_length=args.error_window_length,
        condition_dim=condition_dim,
        condition_mode=spec["condition_mode"],
        condition_hidden_units=args.condition_hidden_units,
        coupling_mode=spec.get("coupling_mode", "none"),
        coupling_hidden_units=args.coupling_hidden_units,
        verbose=args.verbose,
    )


def resolve_model_names(args):
    if args.model_family == "all":
        return ["tcn_ae", "tcn_coupling_ae"]
    return [args.model_family]


def run_single_pmsm_model(model_name, args, built, output_dir):
    train_X = built["train_X"]
    train_condition = built["train_condition"]
    representative_profiles = parse_int_list(args.representative_profiles)
    checkpoint_path = os.path.join(output_dir, "best_model.weights.h5")

    model = create_model(model_name, train_X, args, condition_dim=train_condition.shape[-1])
    history = model.fit(
        train_X,
        train_X,
        batch_size=resolve_pmsm_batch_size(args),
        epochs=args.epochs,
        verbose=args.verbose,
        train_condition=train_condition if getattr(model, "requires_condition", False) else None,
        checkpoint_path=checkpoint_path,
    )

    ensure_dir(output_dir)
    save_training_plot(history, os.path.join(output_dir, "training_loss.png"))
    save_training_history(history, os.path.join(output_dir, "training_history.csv"))

    train_scores = compute_training_baseline_scores(
        model,
        built["train_sequences"],
        error_window_length=args.error_window_length,
        smoothing_window=resolve_score_smoothing_window(args),
        random_seed=args.random_seed,
    )
    threshold = estimate_threshold(train_scores)

    sequence_summaries = []
    statistics_rows = []
    for sequence in built["eval_sequences"]:
        anomaly_score = reconstruct_sequence_scores(
            model,
            sequence,
            window_length=train_X.shape[1],
            error_window_length=args.error_window_length,
            smoothing_window=resolve_score_smoothing_window(args),
            random_seed=args.random_seed,
        )
        raw_stats = summarize_anomaly_score(sequence, anomaly_score, args.error_window_length)
        raw_stats["threshold"] = threshold
        raw_stats.update(compute_threshold_metrics(sequence, anomaly_score, threshold, args.error_window_length))
        figure_path = None
        if representative_profiles is None or int(sequence["profile_id"]) in representative_profiles:
            profile_name = str(sequence["profile_id"]).replace("/", "_")
            figure_path = os.path.join(output_dir, "anomaly_score_raw_{}.png".format(profile_name))
            utilities.plot_sequence_anomaly(
                sequence.get("score_series", sequence["scaled_series"].iloc[: len(anomaly_score)]),
                anomaly_score,
                anomaly_labels=sequence["is_anomaly"][: len(anomaly_score)],
                value_columns=built["input_columns"][: min(3, len(built["input_columns"]))],
                title="{} | raw score | PMSM profile {}".format(
                    PMSM_MODEL_SPECS[model_name]["label"],
                    sequence["profile_id"],
                ),
                output_path=figure_path,
                threshold=threshold,
            )
            plt.close()
        sequence_summaries.append(
            {
                "profile_id": sequence["profile_id"],
                "series_length": int(len(sequence["scaled_series"])),
                "anomaly_score_length": int(len(anomaly_score)),
                "raw_figure_path": figure_path,
                "statistics_raw": raw_stats,
            }
        )
        row = {
            "profile_id": sequence["profile_id"],
            "series_length": int(len(sequence["scaled_series"])),
            "anomaly_score_length": int(len(anomaly_score)),
            "raw_score_mean": raw_stats["score_mean"],
            "raw_score_std": raw_stats["score_std"],
            "raw_score_max": raw_stats["score_max"],
            "raw_stable_mean": raw_stats["stable_mean"],
            "raw_stable_std": raw_stats["stable_std"],
            "raw_transition_peak": raw_stats["transition_peak"],
            "raw_peak_gap": raw_stats["transition_peak"] - raw_stats["stable_mean"],
            "raw_threshold": raw_stats["threshold"],
            "raw_exceed_ratio": raw_stats["exceed_ratio"],
            "raw_longest_exceed_run": raw_stats["longest_exceed_run"],
            "raw_normal_above_threshold_ratio": raw_stats["normal_above_threshold_ratio"],
            "raw_labeled_point_count": raw_stats["labeled_point_count"],
            "raw_anomaly_point_count": raw_stats["anomaly_point_count"],
            "raw_predicted_positive_count": raw_stats["predicted_positive_count"],
            "raw_true_positive_count": raw_stats["true_positive_count"],
            "raw_point_precision": raw_stats["point_precision"],
            "raw_point_recall": raw_stats["point_recall"],
            "raw_point_f1": raw_stats["point_f1"],
            "raw_event_count": raw_stats["event_count"],
            "raw_detected_event_count": raw_stats["detected_event_count"],
            "raw_predicted_event_count": raw_stats["predicted_event_count"],
            "raw_event_recall": raw_stats["event_recall"],
            "raw_event_precision": raw_stats["event_precision"],
            "raw_event_f1": raw_stats["event_f1"],
            "raw_mean_detection_delay": raw_stats["mean_detection_delay"],
        }
        statistics_rows.append(row)

    reconstruction_examples = save_reconstruction_examples(model, built, output_dir)
    val_losses = history.history.get("val_loss", [])
    best_epoch = int(numpy.argmin(val_losses) + 1) if len(val_losses) > 0 else None
    best_val_loss = float(numpy.min(val_losses)) if len(val_losses) > 0 else None
    save_key_value_table(
        [
            {"item": "dataset", "value": "pmsm"},
            {"item": "rows", "value": built["inspection"]["rows"]},
            {"item": "feature_count", "value": len(built["input_columns"])},
            {"item": "train_window_count", "value": train_X.shape[0]},
            {"item": "test_window_count", "value": built["test_window_count"]},
            {"item": "train_group_count", "value": len(built["train_groups"])},
            {"item": "test_group_count", "value": len(built["test_groups"])},
        ],
        os.path.join(output_dir, "dataset_summary.csv"),
        columns=["item", "value"],
    )
    save_key_value_table(
        [
            {"parameter": "input_columns", "value": ",".join(built["input_columns"])},
            {"parameter": "train_groups", "value": ",".join(str(v) for v in built["train_groups"])},
            {"parameter": "test_groups", "value": ",".join(str(v) for v in built["test_groups"])},
            {"parameter": "window_length", "value": train_X.shape[1]},
            {"parameter": "window_stride", "value": args.window_stride or 8},
            {"parameter": "error_window_length", "value": args.error_window_length},
            {"parameter": "batch_size", "value": resolve_pmsm_batch_size(args)},
            {"parameter": "learning_rate", "value": args.learning_rate},
            {"parameter": "epochs", "value": args.epochs},
            {"parameter": "kernel_size", "value": resolve_kernel_size(args, "pmsm")},
            {"parameter": "latent_sample_rate", "value": resolve_latent_sample_rate(args, train_X.shape[1], "pmsm")},
            {"parameter": "validation_split", "value": resolve_validation_split(args, "pmsm")},
            {"parameter": "max_train_windows", "value": resolve_pmsm_max_train_windows(args)},
            {"parameter": "pmsm_label_column", "value": args.pmsm_label_column or ""},
            {"parameter": "score_threshold_q995_raw", "value": threshold},
        ],
        os.path.join(output_dir, "hyperparameters.csv"),
        columns=["parameter", "value"],
    )
    raw_metric_summary = summarize_statistics_rows(statistics_rows, "raw")

    pandas.DataFrame(statistics_rows).to_csv(os.path.join(output_dir, "anomaly_score_statistics.csv"), index=False)
    total_labeled_points = int(sum(len(sequence["is_anomaly"]) for sequence in built["eval_sequences"]))
    total_labeled_anomaly_points = int(sum(int(numpy.sum(sequence["is_anomaly"])) for sequence in built["eval_sequences"]))

    metrics = {
        "dataset": "pmsm",
        "proxy_target": "mixing-pot-state-evaluation",
        "study_goal": "condition-robust state evaluation on a proxy dataset",
        "model_name": model_name,
        "model_label": PMSM_MODEL_SPECS[model_name]["label"],
        "condition_mode": PMSM_MODEL_SPECS[model_name]["condition_mode"],
        "coupling_mode": PMSM_MODEL_SPECS[model_name].get("coupling_mode", "none"),
        "train_X_shape": list(train_X.shape),
        "train_condition_shape": list(train_condition.shape),
        "condition_columns": built["condition_columns"],
        "test_X_shape": list(built["test_X"].shape),
        "test_window_count": int(built["test_window_count"]),
        "pmsm_label_column": args.pmsm_label_column,
        "label_available": bool(args.pmsm_label_column),
        "total_labeled_points": total_labeled_points,
        "total_labeled_anomaly_points": total_labeled_anomaly_points,
        "input_columns": built["input_columns"],
        "train_groups": built["train_groups"],
        "test_groups": built["test_groups"],
        "window_length": int(train_X.shape[1]),
        "window_stride": int(args.window_stride or 8),
        "batch_size": resolve_pmsm_batch_size(args),
        "learning_rate": args.learning_rate,
        "epochs_ran": int(len(history.history.get("loss", []))),
        "best_epoch": best_epoch,
        "best_model_checkpoint": checkpoint_path,
        "best_val_loss": best_val_loss,
        "kernel_size": resolve_kernel_size(args, "pmsm"),
        "validation_split": resolve_validation_split(args, "pmsm"),
        "latent_sample_rate": resolve_latent_sample_rate(args, train_X.shape[1], "pmsm"),
        "max_train_windows": resolve_pmsm_max_train_windows(args),
        "covariance_reg": resolve_covariance_reg(args),
        "condition_hidden_units": args.condition_hidden_units,
        "coupling_hidden_units": args.coupling_hidden_units,
        "score_smoothing_window": resolve_score_smoothing_window(args),
        "anomaly_score_method": "Mahalanobis reconstruction error score",
        "score_threshold_raw": threshold,
        "raw_metric_summary": raw_metric_summary,
        "score_mean_avg_raw": raw_metric_summary["score_mean_avg"],
        "stable_mean_avg_raw": raw_metric_summary["stable_mean_avg"],
        "transition_peak_avg_raw": raw_metric_summary["transition_peak_avg"],
        "peak_gap_avg_raw": raw_metric_summary["peak_gap_avg"],
        "exceed_ratio_avg_raw": raw_metric_summary["exceed_ratio_avg"],
        "longest_exceed_run_avg_raw": raw_metric_summary["longest_exceed_run_avg"],
        "normal_above_threshold_ratio_avg_raw": raw_metric_summary["normal_above_threshold_ratio_avg"],
        "training_history_columns": list(history.history.keys()),
        "final_train_loss": float(history.history["loss"][-1]) if len(history.history.get("loss", [])) > 0 else None,
        "final_val_loss": float(history.history["val_loss"][-1]) if len(history.history.get("val_loss", [])) > 0 else None,
        "representative_profiles": representative_profiles,
        "reconstruction_examples": reconstruction_examples,
        "sequence_summaries": sequence_summaries,
        "inspection": built["inspection"],
    }
    with open(os.path.join(output_dir, "run_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(metrics), fh, indent=2)
    with open(os.path.join(output_dir, "analysis_template.md"), "w", encoding="utf-8") as fh:
        fh.write(build_analysis_template(metrics))
    with open(os.path.join(output_dir, "formal_experiment_description.md"), "w", encoding="utf-8") as fh:
        fh.write(build_formal_experiment_description(metrics))
    return metrics


def run_pmsm(args):
    model_names = resolve_model_names(args)
    window_length = args.window_length or 256
    dataset = PMSMData(
        csv_path=args.pmsm_csv,
        input_columns=parse_input_columns(args.pmsm_input_columns),
        condition_columns=parse_input_columns(args.pmsm_condition_columns),
        condition_stats=parse_condition_stats(args.pmsm_condition_stats),
        window_length=window_length,
        window_stride=args.window_stride or 8,
        error_window_length=args.error_window_length,
        training_split=args.pmsm_train_split,
        group_column=args.pmsm_group_column,
        time_column=args.pmsm_time_column,
        label_column=args.pmsm_label_column,
        training_profiles=parse_int_list(args.pmsm_train_profiles),
        test_profiles=parse_int_list(args.pmsm_test_profiles),
        random_seed=args.random_seed,
        max_train_windows=resolve_pmsm_max_train_windows(args),
        return_test_windows=False,
    )
    built = dataset.build_data(verbose=args.verbose)
    root_output_dir = resolve_output_dir(args, "pmsm")
    ensure_dir(root_output_dir)

    if len(model_names) == 1:
        metrics = run_single_pmsm_model(model_names[0], args, built, root_output_dir)
        return to_jsonable(metrics)

    comparison = {
        "dataset": "pmsm",
        "proxy_target": "mixing-pot-state-evaluation",
        "study_goal": "condition-robust state evaluation on a proxy dataset",
        "comparison_models": {},
    }
    for model_name in model_names:
        model_output_dir = os.path.join(root_output_dir, model_name)
        comparison["comparison_models"][model_name] = run_single_pmsm_model(model_name, args, built, model_output_dir)

    with open(os.path.join(root_output_dir, "comparison_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(comparison), fh, indent=2)
    with open(os.path.join(root_output_dir, "comparison_template.md"), "w", encoding="utf-8") as fh:
        fh.write(build_comparison_template(comparison))
    return to_jsonable(comparison)


def build_analysis_template(metrics):
    profile_lines = []
    for summary in metrics["sequence_summaries"]:
        if not summary["raw_figure_path"]:
            continue
        stats = summary["statistics_raw"]
        profile_lines.append(
            "- Profile {profile_id}: [raw]({raw_figure_path}) | "
            "mean={score_mean:.4f}, std={score_std:.4f}, stable_mean={stable_mean:.4f}, transition_peak={transition_peak:.4f}".format(
                profile_id=summary["profile_id"],
                raw_figure_path=summary["raw_figure_path"],
                score_mean=stats["score_mean"],
                score_std=stats["score_std"],
                stable_mean=stats["stable_mean"],
                transition_peak=stats["transition_peak"],
            )
        )
    profile_block = "\n".join(profile_lines) if profile_lines else "- No representative profiles selected."
    return """# PMSM Proxy Analysis

## Experiment
- Dataset: {dataset}
- Proxy target: mixing-pot state evaluation
- Study goal: {study_goal}
- Model: {model_label}
- Condition mode: {condition_mode}
- Input columns: {input_columns}
- Condition columns: {condition_columns}
- Train shape: {train_shape}
- Validation split: {validation_split}
- Kernel size: {kernel_size}
- Latent sample rate: {latent_sample_rate}

## Representative Profiles
{profiles}

## Analysis Template
### Stable operating segment
- Variable coupling pattern:
- Anomaly score response:
- Interpretation:

### Operating-condition transition
- Variable coupling pattern:
- Anomaly score response:
- Interpretation:

### Repeated periodic condition
- Variable coupling pattern:
- Anomaly score response:
- Interpretation:

## Notes
- This is a proxy-dataset validation, not a real mixing-pot deployment result.
- Compare whether stable_mean drops and transition_peak weakens relative to the baseline.
""".format(
        dataset=metrics["dataset"],
        study_goal=metrics["study_goal"],
        model_label=metrics["model_label"],
        condition_mode=metrics["condition_mode"],
        input_columns=", ".join(metrics["input_columns"]),
        condition_columns=", ".join(metrics["condition_columns"]),
        train_shape=metrics["train_X_shape"],
        validation_split=metrics["validation_split"],
        kernel_size=metrics["kernel_size"],
        latent_sample_rate=metrics["latent_sample_rate"],
        profiles=profile_block,
    )


def build_comparison_template(comparison):
    lines = []
    for model_name, metrics in comparison["comparison_models"].items():
        lines.append("- {} ({})".format(metrics["model_label"], model_name))
        for summary in metrics["sequence_summaries"]:
            stats = summary["statistics_raw"]
            lines.append(
                "  Profile {}: mean={:.4f}, std={:.4f}, stable_mean={:.4f}, transition_peak={:.4f}".format(
                    summary["profile_id"],
                    stats["score_mean"],
                    stats["score_std"],
                    stats["stable_mean"],
                    stats["transition_peak"],
                )
            )
    return "# PMSM Proxy Comparison\n\n" + "\n".join(lines) + "\n"


def write_method_comparison_report(output_dir, rows):
    if len(rows) == 0:
        return
    csv_path = os.path.join(output_dir, "method_comparison_summary.csv")
    md_path = os.path.join(output_dir, "method_comparison_summary.md")
    pandas.DataFrame(rows).to_csv(csv_path, index=False)
    markdown_lines = [
        "# Method Comparison Summary",
        "",
        "| method | stable_mean_avg | peak_gap_avg | exceed_ratio_avg | longest_exceed_run_avg | normal_above_threshold_ratio_avg |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        markdown_lines.append(
            "| {method} | {stable_mean_avg:.4f} | {peak_gap_avg:.4f} | {exceed_ratio_avg:.4f} | {longest_exceed_run_avg:.2f} | {normal_above_threshold_ratio_avg:.4f} |".format(
                **row
            )
        )
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(markdown_lines) + "\n")


def main():
    args = parse_args()
    apply_preset_defaults(args)
    metrics = run_pmsm(args)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
