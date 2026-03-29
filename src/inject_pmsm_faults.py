import argparse
import json
import os

import numpy
import pandas

from experiment_configs import PMSM_BASELINE_V1

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_INPUT = os.path.join(PROJECT_ROOT, "data", "PMSM", "pmsm.csv")
DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "data", "PMSM", "pmsm_injected_v1.csv")
THERMAL_COLUMNS = ("stator_yoke", "stator_tooth", "stator_winding")


def parse_args():
    parser = argparse.ArgumentParser(description="Inject proxy faults into the PMSM dataset.")
    parser.add_argument("--input-csv", default=DEFAULT_INPUT)
    parser.add_argument("--output-csv", default=DEFAULT_OUTPUT)
    parser.add_argument("--profile-column", default="profile_id")
    parser.add_argument("--target-profiles", default=",".join(str(v) for v in PMSM_BASELINE_V1["test_groups"]))
    parser.add_argument("--fault-types", default="load_increase,thermal_drift,coupling_mismatch")
    parser.add_argument("--segments-per-profile", type=int, default=0)
    parser.add_argument("--label-column", default="injected_fault")
    parser.add_argument("--fault-type-column", default="injected_fault_type")
    parser.add_argument("--fault-id-column", default="injected_fault_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-gap",
        type=int,
        default=64,
        help="Minimum gap between injected fault segments within the same profile.",
    )
    return parser.parse_args()


def parse_int_list(raw_value):
    if raw_value is None or raw_value.strip() == "":
        return []
    return [int(item.strip()) for item in raw_value.split(",") if item.strip()]


def parse_str_list(raw_value):
    if raw_value is None or raw_value.strip() == "":
        return []
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def ensure_numeric_scale(series):
    values = pandas.to_numeric(series, errors="coerce")
    scale = float(values.std())
    if not numpy.isfinite(scale) or scale <= 1e-8:
        scale = float(values.abs().mean())
    if not numpy.isfinite(scale) or scale <= 1e-8:
        scale = 1.0
    return scale


def build_envelope(length):
    if length <= 1:
        return numpy.ones((max(length, 1),), dtype="float32")
    grid = numpy.linspace(0.0, numpy.pi, length, dtype="float32")
    return numpy.sin(grid) ** 2


def build_ramp(length):
    if length <= 1:
        return numpy.ones((max(length, 1),), dtype="float32")
    return numpy.linspace(0.0, 1.0, length, dtype="float32")


def select_segments(frame_length, count, segment_specs, rng, min_gap=64):
    if count <= 0 or len(segment_specs) == 0:
        return [], {"requested_segments": int(count), "actual_segments": 0, "skipped_segments": 0, "notes": []}
    start_margin = min(max(160, frame_length // 12), max(1, frame_length // 3))
    latest_start = max(start_margin, frame_length - start_margin - 8)
    if latest_start <= start_margin:
        latest_start = max(0, frame_length - 8)

    occupied = []
    selected = []
    notes = []
    max_attempts = max(16, count * 32)

    for segment_idx, spec in enumerate(segment_specs[:count]):
        duration = int(spec["duration"])
        fault_type = spec["fault_type"]
        if duration <= 0 or frame_length - duration <= 0:
            notes.append(
                "Skipped {} segment {} because duration {} does not fit profile length {}.".format(
                    fault_type,
                    segment_idx,
                    duration,
                    frame_length,
                )
            )
            continue

        start_upper = min(latest_start, frame_length - duration)
        start_lower = min(start_margin, start_upper)
        if start_upper < start_lower:
            start_lower = max(0, start_upper)

        anchor_positions = numpy.linspace(start_lower, start_upper, max(count, 1) + 2, dtype=int)[1:-1]
        anchor = int(anchor_positions[min(segment_idx, len(anchor_positions) - 1)]) if len(anchor_positions) > 0 else start_lower
        jitter_span = max(8, frame_length // 40)
        chosen_start = None

        for _ in range(max_attempts):
            candidate = anchor + int(rng.integers(-jitter_span, jitter_span + 1))
            candidate = max(start_lower, min(start_upper, candidate))
            candidate_end = candidate + duration
            overlaps = False
            for occupied_start, occupied_end in occupied:
                if candidate < occupied_end + min_gap and candidate_end + min_gap > occupied_start:
                    overlaps = True
                    break
            if not overlaps:
                chosen_start = candidate
                break

        if chosen_start is None:
            notes.append(
                "Skipped {} segment {} because no non-overlapping slot was available with min_gap={}.".format(
                    fault_type,
                    segment_idx,
                    min_gap,
                )
            )
            continue

        selected.append(
            {
                "start": int(chosen_start),
                "duration": duration,
                "fault_type": fault_type,
                "intensity_scale": float(spec["intensity_scale"]),
            }
        )
        occupied.append((int(chosen_start), int(chosen_start + duration)))
        occupied.sort()

    return selected, {
        "requested_segments": int(count),
        "actual_segments": int(len(selected)),
        "skipped_segments": int(max(0, count - len(selected))),
        "notes": notes,
    }


def resolve_duration(frame_length, fault_type, intensity_scale):
    if fault_type == "load_increase":
        base = max(192, min(640, frame_length // 10))
    elif fault_type == "thermal_drift":
        base = max(320, min(1200, frame_length // 7))
    else:
        base = max(256, min(960, frame_length // 8))
    return max(96, int(round(base * intensity_scale)))


def apply_load_increase(frame, start, end, intensity_scale):
    length = end - start
    envelope = build_envelope(length)
    ramp = build_ramp(length)
    torque_scale = ensure_numeric_scale(frame["torque"])
    speed_scale = ensure_numeric_scale(frame["motor_speed"])

    frame.loc[start:end - 1, "torque"] += envelope * torque_scale * 1.8 * intensity_scale
    frame.loc[start:end - 1, "motor_speed"] -= envelope * speed_scale * 0.8 * intensity_scale
    for column, weight in (("stator_yoke", 0.18), ("stator_tooth", 0.24), ("stator_winding", 0.32)):
        if column not in frame.columns:
            continue
        column_scale = ensure_numeric_scale(frame[column])
        frame.loc[start:end - 1, column] += ramp * column_scale * weight * intensity_scale
    return ["torque", "motor_speed", "stator_yoke", "stator_tooth", "stator_winding"]


def apply_thermal_drift(frame, start, end, intensity_scale):
    length = end - start
    ramp = build_ramp(length)
    target_columns = []
    for column, weight in (("stator_yoke", 0.9), ("stator_tooth", 1.1), ("stator_winding", 1.3)):
        if column not in frame.columns:
            continue
        column_scale = ensure_numeric_scale(frame[column])
        frame.loc[start:end - 1, column] += ramp * column_scale * weight * intensity_scale
        target_columns.append(column)
    return target_columns


def apply_coupling_mismatch(frame, start, end, intensity_scale):
    length = end - start
    envelope = build_envelope(length)
    ramp = build_ramp(length)
    torque_scale = ensure_numeric_scale(frame["torque"])
    speed_scale = ensure_numeric_scale(frame["motor_speed"])

    frame.loc[start:end - 1, "torque"] -= envelope * torque_scale * 0.45 * intensity_scale
    frame.loc[start:end - 1, "motor_speed"] += envelope * speed_scale * 0.55 * intensity_scale
    for column, weight in (("stator_yoke", 0.75), ("stator_tooth", 0.95), ("stator_winding", 1.15)):
        if column not in frame.columns:
            continue
        column_scale = ensure_numeric_scale(frame[column])
        frame.loc[start:end - 1, column] += ramp * column_scale * weight * intensity_scale
    return ["torque", "motor_speed", "stator_yoke", "stator_tooth", "stator_winding"]


def inject_fault(frame, fault_type, start, intensity_scale):
    duration = resolve_duration(len(frame), fault_type, intensity_scale)
    end = min(len(frame), start + duration)
    if end - start < 8:
        return None
    if fault_type == "load_increase":
        target_columns = apply_load_increase(frame, start, end, intensity_scale)
    elif fault_type == "thermal_drift":
        target_columns = apply_thermal_drift(frame, start, end, intensity_scale)
    elif fault_type == "coupling_mismatch":
        target_columns = apply_coupling_mismatch(frame, start, end, intensity_scale)
    else:
        raise ValueError("Unsupported fault type: {}".format(fault_type))
    return end, target_columns


def main():
    args = parse_args()
    df = pandas.read_csv(args.input_csv, low_memory=False)
    if args.profile_column not in df.columns:
        raise ValueError("Profile column not found: {}".format(args.profile_column))
    for column in ("torque", "motor_speed"):
        if column not in df.columns:
            raise ValueError("Required column not found: {}".format(column))
    if not any(column in df.columns for column in THERMAL_COLUMNS):
        raise ValueError("At least one thermal proxy column is required: {}".format(", ".join(THERMAL_COLUMNS)))

    target_profiles = parse_int_list(args.target_profiles)
    fault_types = parse_str_list(args.fault_types)
    if not fault_types:
        raise ValueError("At least one fault type must be configured.")
    segments_per_profile = args.segments_per_profile if args.segments_per_profile > 0 else len(fault_types)

    rng = numpy.random.default_rng(args.seed)
    df = df.copy()
    df[args.label_column] = 0
    df[args.fault_type_column] = ""
    df[args.fault_id_column] = 0

    summary_rows = []
    profile_summaries = []
    fault_id = 1
    intensity_levels = (0.85, 1.0, 1.2)

    for profile_idx, profile_id in enumerate(target_profiles):
        mask = df[args.profile_column] == profile_id
        if not numpy.any(mask):
            continue
        original_indices = df.index[mask].to_numpy()
        frame = df.loc[mask].copy().reset_index(drop=True)
        if len(frame) < 512:
            profile_summaries.append(
                {
                    "profile_id": int(profile_id),
                    "requested_segments": int(segments_per_profile),
                    "actual_segments_per_profile": 0,
                    "skipped_segments": int(segments_per_profile),
                    "notes": ["Skipped profile because length {} is smaller than 512.".format(len(frame))],
                }
            )
            continue
        segment_specs = []
        for segment_idx in range(segments_per_profile):
            fault_type = fault_types[segment_idx % len(fault_types)]
            intensity_scale = intensity_levels[(profile_idx + segment_idx) % len(intensity_levels)]
            segment_specs.append(
                {
                    "fault_type": fault_type,
                    "intensity_scale": float(intensity_scale),
                    "duration": resolve_duration(len(frame), fault_type, intensity_scale),
                }
            )
        selected_segments, segment_plan = select_segments(
            len(frame),
            segments_per_profile,
            segment_specs,
            rng,
            min_gap=args.min_gap,
        )
        profile_summaries.append(
            {
                "profile_id": int(profile_id),
                "requested_segments": int(segments_per_profile),
                "actual_segments_per_profile": int(segment_plan["actual_segments"]),
                "skipped_segments": int(segment_plan["skipped_segments"]),
                "notes": list(segment_plan["notes"]),
            }
        )
        for segment_idx, segment in enumerate(selected_segments):
            fault_type = segment["fault_type"]
            intensity_scale = float(segment["intensity_scale"])
            start = int(segment["start"])
            injected = inject_fault(frame, fault_type, start, intensity_scale)
            if injected is None:
                profile_summaries[-1]["actual_segments_per_profile"] -= 1
                profile_summaries[-1]["skipped_segments"] += 1
                profile_summaries[-1]["notes"].append(
                    "Skipped {} segment {} after placement because the effective injected duration was too short.".format(
                        fault_type,
                        segment_idx,
                    )
                )
                continue
            end, target_columns = injected
            frame.loc[start:end - 1, args.label_column] = 1
            frame.loc[start:end - 1, args.fault_type_column] = fault_type
            frame.loc[start:end - 1, args.fault_id_column] = fault_id
            summary_rows.append(
                {
                    "fault_id": fault_id,
                    "profile_id": int(profile_id),
                    "fault_type": fault_type,
                    "start_index_in_profile": int(start),
                    "end_index_in_profile": int(end - 1),
                    "duration": int(end - start),
                    "intensity_scale": float(intensity_scale),
                    "target_columns": ",".join(target_columns),
                }
            )
            fault_id += 1
        df.loc[original_indices, frame.columns] = frame.values

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    df.to_csv(args.output_csv, index=False)

    stem, _ = os.path.splitext(args.output_csv)
    summary_csv = stem + "_injection_summary.csv"
    summary_json = stem + "_injection_summary.json"
    pandas.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    with open(summary_json, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "input_csv": args.input_csv,
                "output_csv": args.output_csv,
                "label_column": args.label_column,
                "fault_type_column": args.fault_type_column,
                "fault_id_column": args.fault_id_column,
                "target_profiles": target_profiles,
                "fault_types": fault_types,
                "segments_per_profile": segments_per_profile,
                "min_gap": args.min_gap,
                "fault_count": len(summary_rows),
                "actual_segments_per_profile": profile_summaries,
                "skipped_segments": int(sum(item["skipped_segments"] for item in profile_summaries)),
                "rows": summary_rows,
            },
            fh,
            indent=2,
        )
    print(json.dumps({"output_csv": args.output_csv, "summary_csv": summary_csv, "summary_json": summary_json}, indent=2))


if __name__ == "__main__":
    main()
