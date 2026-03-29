import math
import os

import numpy
import pandas

from scalers import MinMaxScaler
from scalers import StandardScaler
import utilities


class PMSMData:
    DEFAULT_FEATURE_CANDIDATES = (
        "torque",
        "motor_speed",
        "stator_yoke",
        "stator_tooth",
        "stator_winding",
        "pm",
        "coolant",
        "ambient",
        "u_d",
        "u_q",
        "i_d",
        "i_q",
    )
    DEFAULT_CONDITION_CANDIDATES = (
        "torque",
        "motor_speed",
    )
    THERMAL_FEATURE_CANDIDATES = (
        "stator_yoke",
        "stator_tooth",
        "stator_winding",
        "pm",
        "coolant",
        "ambient",
    )

    def __init__(
        self,
        csv_path="../data/PMSM/pmsm.csv",
        window_length=256,
        window_stride=8,
        error_window_length=128,
        input_columns=None,
        condition_columns=None,
        condition_stats=("mean", "std"),
        scale_method="StandardScaler",
        training_split=0.7,
        group_column="profile_id",
        time_column=None,
        label_column=None,
        training_profiles=None,
        test_profiles=None,
        random_seed=42,
        max_train_windows=None,
        return_test_windows=False,
        array_dtype="float32",
    ):
        self.csv_path = csv_path
        if not os.path.isabs(self.csv_path):
            base_dir = os.path.abspath(os.path.dirname(__file__))
            self.csv_path = os.path.abspath(os.path.join(base_dir, self.csv_path))
        self.window_length = window_length
        self.window_stride = window_stride
        self.error_window_length = error_window_length
        self.input_columns = input_columns
        self.condition_columns = condition_columns
        self.condition_stats = tuple(condition_stats or ("mean",))
        self.scale_method = scale_method
        self.training_split = training_split
        self.group_column = group_column
        self.time_column = time_column
        self.label_column = label_column
        self.training_profiles = training_profiles
        self.test_profiles = test_profiles
        self.random_seed = int(random_seed)
        self.max_train_windows = max_train_windows
        self.return_test_windows = return_test_windows
        self.array_dtype = array_dtype

    def inspect(self):
        df = pandas.read_csv(self.csv_path, low_memory=False)
        input_columns = self._select_input_columns(df)
        condition_columns = self._select_condition_columns(df, input_columns=input_columns)
        profile_counts = {}
        if self.group_column in df.columns:
            profile_counts = df[self.group_column].value_counts().sort_index().to_dict()
        return {
            "csv_path": self.csv_path,
            "rows": int(df.shape[0]),
            "columns": list(df.columns),
            "missing_values": df.isna().sum().to_dict(),
            "input_columns": input_columns,
            "condition_columns": condition_columns,
            "condition_stats": list(self.condition_stats),
            "group_column": self.group_column if self.group_column in df.columns else None,
            "profile_counts": profile_counts,
            "label_column": self.label_column if self.label_column in df.columns else None,
        }

    def build_data(self, verbose=0):
        df = self._load_dataframe(verbose=verbose)
        input_columns = self._select_input_columns(df)
        condition_columns = self._select_condition_columns(df, input_columns=input_columns)

        train_df, test_df, train_groups, test_groups = self._split_dataframe(df)
        if len(test_df) == 0:
            raise ValueError("No PMSM samples available for evaluation after train/test split.")

        scaler = self._build_scaler()
        scaler.fit(train_df[input_columns])
        train_condition_features = self._build_condition_feature_frame(train_df, condition_columns)
        test_condition_features = self._build_condition_feature_frame(test_df, condition_columns)
        condition_scaler = None
        if len(condition_columns) > 0 and len(train_condition_features.columns) > 0:
            condition_scaler = self._build_scaler()
            condition_scaler.fit(train_condition_features)

        train_scaled = train_df.copy()
        test_scaled = test_df.copy()
        train_scaled[input_columns] = scaler.transform(train_df[input_columns])
        test_scaled[input_columns] = scaler.transform(test_df[input_columns])
        if condition_scaler is not None:
            train_condition_features = pandas.DataFrame(
                condition_scaler.transform(train_condition_features),
                columns=train_condition_features.columns,
                index=train_condition_features.index,
            )
            test_condition_features = pandas.DataFrame(
                condition_scaler.transform(test_condition_features),
                columns=test_condition_features.columns,
                index=test_condition_features.index,
            )
        if self.group_column in train_df.columns:
            train_condition_features[self.group_column] = train_df[self.group_column].values
            test_condition_features[self.group_column] = test_df[self.group_column].values

        train_X = self._build_windows(train_scaled, input_columns, max_windows=self.max_train_windows)
        train_Y = train_X.copy()
        train_condition = self._build_window_condition(
            train_df,
            train_condition_features,
            max_windows=self.max_train_windows,
        )
        train_sequences = self._build_train_sequences(
            train_scaled,
            train_condition_features,
            input_columns,
            condition_columns,
            train_groups,
            max_windows=self.max_train_windows,
        )
        test_window_count = self._count_windows(test_scaled)
        if self.return_test_windows:
            test_X = self._build_windows(test_scaled, input_columns)
            test_Y = test_X.copy()
        else:
            empty_shape = (0, self.window_length, len(input_columns))
            test_X = numpy.empty(empty_shape, dtype=self.array_dtype)
            test_Y = numpy.empty(empty_shape, dtype=self.array_dtype)

        eval_sequences = self._build_eval_sequences(
            test_scaled,
            test_condition_features,
            input_columns,
            condition_columns,
            test_groups,
        )
        first_eval = eval_sequences[0]

        if verbose > 0:
            print("Selected input columns:", input_columns)
            print("Training groups:", train_groups)
            print("Test groups:", test_groups)
            print("train_X.shape:", train_X.shape)
            if self.return_test_windows:
                print("test_X.shape:", test_X.shape)
            else:
                print("test_window_count:", test_window_count)

        return {
            "train_X": train_X,
            "train_Y": train_Y,
            "train_condition": train_condition,
            "train_sequences": train_sequences,
            "condition_columns": self._expand_condition_feature_names(condition_columns),
            "test_X": test_X,
            "test_Y": test_Y,
            "scaled_series": first_eval["scaled_series"],
            "series": first_eval["series"],
            "is_anomaly": first_eval["is_anomaly"],
            "is_ignoreable": first_eval["is_ignoreable"],
            "input_columns": input_columns,
            "train_groups": train_groups,
            "test_groups": test_groups,
            "test_window_count": test_window_count,
            "eval_sequences": eval_sequences,
            "inspection": self.inspect(),
        }

    def _load_dataframe(self, verbose=0):
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                "PMSM CSV not found at {}. Put pmsm.csv under data/PMSM/ first.".format(self.csv_path)
            )

        df = pandas.read_csv(self.csv_path, low_memory=False)
        if self.time_column is not None and self.time_column in df.columns:
            sort_columns = [self.time_column]
            if self.group_column in df.columns:
                sort_columns = [self.group_column, self.time_column]
            df = df.sort_values(sort_columns).reset_index(drop=True)

        input_columns = self._select_input_columns(df)
        condition_columns = self._select_condition_columns(df, input_columns=input_columns)
        numeric_columns = list(
            dict.fromkeys(input_columns + self._resolve_condition_source_columns(df, condition_columns) + self._existing_optional_columns(df))
        )
        for column in numeric_columns:
            df[column] = pandas.to_numeric(df[column], errors="coerce")

        if self.label_column is not None and self.label_column in df.columns:
            df[self.label_column] = pandas.to_numeric(df[self.label_column], errors="coerce").fillna(0)

        if self.group_column in df.columns:
            df[numeric_columns] = (
                df.groupby(self.group_column, group_keys=False)[numeric_columns]
                .apply(lambda frame: frame.ffill().bfill())
            )
        else:
            df[numeric_columns] = df[numeric_columns].ffill().bfill()
        df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())

        if verbose > 1:
            print(df[input_columns].describe().T)

        return df

    def _build_scaler(self):
        if self.scale_method == "MinMaxScaler":
            return MinMaxScaler()
        return StandardScaler()

    def _select_input_columns(self, df):
        if self.input_columns is not None:
            missing = [col for col in self.input_columns if col not in df.columns]
            if len(missing) > 0:
                raise ValueError("Configured input columns not found in CSV: {}".format(missing))
            return list(self.input_columns)

        selected = [col for col in self.DEFAULT_FEATURE_CANDIDATES if col in df.columns]
        if len(selected) > 0:
            return selected

        excluded = {self.group_column, self.time_column, self.label_column}
        numeric_columns = [
            col
            for col in df.columns
            if col not in excluded and pandas.api.types.is_numeric_dtype(df[col])
        ]
        if len(numeric_columns) == 0:
            raise ValueError("No numeric feature columns found in PMSM CSV.")
        return numeric_columns

    def _existing_optional_columns(self, df):
        columns = []
        if self.label_column is not None and self.label_column in df.columns:
            columns.append(self.label_column)
        return columns

    def _select_condition_columns(self, df, input_columns=None):
        if self.condition_columns is not None:
            allowed_virtual_columns = {"thermal_state", "load_ratio"}
            missing = [
                col
                for col in self.condition_columns
                if col not in df.columns and col not in allowed_virtual_columns
            ]
            if len(missing) > 0:
                raise ValueError("Configured condition columns not found in CSV: {}".format(missing))
            return list(self.condition_columns)

        selected = [col for col in self.DEFAULT_CONDITION_CANDIDATES if col in df.columns]
        thermal_columns = [col for col in self.THERMAL_FEATURE_CANDIDATES if col in df.columns]
        if len(thermal_columns) > 0:
            selected.append("thermal_state")
        if len(selected) > 0:
            return list(dict.fromkeys(selected))

        return list(input_columns or self._select_input_columns(df))

    def _expand_condition_feature_names(self, condition_columns):
        feature_names = []
        for column in condition_columns:
            for stat_name in self.condition_stats:
                feature_names.append("{}__{}".format(column, stat_name))
        return feature_names

    def _resolve_condition_source_columns(self, df, condition_columns):
        source_columns = []
        for column in condition_columns:
            if column == "thermal_state":
                source_columns.extend([col for col in self.THERMAL_FEATURE_CANDIDATES if col in df.columns])
            elif column == "load_ratio":
                for source in ("torque", "motor_speed"):
                    if source in df.columns:
                        source_columns.append(source)
            elif column in df.columns:
                source_columns.append(column)
        return list(dict.fromkeys(source_columns))

    def _build_condition_feature_frame(self, frame, condition_columns):
        if len(condition_columns) == 0:
            return pandas.DataFrame(index=frame.index)

        features = {}
        for column in condition_columns:
            if column == "thermal_state":
                thermal_columns = [col for col in self.THERMAL_FEATURE_CANDIDATES if col in frame.columns]
                if len(thermal_columns) == 0:
                    continue
                thermal_values = frame[thermal_columns].apply(pandas.to_numeric, errors="coerce")
                features[column] = thermal_values.mean(axis=1)
            elif column == "load_ratio":
                if "torque" not in frame.columns or "motor_speed" not in frame.columns:
                    continue
                torque = pandas.to_numeric(frame["torque"], errors="coerce")
                speed = pandas.to_numeric(frame["motor_speed"], errors="coerce")
                denominator = speed.abs().clip(lower=1e-6)
                features[column] = torque / denominator
            else:
                if column not in frame.columns:
                    continue
                features[column] = pandas.to_numeric(frame[column], errors="coerce")

        if len(features) == 0:
            return pandas.DataFrame(index=frame.index)
        return pandas.DataFrame(features, index=frame.index)

    def _split_dataframe(self, df):
        if self.group_column in df.columns:
            unique_groups = list(df[self.group_column].dropna().unique())
            if self.training_profiles is not None:
                train_groups = list(self.training_profiles)
                test_groups = [g for g in unique_groups if g not in train_groups]
            elif self.test_profiles is not None:
                test_groups = list(self.test_profiles)
                train_groups = [g for g in unique_groups if g not in test_groups]
            else:
                rng = numpy.random.default_rng(self.random_seed)
                shuffled_groups = list(rng.permutation(unique_groups))
                split_idx = max(1, min(len(unique_groups) - 1, math.ceil(len(unique_groups) * self.training_split)))
                train_groups = shuffled_groups[:split_idx]
                test_groups = shuffled_groups[split_idx:]
                if len(test_groups) == 0:
                    test_groups = [train_groups[-1]]
                    train_groups = train_groups[:-1]
            overlap = set(train_groups) & set(test_groups)
            if overlap:
                raise ValueError("Profiles cannot appear in both train and test splits: {}".format(sorted(overlap)))
            train_df = df[df[self.group_column].isin(train_groups)].reset_index(drop=True)
            test_df = df[df[self.group_column].isin(test_groups)].reset_index(drop=True)
            return train_df, test_df, train_groups, test_groups

        split_idx = max(self.window_length, int(len(df) * self.training_split))
        split_idx = min(split_idx, len(df) - self.window_length)
        train_df = df.iloc[:split_idx].reset_index(drop=True)
        test_df = df.iloc[split_idx:].reset_index(drop=True)
        return train_df, test_df, ["train"], ["test"]

    def _count_windows(self, df):
        total = 0
        if self.group_column in df.columns:
            for _, frame in df.groupby(self.group_column):
                frame = frame.reset_index(drop=True)
                if len(frame) < self.window_length:
                    continue
                total += (len(frame) - self.window_length) // self.window_stride + 1
            return total

        if len(df) < self.window_length:
            return 0
        return (len(df) - self.window_length) // self.window_stride + 1

    def _build_windows(self, df, input_columns, max_windows=None):
        if self.group_column in df.columns:
            window_list = []
            for _, frame in df.groupby(self.group_column):
                frame = frame.reset_index(drop=True)
                if len(frame) < self.window_length:
                    continue
                windows = utilities.slide_window(frame[input_columns], self.window_length, verbose=0)
                sampled = windows[:: self.window_stride].astype(self.array_dtype, copy=False)
                if max_windows is not None:
                    remaining = max_windows - sum(chunk.shape[0] for chunk in window_list)
                    if remaining <= 0:
                        break
                    sampled = sampled[:remaining]
                if sampled.shape[0] > 0:
                    window_list.append(sampled)
            if len(window_list) == 0:
                raise ValueError("No PMSM windows were created. Reduce window_length or check your CSV.")
            return numpy.concatenate(window_list, axis=0).astype(self.array_dtype, copy=False)

        windows = utilities.slide_window(df[input_columns], self.window_length, verbose=0)
        sampled = windows[:: self.window_stride].astype(self.array_dtype, copy=False)
        if max_windows is not None:
            sampled = sampled[:max_windows]
        return sampled

    def _build_eval_sequences(self, scaled_df, condition_feature_df, input_columns, condition_columns, test_groups):
        eval_sequences = []
        if self.group_column in scaled_df.columns:
            grouped = scaled_df.groupby(self.group_column)
        else:
            grouped = [("test", scaled_df)]

        for group_value, frame in grouped:
            frame = frame.reset_index(drop=True)
            if len(frame) < self.error_window_length:
                continue
            full_labels = self._extract_labels(frame)
            feature_columns = [col for col in condition_feature_df.columns if col != self.group_column]
            if self.group_column in condition_feature_df.columns:
                condition_frame = (
                    condition_feature_df[condition_feature_df[self.group_column] == group_value][feature_columns]
                    .reset_index(drop=True)
                )
            else:
                condition_frame = condition_feature_df[feature_columns].reset_index(drop=True)
            windows = self._build_sequence_windows(frame, condition_frame, input_columns, condition_columns)
            if windows["values"].shape[0] == 0:
                continue
            score_positions = windows["starts"] + self.window_length - 1
            if score_positions.shape[0] >= self.error_window_length:
                score_positions = score_positions[self.error_window_length - 1 :]
            else:
                score_positions = numpy.empty((0,), dtype=int)
            eval_sequences.append(
                {
                    "profile_id": group_value,
                    "series": frame[input_columns].copy(),
                    "scaled_series": frame[input_columns].copy(),
                    "score_series": frame[input_columns].iloc[score_positions].reset_index(drop=True),
                    "score_positions": score_positions,
                    "window_values": windows["values"],
                    "window_conditions": windows["conditions"],
                    "window_starts": windows["starts"],
                    "is_anomaly": full_labels[score_positions],
                    "is_ignoreable": numpy.zeros(len(score_positions)),
                }
            )

        if len(eval_sequences) == 0:
            raise ValueError("No PMSM evaluation sequences are long enough for error_window_length.")
        return eval_sequences

    def _build_train_sequences(self, scaled_df, condition_feature_df, input_columns, condition_columns, train_groups, max_windows=None):
        train_sequences = []
        remaining = max_windows
        if self.group_column in scaled_df.columns:
            grouped = scaled_df.groupby(self.group_column)
        else:
            grouped = [("train", scaled_df)]

        for group_value, frame in grouped:
            if remaining is not None and remaining <= 0:
                break
            frame = frame.reset_index(drop=True)
            feature_columns = [col for col in condition_feature_df.columns if col != self.group_column]
            if self.group_column in condition_feature_df.columns:
                condition_frame = (
                    condition_feature_df[condition_feature_df[self.group_column] == group_value][feature_columns]
                    .reset_index(drop=True)
                )
            else:
                condition_frame = condition_feature_df[feature_columns].reset_index(drop=True)
            windows = self._build_sequence_windows(frame, condition_frame, input_columns, condition_columns)
            if windows["values"].shape[0] == 0:
                continue
            if remaining is not None and windows["values"].shape[0] > remaining:
                windows = {
                    "values": windows["values"][:remaining],
                    "conditions": windows["conditions"][:remaining],
                    "starts": windows["starts"][:remaining],
                }
            train_sequences.append(
                {
                    "profile_id": group_value,
                    "series": frame[input_columns].copy(),
                    "scaled_series": frame[input_columns].copy(),
                    "window_values": windows["values"],
                    "window_conditions": windows["conditions"],
                    "window_starts": windows["starts"],
                }
            )
            if remaining is not None:
                remaining -= windows["values"].shape[0]
        return train_sequences

    def _extract_labels(self, frame):
        if self.label_column is not None and self.label_column in frame.columns:
            return (frame[self.label_column].values > 0).astype(int)
        return numpy.zeros(len(frame), dtype=int)

    def _build_window_condition(self, df, condition_feature_df, max_windows=None):
        condition_columns = [col for col in condition_feature_df.columns if col != self.group_column]
        if len(condition_columns) == 0:
            return numpy.empty((0, 0), dtype=self.array_dtype)

        if self.group_column in df.columns and self.group_column in condition_feature_df.columns:
            chunks = []
            for group_value, _ in df.groupby(self.group_column):
                condition_frame = (
                    condition_feature_df[condition_feature_df[self.group_column] == group_value][condition_columns]
                    .reset_index(drop=True)
                )
                built = self._build_condition_windows_from_frame(condition_frame)
                if max_windows is not None:
                    remaining = max_windows - sum(chunk.shape[0] for chunk in chunks)
                    if remaining <= 0:
                        break
                    built = built[:remaining]
                if built.shape[0] > 0:
                    chunks.append(built)
            if len(chunks) == 0:
                return numpy.empty((0, len(self._expand_condition_feature_names(condition_columns))), dtype=self.array_dtype)
            return numpy.concatenate(chunks, axis=0).astype(self.array_dtype, copy=False)

        built = self._build_condition_windows_from_frame(condition_feature_df[condition_columns])
        if max_windows is not None:
            built = built[:max_windows]
        return built.astype(self.array_dtype, copy=False)

    def _build_condition_windows_from_frame(self, condition_frame):
        condition_columns = list(condition_frame.columns)
        if len(condition_columns) == 0:
            return numpy.empty((0, 0), dtype=self.array_dtype)
        if len(condition_frame) < self.window_length:
            return numpy.empty((0, len(self._expand_condition_feature_names(condition_columns))), dtype=self.array_dtype)

        raw_windows = utilities.slide_window(condition_frame[condition_columns], self.window_length, verbose=0)
        sampled = raw_windows[:: self.window_stride].astype(self.array_dtype, copy=False)
        if sampled.shape[0] == 0:
            return numpy.empty((0, len(self._expand_condition_feature_names(condition_columns))), dtype=self.array_dtype)

        parts = []
        for stat_name in self.condition_stats:
            if stat_name == "mean":
                parts.append(numpy.mean(sampled, axis=1))
            elif stat_name == "std":
                parts.append(numpy.std(sampled, axis=1))
            elif stat_name == "min":
                parts.append(numpy.min(sampled, axis=1))
            elif stat_name == "max":
                parts.append(numpy.max(sampled, axis=1))
            elif stat_name == "last":
                parts.append(sampled[:, -1, :])
            else:
                raise ValueError("Unsupported condition statistic: {}".format(stat_name))

        return numpy.concatenate(parts, axis=1).astype(self.array_dtype, copy=False)

    def _build_sequence_windows(self, frame, condition_frame, input_columns, condition_columns):
        if len(frame) < self.window_length:
            empty_values = numpy.empty((0, self.window_length, len(input_columns)), dtype=self.array_dtype)
            empty_conditions = numpy.empty(
                (0, len(self._expand_condition_feature_names(condition_columns))),
                dtype=self.array_dtype,
            )
            return {"values": empty_values, "conditions": empty_conditions, "starts": numpy.empty((0,), dtype=int)}

        raw_windows = utilities.slide_window(frame[input_columns], self.window_length, verbose=0)
        sampled = raw_windows[:: self.window_stride].astype(self.array_dtype, copy=False)
        starts = numpy.arange(0, raw_windows.shape[0], self.window_stride, dtype=int)[: sampled.shape[0]]
        return {
            "values": sampled,
            "conditions": self._build_condition_windows_from_frame(condition_frame),
            "starts": starts,
        }
