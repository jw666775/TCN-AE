PMSM_BASELINE_V1 = {
    "input_columns": [
        "torque",
        "motor_speed",
        "stator_yoke",
        "stator_tooth",
        "stator_winding",
    ],
    "train_groups": [
        17, 5, 12, 32, 21, 2, 4, 7, 19, 3, 9, 23, 27, 26, 11, 6, 10,
        13, 31, 18, 30, 29, 8, 24, 20, 15, 14, 16, 36, 74, 75, 41, 68,
        50, 53, 49, 81, 80, 59, 54, 57, 70, 51, 55, 45, 69, 61, 76, 56,
    ],
    "test_groups": [
        64, 72, 73, 62, 65, 63, 43, 47, 66, 42, 48, 67, 44, 79, 52, 60,
        46, 58, 78, 71,
    ],
    "window_length": 128,
    "window_stride": 16,
    "error_window_length": 64,
    "batch_size": 8,
    "epochs": 35,
    "max_train_windows": 4000,
    "kernel_size": 5,
    "latent_sample_rate": 16,
    "validation_split": 0.05,
    "covariance_reg": 1e-6,
    "score_smoothing_window": 50,
    "representative_profiles": [42, 65, 79],
}


PMSM_KERNEL_SWEEP = [5, 7, 9]
PMSM_LATENT_SWEEP = [8, 16, 32]
