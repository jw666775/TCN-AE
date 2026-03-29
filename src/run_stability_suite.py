import json
import os
import subprocess
import sys

from experiment_configs import PMSM_BASELINE_V1
from experiment_configs import PMSM_KERNEL_SWEEP
from experiment_configs import PMSM_LATENT_SWEEP


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN_EXPERIMENT = os.path.join(PROJECT_ROOT, "src", "run_experiment.py")
DEFAULT_CSV = os.path.join(PROJECT_ROOT, "data", "PMSM", "pmsm.csv")


def build_base_command():
    return [
        sys.executable,
        RUN_EXPERIMENT,
        "--dataset",
        "pmsm",
        "--preset",
        "pmsm-baseline-v1",
        "--pmsm-csv",
        DEFAULT_CSV,
        "--representative-profiles",
        ",".join(str(p) for p in PMSM_BASELINE_V1["representative_profiles"]),
    ]


def run_command(command):
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def run_suite():
    results = {"kernel_sweep": [], "latent_sweep": []}

    for kernel_size in PMSM_KERNEL_SWEEP:
        experiment_name = "kernel_{}".format(kernel_size)
        command = build_base_command() + [
            "--experiment-name",
            experiment_name,
            "--kernel-size",
            str(kernel_size),
        ]
        run_command(command)
        results["kernel_sweep"].append(experiment_name)

    baseline_kernel = PMSM_BASELINE_V1["kernel_size"]
    for latent_sample_rate in PMSM_LATENT_SWEEP:
        experiment_name = "latent_{}".format(latent_sample_rate)
        command = build_base_command() + [
            "--experiment-name",
            experiment_name,
            "--kernel-size",
            str(baseline_kernel),
            "--latent-sample-rate",
            str(latent_sample_rate),
        ]
        run_command(command)
        results["latent_sweep"].append(experiment_name)

    output_path = os.path.join(PROJECT_ROOT, "outputs", "pmsm", "stability_suite.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    run_suite()
