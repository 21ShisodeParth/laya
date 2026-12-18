#!/usr/bin/env python3
"""Check that a single-repeat K-state result ZIP contains reproducible raw data."""

import argparse
import csv
import json
import sys
import zipfile


REQUIRED_FILES = {
    "metadata.json",
    "runtime_metadata.json",
    "pip_freeze.txt",
    "experiment_config.json",
    "benchmark_sample_ids.json",
    "benchmark_predictions.csv",
    "benchmark_summary.csv",
    "benchmark_per_question.csv",
    "benchmark_state_lengths.csv",
    "benchmark_latency.csv",
    "benchmark_latency_samples.csv",
    "benchmark_gpu_utilization_samples.csv",
}
REQUIRED_COLUMNS = {
    "benchmark_predictions.csv": {
        "benchmark", "repeat_id", "document_id", "question_id", "gold_label",
        "prediction_label", "probabilities_json", "k_mode", "k",
    },
    "benchmark_latency_samples.csv": {
        "benchmark", "repeat_id", "document_id", "k_mode", "elapsed_ms",
    },
    "benchmark_gpu_utilization_samples.csv": {
        "benchmark", "k_mode", "gpu_utilization_pct", "gpu_memory_used_gib",
    },
}


def validate(path):
    with zipfile.ZipFile(path) as archive:
        names = {name.rsplit("/", 1)[-1] for name in archive.namelist()}
        missing = sorted(REQUIRED_FILES - names)
        if missing:
            raise ValueError("ZIP is missing required files: " + ", ".join(missing))

        metadata = json.loads(archive.read(_member(archive, "metadata.json")))
        runtime = json.loads(archive.read(_member(archive, "runtime_metadata.json")))
        experiment_config = json.loads(
            archive.read(_member(archive, "experiment_config.json"))
        )
        for field in ("repeat_id", "sample_seed", "model_id", "laya_commit", "wandb_run_url"):
            if not metadata.get(field):
                raise ValueError("metadata.json is missing " + field)
        if not runtime.get("python") or not runtime.get("packages"):
            raise ValueError("runtime_metadata.json must include Python and package versions")
        if not archive.read(_member(archive, "pip_freeze.txt")).strip():
            raise ValueError("pip_freeze.txt is empty")
        if not experiment_config.get("model_id") or not experiment_config.get("conditions"):
            raise ValueError("experiment_config.json is missing model or K conditions")

        for filename, required in REQUIRED_COLUMNS.items():
            with archive.open(_member(archive, filename)) as stream:
                columns = set(next(csv.reader(line.decode("utf-8") for line in stream)))
            absent = sorted(required - columns)
            if absent:
                raise ValueError(filename + " is missing columns: " + ", ".join(absent))

        gpu_name = runtime.get("gpu")
        print("Result bundle is complete")
        print("Repeat / seed:", metadata["repeat_id"], "/", metadata["sample_seed"])
        print("GPU:", gpu_name or metadata.get("gpu", "not recorded"))
        print("W&B run:", metadata["wandb_run_url"])


def _member(archive, basename):
    matches = [name for name in archive.namelist() if name.rsplit("/", 1)[-1] == basename]
    if len(matches) != 1:
        raise ValueError("Expected one " + basename + " in the ZIP")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_zip", help="ZIP downloaded from the benchmark notebook")
    args = parser.parse_args()
    try:
        validate(args.results_zip)
    except (OSError, zipfile.BadZipFile, KeyError, ValueError, json.JSONDecodeError) as exc:
        print("Invalid result bundle:", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
