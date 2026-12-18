#!/usr/bin/env python3
"""Write a pinned requirements lock from a benchmark result ZIP's pip freeze."""

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path


_PACKAGE_PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^=]+)$")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_zip", help="ZIP downloaded from the benchmark notebook")
    parser.add_argument("--output", default="requirements.txt")
    args = parser.parse_args()

    try:
        with zipfile.ZipFile(args.results_zip) as archive:
            matches = [
                name for name in archive.namelist()
                if name.rsplit("/", 1)[-1] == "runtime_metadata.json"
            ]
            freezes = [
                name for name in archive.namelist()
                if name.rsplit("/", 1)[-1] == "pip_freeze.txt"
            ]
            if len(matches) != 1 or len(freezes) != 1:
                raise ValueError("expected one runtime_metadata.json and pip_freeze.txt")
            runtime = json.loads(archive.read(matches[0]))
            freeze_text = archive.read(freezes[0]).decode("utf-8")

        # Remove local/editable installs such as `-e /content/laya`; the repository
        # itself is checked out by the notebook, and that absolute path is not portable.
        pins = {}
        for raw_line in freeze_text.splitlines():
            line = raw_line.strip()
            match = _PACKAGE_PIN.match(line)
            if match:
                pins[match.group(1).lower().replace("_", "-")] = line
        if not pins:
            raise ValueError("pip_freeze.txt contains no exact package pins")
        required = {
            "torch", "transformers", "numpy", "pandas", "scikit-learn",
            "matplotlib", "wandb", "nvidia-ml-py", "safetensors", "huggingface-hub",
        }
        missing = sorted(required - pins.keys())
        if missing:
            raise ValueError("pip_freeze.txt is missing expected pins: " + ", ".join(missing))

        lines = [
            "# Full package lock captured by the reproducibility notebook.",
            "# Hardware/runtime: Python {} | CUDA {} | GPU {}".format(
                runtime.get("python", "unknown"),
                runtime.get("cuda", "unknown"),
                runtime.get("gpu", "unknown"),
            ),
            "# Local editable installs are omitted; install this repository separately.",
            *sorted(pins.values(), key=str.lower),
        ]
        Path(args.output).write_text("\n".join(lines) + "\n")
        print("Wrote", args.output, "with", len(pins), "exact package pins")
    except (OSError, UnicodeDecodeError, zipfile.BadZipFile, KeyError, ValueError,
            json.JSONDecodeError) as exc:
        print("Could not create requirements lock:", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
