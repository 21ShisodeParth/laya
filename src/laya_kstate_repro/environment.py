"""Capture exact runtime versions as part of each benchmark result bundle."""
import importlib.metadata
import platform
import subprocess
import sys

PACKAGES = (
    "torch", "transformers", "safetensors", "huggingface-hub", "numpy",
    "pandas", "scikit-learn", "matplotlib", "wandb", "nvidia-ml-py",
)


def runtime_metadata(torch, agent, repo_dir, model_id):
    """Return machine-readable software, device, model, and source provenance."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    model_config = getattr(agent.model, "config", None)
    encoder_config = getattr(getattr(agent.model, "encoder", None), "config", None)
    model_revision = (
        getattr(model_config, "_commit_hash", None)
        or getattr(encoder_config, "_commit_hash", None)
        or getattr(agent.tok, "init_kwargs", {}).get("_commit_hash")
        or getattr(agent, "revision", None)
    )
    result = {
        "python": platform.python_version(),
        "packages": versions,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "model_id": model_id,
        "model_revision": model_revision,
        "precision": str(getattr(agent, "dtype", None)),
        "backend": getattr(getattr(agent, "_backend", None), "name", "eager"),
        "attention_implementation": getattr(encoder_config, "_attn_implementation", None),
        "laya_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
        ).strip(),
    }
    return result


def pip_freeze():
    """Return the complete installed Python package set for archival."""
    return subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
