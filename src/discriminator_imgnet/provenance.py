"""Identify the installed project and refuse mixed source revisions."""
from importlib.metadata import distributions
from pathlib import Path
import subprocess
import sys

import torch

from .common import sha256

PROJECT_URL = "https://github.com/ViktorLush/discriminator-imgnet.git"
UVIT_URL = "https://github.com/baofff/U-ViT.git"


def project_root():
    return Path(__file__).resolve().parents[2]


def project_provenance(root=None, require_clean=True):
    root = Path(root or project_root()).resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    origin = git("remote", "get-url", "origin")
    if origin.removesuffix(".git") != PROJECT_URL.removesuffix(".git"):
        raise ValueError(f"Unexpected project origin: {origin}")
    status = git("status", "--porcelain", "--untracked-files=all")
    if require_clean and status:
        raise ValueError("Project working tree is modified; use a clean, committed revision")
    expected = root / "src/discriminator_imgnet"
    import discriminator_imgnet
    if Path(discriminator_imgnet.__file__).resolve().parent != expected:
        raise ValueError("Imported package is not from the selected project checkout; restart kernel")
    for name, module in list(sys.modules.items()):
        if name.startswith("discriminator_imgnet.") and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(expected):
                raise ValueError(f"Mixed project module location: {name}")
    return {"url": PROJECT_URL, "commit": git("rev-parse", "HEAD"),
            "working_tree_status": status, "clean": not bool(status)}


def experiment_provenance(config, header, environment):
    from .inputs import experiment_configuration
    manifests = Path(config["manifests_dir"])
    return {"project": config["project"], "uvit": header["uvit"],
            "dataset_manifest_sha256": {name: sha256(manifests / name) for name in
                ("real_train_manifest.jsonl", "real_val_manifest.jsonl", "class_mapping.json", "dataset_metadata.json")},
            "fake_dataset_metadata": header, "resolved_configuration": experiment_configuration(config),
            "dependencies": {d.metadata["Name"]: d.version for d in distributions()},
            "environment": environment,
            "seeds": {"canonical_real": config["canonical_real_seed"], "experiment": config["seed"],
                      "diagnostic": config["training"]["diagnostic_seed"]}}
