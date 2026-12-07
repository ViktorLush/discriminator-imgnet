"""Atomic official M/4 checkpoint acquisition; never edit upstream source."""
from pathlib import Path
import os
from collections.abc import Mapping

import torch

from .common import read_json, repo_provenance, sha256, write_json
from .imagenet_input import walk_inputs
from .uvit_adapter import official_modules

UVIT_WEIGHTS_ID = "1igVgRY7-A0ZV3XqdNcMGOnIGOxKr9azv"
UVIT_WEIGHTS_URL = f"https://drive.google.com/file/d/{UVIT_WEIGHTS_ID}/view"


def validate_uvit_checkpoint(path, repo, expected_sha256=None):
    """Strict keys/shapes/load and finite floating tensors on CPU; record actual SHA.

    Without a separately trusted expected SHA this detects corruption and model
    incompatibility, not cryptographic authorship of the released weights.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"U-ViT checkpoint missing: {path}")
    digest = sha256(path)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("U-ViT checkpoint SHA-256 mismatch; existing file was not overwritten")
    upstream = repo_provenance(repo)
    architecture, _, config_module, _ = official_modules(repo)
    kwargs = config_module.get_config().nnet.to_dict()
    kwargs.pop("name")
    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(weights, Mapping) or not weights:
            raise ValueError("Expected the official raw state_dict")
        for name, value in weights.items():
            if not torch.is_tensor(value) or not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"Invalid/nonfinite checkpoint tensor: {name}")
        # Meta initialization checks the exact original architecture without
        # allocating a second M/4-sized set of random weights.
        with torch.device("meta"):
            model = architecture.UViT(**kwargs)
        model.load_state_dict(weights, strict=True, assign=True)
    except Exception as error:
        raise ValueError(f"Corrupt/incompatible U-ViT-M/4 checkpoint: {path}. Attach the official raw state_dict via UVIT_CHECKPOINT. {error}") from error
    return {"sha256": digest, "bytes": path.stat().st_size, "architecture": "ImageNet64 U-ViT-M/4",
            "strict_load": True, "finite_tensors": True, "upstream": upstream,
            "official_download_url": UVIT_WEIGHTS_URL,
            "trusted_expected_sha256": expected_sha256}


def ensure_uvit_checkpoint(repo, destination, checkpoint=None, *, input_root="/kaggle/input",
                           allow_downloads=True, expected_sha256=None):
    """Prefer explicit Input/local file, then existing download, then one Input.

    An existing invalid final checkpoint causes an error, never a hidden replacement.
    Only a validated .part download is atomically promoted to the final name.
    """
    destination = Path(destination).resolve()
    if checkpoint is not None:
        candidate, origin = Path(checkpoint).expanduser().resolve(), "manual"
    elif destination.exists():
        candidate, origin = destination, "existing_download"
    else:
        candidates = sorted(p / name for p, files in walk_inputs(input_root) for name in files
            if Path(name).suffix.lower() in {".pt", ".pth", ".ckpt"}
            and not name.startswith("discriminator_"))
        if len(candidates) > 1:
            raise ValueError("Multiple checkpoint Inputs found; set UVIT_CHECKPOINT explicitly: " + str(candidates))
        candidate, origin = (candidates[0], "kaggle_input") if candidates else (None, "official_gdown")
    if candidate is not None:
        metadata = validate_uvit_checkpoint(candidate, repo, expected_sha256)
        if candidate == destination and Path(str(destination) + ".json").exists():
            recorded = read_json(str(destination) + ".json")
            if recorded["sha256"] != metadata["sha256"]:
                raise ValueError("Previously recorded checkpoint checksum changed; refusing replacement")
        return str(candidate), dict(metadata, acquisition=origin)
    if not allow_downloads:
        raise FileNotFoundError("Official U-ViT weights absent. Attach M/4 weights as Kaggle Input and set UVIT_CHECKPOINT, or enable downloads")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(destination) + ".part")
    print("Downloading official ImageNet64 U-ViT-M/4:", UVIT_WEIGHTS_URL, flush=True)
    try:
        import gdown
        result = gdown.download(id=UVIT_WEIGHTS_ID, output=str(partial), quiet=False,
                                resume=True, use_cookies=False)
        if not result or not partial.is_file():
            raise RuntimeError("Google Drive did not return a checkpoint")
        metadata = validate_uvit_checkpoint(partial, repo, expected_sha256)
    except Exception as error:
        raise RuntimeError("Official checkpoint download/verification failed. Google Drive may be unavailable or rate-limited. "
            "Download " + UVIT_WEIGHTS_URL + " separately, attach it as Kaggle Input and set UVIT_CHECKPOINT. "
            "No final checkpoint was replaced. " + str(error)) from error
    os.replace(partial, destination)
    write_json(str(destination) + ".json", metadata)
    return str(destination), dict(metadata, acquisition=origin)
