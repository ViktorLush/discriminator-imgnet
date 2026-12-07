"""Small serialization and provenance helpers shared by notebook and workers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

UVIT_COMMIT = "ce551708dc9cde9818d2af7d84dfadfeb7bd9034"
UVIT_FILES = ["configs/imagenet64_uvit_mid.py", "libs/uvit.py", "libs/timm.py",
              "sde.py", "eval.py", "datasets.py", "dpm_solver_pytorch.py"]
PREPROCESS = {"size": 64, "color": "RGB", "downsample": "iterative BOX /2",
              "resize": "BICUBIC short side 64", "crop": "center",
              "cache": "uint8 CHW", "normalize": "float32 / 127.5 - 1",
              "augmentation": None, "fake_quantization": "clamp, *127.5+127.5, round"}


def experiment_layout(root, mode):
    root = Path(root)
    mode = "SMOKE TEST" if mode == "SMOKE" else mode
    if mode not in ("SMOKE TEST", "PILOT", "FULL"):
        raise ValueError("Unknown experiment mode")
    run = root / "runs" / {"SMOKE TEST": "smoke", "PILOT": "pilot", "FULL": "full"}[mode]
    canonical = root / ("smoke_real" if mode == "SMOKE TEST" else "canonical_real")
    return {"run": run, "manifests": canonical / "manifests", "real_cache": canonical / "uint8_cache",
            "fake_base": root / ("smoke_fake_caches" if mode == "SMOKE TEST" else "fake_caches")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def generation_fingerprint(config):
    # cache_header is filled from the successfully loaded preview model afterwards.
    return fingerprint({k: v for k, v in config.items() if k not in ("cache_header", "fake_cache")})


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path, value):
    atomic_write(path, lambda f: f.write(json.dumps(value, indent=2, sort_keys=True,
                                                   allow_nan=False).encode()))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write_jsonl(path, rows):
    atomic_write(path, lambda f: f.write("".join(json.dumps(r, sort_keys=True) + "\n"
                                               for r in rows).encode()))


def repo_provenance(repo):
    repo = Path(repo).resolve()
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != UVIT_COMMIT:
        raise ValueError(f"Expected official U-ViT {UVIT_COMMIT}, got {commit}")
    # Refuse local modifications to the files whose implementation we rely on.
    for name in UVIT_FILES:
        original = subprocess.check_output(["git", "-C", str(repo), "show", f"HEAD:{name}"])
        if (repo / name).read_bytes() != original:
            raise ValueError(f"Modified official source: {name}")
    return {"url": "https://github.com/baofff/U-ViT", "commit": commit,
            "source_sha256": {name: sha256(repo / name) for name in UVIT_FILES}}
