"""Resolve Kaggle source/cache/weight locations without changing experiment defaults."""
from pathlib import Path
import subprocess

from .artifacts import restore_snapshot
from .common import UVIT_COMMIT, experiment_layout, read_json, repo_provenance, write_json
from .imagenet_input import IMAGENET_URL, resolve_imagenet_source, standard_class_index, walk_inputs
from .provenance import UVIT_URL
from .real_cache import import_real_bundle, validate_real_cache, verify_manifest_bundle
from .weights import ensure_uvit_checkpoint

# Paths and acquisition choices are runtime locations, not dataset/model identity.
# Full effective configuration is still saved in config.json and per-session log.
RUNTIME_KEYS = {"imagenet_root", "uvit_repo", "uvit_checkpoint", "output_root", "project_root", "output",
    "export_dir", "manifests_dir", "real_cache_dir", "class_index_json", "input_root", "val_solution_csv",
    "real_data_mode", "real_bundle_root", "runtime_inputs", "weights_acquisition"}
DYNAMIC_KEYS = {"cache_header", "fake_cache", "real_bundle_identity"}


def experiment_configuration(config):
    """Keep every scientific setting; cache/manifests/checkpoint SHA pin content."""
    return {k: v for k, v in config.items() if k not in RUNTIME_KEYS and k not in {"fake_cache", "cache_header"}}


def _local_bundle_ready(destination, canonical):
    metadata = destination / "manifests/dataset_metadata.json"
    cache = destination / "uint8_cache"
    if cache.exists() and not metadata.exists():
        raise ValueError("Real cache exists without committed manifests; restore the original manifest snapshot. Refusing new selection")
    if not metadata.exists():
        return False
    rt, rv, _, _, _ = verify_manifest_bundle(destination / "manifests", canonical)
    complete = True
    for split, rows in (("train", rt), ("val", rv)):
        if not (cache / split / "metadata.json").exists():
            if list((cache / split).glob("*.npy")):
                raise ValueError("Real cache arrays exist without metadata; restore an intact bundle")
            complete = False
        elif validate_real_cache(rows, cache / split, require_complete=False) is None:
            complete = False
    return complete


def resolve_real_data(config):
    root = Path(config["project_root"])
    layout = experiment_layout(root, config["mode"])
    destination = layout["manifests"].parent
    canonical = config["mode"] != "SMOKE"
    requested = config["real_data_mode"]
    config["real_cache_dir"] = str(layout["real_cache"])
    runtime = config.setdefault("runtime_inputs", {})
    if requested != "source":
        external = config.get("real_bundle_root")
        local_cache = destination / "uint8_cache"
        local_ready = _local_bundle_ready(destination, canonical)
        if external:
            import_real_bundle(external, destination, canonical=canonical)
            runtime["imported_real_bundle"] = str(external)
            local_ready = True
        if not local_ready and requested != "source":
            discovered = [p for p, _ in walk_inputs(config["input_root"])
                if (p / "manifests/dataset_metadata.json").is_file() and (p / "uint8_cache").is_dir()]
            if len(discovered) > 1:
                raise ValueError(f"Multiple real bundles found: {discovered}; set REAL_BUNDLE_ROOT explicitly")
            if discovered:
                import_real_bundle(discovered[0], destination, canonical=canonical)
                runtime["imported_real_bundle"] = str(discovered[0])
                local_ready = True
            elif canonical:
                archives = {}
                wanted = {"canonical_real_latest.zip", "canonical_real_uint8_latest.zip"}
                for directory, files in walk_inputs(config["input_root"]):
                    for name in set(files) & wanted:
                        if name in archives:
                            raise ValueError("Multiple real snapshots found; set RESTORE_ARCHIVES explicitly and attach one latest bundle")
                        archives[name] = directory / name
                for name in sorted(archives):
                    print("Auto-restoring real data:", archives[name], flush=True)
                    restore_snapshot(archives[name], root)
                if archives:
                    runtime["auto_restored_real_archives"] = [str(p) for p in archives.values()]
                    local_ready = _local_bundle_ready(destination, canonical)
        if local_ready:
            meta = read_json(destination / "manifests/dataset_metadata.json")
            if config["dataset_version"] and config["dataset_version"] != meta["settings"]["dataset_version"]:
                raise ValueError("DATASET_VERSION differs from the restored fixed real subset")
            config["dataset_version"] = meta["settings"]["dataset_version"]
            runtime["real_access"] = "cache_only"
            print("Reusing fixed real bundle without JPEG access:", destination, flush=True)
            return
        if requested == "cache_only":
            raise FileNotFoundError("Cache-only real bundle missing. Attach canonical_real_uint8_latest.zip (includes manifests), "
                "or restore both legacy real-cache and manifest snapshots. No new subset will be selected.")
    committed = destination / "manifests/dataset_metadata.json"
    if committed.exists():
        previous_version = read_json(committed)["settings"]["dataset_version"]
        if config["dataset_version"] and config["dataset_version"] != previous_version:
            raise ValueError("DATASET_VERSION differs from committed manifests")
        config["dataset_version"] = previous_version
        saved_index = destination / "manifests/canonical_class_index.json"
        if not config["class_index_json"] and saved_index.exists():
            config["class_index_json"] = str(saved_index)
    source = resolve_imagenet_source(config["imagenet_root"], config["val_solution_csv"], config["input_root"])
    config["imagenet_root"] = source["root"]
    config["val_solution_csv"] = source["val_solution_csv"]
    config["class_index_json"] = config["class_index_json"] or str(standard_class_index())
    if not config["dataset_version"]:
        config["dataset_version"] = "Kaggle ImageNet Object Localization Challenge / ILSVRC2012" if source["validation_layout"] == "flat_csv" else "ImageNet WNID-folder source"
    runtime.update(real_access="source", source=source, source_reference=IMAGENET_URL)
    print("ImageNet source (read-only):", source, flush=True)


def resolve_generator(config, allow_downloads=True):
    repo = Path(config["uvit_repo"] or Path(config["project_root"]).parent / "U-ViT")
    if not repo.exists():
        if not allow_downloads:
            raise FileNotFoundError("Pinned U-ViT source absent; set UVIT_REPO or enable downloads")
        subprocess.run(["git", "clone", UVIT_URL, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", UVIT_COMMIT], check=True)
    print("Official U-ViT:", repo_provenance(repo), flush=True)
    config["uvit_repo"] = str(repo.resolve())
    checkpoint, info = ensure_uvit_checkpoint(repo,
        Path(config["project_root"]).parent / "uvit_weights/imagenet64_uvit_m4.pth",
        config["uvit_checkpoint"], input_root=config["input_root"], allow_downloads=allow_downloads,
        expected_sha256=config["checkpoint_sha256"])
    config["uvit_checkpoint"] = checkpoint
    config["checkpoint_sha256"] = info["sha256"]
    config["weights_acquisition"] = info
    write_json(Path(config["output"]) / "weights_provenance.json", info)
    print("Verified official architecture/checkpoint SHA-256:", info["sha256"], flush=True)
