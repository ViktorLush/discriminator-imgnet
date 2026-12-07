"""Save environment details and export results independently of the large cache."""
from pathlib import Path
from importlib.metadata import distributions
import platform
import sys
import zipfile

import torch

from .common import atomic_write, sha256, write_json

def source_files(root):
    root = Path(root)
    files = ["pyproject.toml", "requirements.txt", "README.md", ".gitignore"]
    for directory, pattern in (("src", "*.py"), ("src/discriminator_imgnet/assets", "*.json"), ("tests", "*.py"), ("docs", "*"),
                               ("configs", "*"), ("notebooks", "*.ipynb")):
        files.extend(p.relative_to(root).as_posix() for p in (root / directory).rglob(pattern)
                     if p.is_file() and "__pycache__" not in p.parts)
    return sorted(set(files))


def export_snapshot(root, destination, label, relative_paths, source=None):
    """Publish <label>_latest.zip plus checksum. Save/download outside Kaggle.

    Each label has a persistent lineage. The manifest includes ancestor IDs so
    a later snapshot can explicitly advance a previously restored snapshot,
    including when intermediate exports were not downloaded.
    """
    import hashlib
    import json
    import re
    import uuid
    from .common import fingerprint, read_json
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError("Invalid snapshot label")
    if destination.is_relative_to(root):
        raise ValueError("Export directory must be outside the dataset/run root")
    ledger_path = root / ".snapshot_state" / (label + ".json")
    previous = read_json(ledger_path) if ledger_path.exists() else None
    entries = {}
    for relative in relative_paths:
        base = (root / relative).resolve()
        if not base.is_relative_to(root):
            raise ValueError("Export path escapes project root")
        candidates = [base] if base.is_file() else sorted(base.rglob("*")) if base.exists() else []
        for path in candidates:
            if path.is_file() and path.suffix != ".tmp" and ".snapshot_state" not in path.parts:
                entries[path.relative_to(root).as_posix()] = path
    entries = {name: path for name, path in entries.items()
               if not name.endswith((".npz.json", ".npy.json")) or name[:-5] in entries}
    archive = destination / f"{label}_latest.zip"
    metadata = {}
    def writer(f):
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_STORED) as z:
            hashes = {}
            for name, path in sorted(entries.items()):
                content = path.read_bytes()
                z.writestr("data/" + name, content)
                hashes[name] = hashlib.sha256(content).hexdigest()
            if source is not None:
                for name in source_files(source):
                    if (Path(source) / name).is_file():
                        z.write(Path(source) / name, "source/" + name)
            metadata.update(format_version=2, label=label, files=hashes,
                            lineage=previous["lineage"] if previous else uuid.uuid4().hex,
                            ancestors=previous["ancestors"] + [previous["snapshot_id"]] if previous else [])
            metadata["snapshot_id"] = fingerprint(metadata)
            z.writestr("snapshot.json", json.dumps(metadata, sort_keys=True))
    atomic_write(archive, writer)
    write_json(str(archive) + ".json", {"sha256": sha256(archive), "snapshot_id": metadata["snapshot_id"],
                                       "files": len(entries), "label": label})
    write_json(ledger_path, metadata)
    return archive


def _check_update(name, old_content, new_content):
    """Immutable arrays/manifests never change; registry may only grow."""
    import json
    if name.endswith("/metadata.json"):
        from .fake_cache import cache_identity, check_view
        old, new = json.loads(old_content), json.loads(new_content)
        if old.get("format_version") == new.get("format_version") == 2 and "plan" in old:
            if cache_identity(old) != cache_identity(new):
                raise ValueError("Incompatible fake cache identity")
            check_view(new, old)
            return
    if any(part in ("checkpoints", "metrics", "figures") for part in Path(name).parts):
        return
    raise ValueError(f"Immutable snapshot content changed: {name}")


def restore_snapshot(archive, root, *, update=False):
    """Check optional whole-archive checksum, then all payloads before restore."""
    import json
    from .common import read_json
    archive = Path(archive)
    companion = Path(str(archive) + ".json")
    if companion.exists() and read_json(companion).get("sha256") != sha256(archive):
        raise ValueError(f"Snapshot archive checksum mismatch: {archive}; restore an intact saved copy")
    try:
        return _restore_snapshot(archive, root, update=update)
    except (zipfile.BadZipFile, EOFError, json.JSONDecodeError, KeyError) as error:
        raise ValueError(f"Corrupt/incomplete snapshot archive: {archive}") from error


def _restore_snapshot(archive, root, *, update=False):
    """Preflight everything. Explicit update only advances verified lineage.

    A small journal makes interrupted updates retryable. Publish checkpoint index
    last; aliases are repaired by CheckpointStore after restore. Do not run any
    training/generation concurrently with restore. No filesystem-wide atomicity
    is claimed: retry the same archive after an interrupted restore.
    """
    import hashlib
    import json
    import re
    from .common import fingerprint, read_json
    root = Path(root).resolve()
    with zipfile.ZipFile(archive) as z:
        meta = json.loads(z.read("snapshot.json"))
        check = dict(meta)
        snapshot_id = check.pop("snapshot_id", None)
        if meta.get("format_version") != 2 or fingerprint(check) != snapshot_id:
            raise ValueError("Invalid snapshot manifest")
        label = meta["label"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
            raise ValueError("Unsafe snapshot label")
        ledger = root / ".snapshot_state" / (label + ".json")
        journal = root / ".snapshot_state" / (label + ".pending.json")
        previous = read_json(ledger) if ledger.exists() else None
        advancing = previous is not None and previous["snapshot_id"] != snapshot_id
        pending = read_json(journal) if journal.exists() else None
        retry = pending is not None and pending["snapshot_id"] == snapshot_id
        if pending is not None and not retry:
            raise ValueError("Finish the pending snapshot restore before restoring another archive")
        if advancing and (not update or previous["lineage"] != meta["lineage"]
                          or previous["snapshot_id"] not in meta["ancestors"]):
            raise ValueError("Restore conflict: explicit update=True and compatible newer lineage required")
        old_files = previous["files"] if previous else {}
        removed = set(old_files) - set(meta["files"])
        for name, digest in meta["files"].items():
            target = (root / name).resolve()
            if not target.is_relative_to(root) or Path(name).is_absolute() or ".snapshot_state" in Path(name).parts:
                raise ValueError("Unsafe snapshot path")
            content = z.read("data/" + name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Snapshot content checksum mismatch: {name}")
            if target.exists() and sha256(target) != digest:
                if not advancing or old_files.get(name) != sha256(target):
                    raise ValueError(f"Restore conflict: {name}; use a fresh OUTPUT_ROOT")
                _check_update(name, target.read_bytes(), content)
        for name in removed:
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError("Unsafe snapshot path")
            if "checkpoints" not in Path(name).parts:
                raise ValueError(f"Snapshot cannot remove immutable data: {name}")
            if target.exists() and sha256(target) != old_files[name]:
                raise ValueError(f"Restore conflict: modified removed file {name}")
        write_json(journal, {"snapshot_id": snapshot_id})
        # Index is the final publication point for checkpoint transactions.
        for name in sorted(meta["files"], key=lambda n: (n.endswith("checkpoint_index.json"), n)):
            target = root / name
            if not target.exists() or sha256(target) != meta["files"][name]:
                atomic_write(target, lambda f, n=name: f.write(z.read("data/" + n)))
        for name in removed:
            (root / name).unlink(missing_ok=True)
        write_json(ledger, meta)
        journal.unlink(missing_ok=True)
    return {"restored_files": len(meta["files"]), "snapshot_id": snapshot_id, "advanced": advancing}


def record_environment(output, source):
    output, source = Path(output), Path(source)
    environment = {"python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
                   "cuda_runtime": torch.version.cuda,
                   "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                   "code_sha256": {n: sha256(source / n) for n in source_files(source) if (source / n).exists()}}
    write_json(output / "environment.json", environment)
    # Also works in uv-created environments without a pip module.
    packages = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())) + "\n"
    atomic_write(output / "environment_requirements.txt", lambda f: f.write(packages.encode()))
    return environment


def export_results(output, source, include_fake_cache=False):
    output, source = Path(output), Path(source)
    result_zip = output.parent / (output.name + "_artifacts.zip")
    def write_results(dest):
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(output.rglob("*")):
                if path.is_file() and "fake_cache" not in path.relative_to(output).parts and path.suffix != ".tmp":
                    z.write(path, "outputs/" + path.relative_to(output).as_posix())
            for name in source_files(source):
                if (source / name).is_file():
                    z.write(source / name, "source/" + name)
    atomic_write(result_zip, write_results)
    cache_zip = None
    if include_fake_cache and any((output / "fake_cache").glob("*/*.npz")):
        cache_zip = output.parent / (output.name + "_fake_cache.zip")
        def write_cache(dest):
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as z:
                for path in sorted((output / "fake_cache").rglob("*")):
                    if path.is_file() and path.suffix != ".tmp":
                        z.write(path, "fake_cache/" + path.relative_to(output / "fake_cache").as_posix())
        atomic_write(cache_zip, write_cache)
    write_json(output.parent / (output.name + "_archives.json"), {
        "artifacts": {"path": result_zip.name, "sha256": sha256(result_zip)},
        "fake_cache": {"path": cache_zip.name, "sha256": sha256(cache_zip)} if cache_zip else None})
    return result_zip, cache_zip
