"""Optional, portable cache of the unchanged canonical U-ViT preprocessing."""
from collections import OrderedDict
from pathlib import Path
import hashlib

import numpy as np

from .common import PREPROCESS, atomic_write, fingerprint, read_json, sha256, write_json
from .data import RealDataset, normalize_uint8, real_uint8, safe_path


def prepare_real_cache(root, rows, cache, shard_size=256):
    cache = Path(cache)
    identity = {"format_version": 1, "rows_sha256": fingerprint(rows),
                "preprocessing": PREPROCESS, "shard_size": shard_size, "count": len(rows)}
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    if (cache / "metadata.json").exists():
        if read_json(cache / "metadata.json") != identity:
            raise ValueError("Real cache manifests/preprocessing changed")
    else:
        write_json(cache / "metadata.json", identity)
    for start in range(0, len(rows), shard_size):
        selected = rows[start:start + shard_size]
        path = cache / f"shard_{start // shard_size:06d}.npy"
        sidecar = Path(str(path) + ".json")
        if path.exists() and sidecar.exists():
            expected = read_json(sidecar)
            if expected != {"sha256": sha256(path), "rows_sha256": fingerprint(selected)}:
                raise ValueError(f"Real cache checksum mismatch: {path}")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.dtype != np.uint8 or array.shape != (len(selected), 3, 64, 64):
                raise ValueError("Invalid real cache shape/dtype")
            continue
        images = []
        for row in selected:
            source = safe_path(root, row["path"])
            if sha256(source) != row["sha256"]:
                raise ValueError(f"Real source changed: {source}")
            images.append(real_uint8(source))
        direct = np.stack(images)
        if path.exists():
            # Recover a crash between NPY commit and checksum without changing bytes.
            if not np.array_equal(np.load(path, allow_pickle=False), direct):
                raise ValueError("Orphan real cache differs from original preprocessing")
        else:
            atomic_write(path, lambda f: np.save(f, direct, allow_pickle=False))
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), direct)
        write_json(sidecar, {"sha256": sha256(path), "rows_sha256": fingerprint(selected)})
    return identity


class CachedRealDataset(RealDataset):
    """Memory-map uint8 shards; keep a small per-worker LRU instead of 1.35GB RAM."""
    def __init__(self, root, rows, cache):
        super().__init__(root, rows)
        self.cache = Path(cache)
        meta = validate_real_cache(rows, self.cache)
        if meta["rows_sha256"] != fingerprint(rows) or meta["preprocessing"] != PREPROCESS:
            raise ValueError("Real cache does not match these manifests")
        self.shard_size = meta["shard_size"]
        self._arrays = OrderedDict()

    def __getitem__(self, index):
        shard, offset = divmod(index, self.shard_size)
        if shard not in self._arrays:
            self._arrays[shard] = np.load(self.cache / f"shard_{shard:06d}.npy", mmap_mode="r", allow_pickle=False)
            if len(self._arrays) > 4:
                self._arrays.popitem(last=False)
        self._arrays.move_to_end(shard)
        return normalize_uint8(self._arrays[shard][offset]), self.rows[index]["class_id"]


def verify_real_cache(dataset, count=None):
    """Exact tensor equality, all rows or a deterministic spread including endpoints."""
    indices = range(len(dataset)) if count is None else np.unique(
        np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int))
    for i in indices:
        cached, c = dataset[int(i)]
        direct = normalize_uint8(real_uint8(safe_path(dataset.root, dataset.rows[int(i)]["path"])))
        if not np.array_equal(cached.numpy(), direct.numpy()):
            raise ValueError(f"Cached/direct real image mismatch at row {i}")
    return {"verified": len(indices), "exact": True}


def validate_real_cache(rows, cache, *, require_complete=True):
    """Verify every lossless shard against its row-bound checksum, without JPEGs."""
    cache = Path(cache)
    meta = read_json(cache / "metadata.json")
    size = meta.get("shard_size", 0)
    if (meta.get("format_version") != 1 or meta.get("rows_sha256") != fingerprint(rows)
            or meta.get("preprocessing") != PREPROCESS or meta.get("count") != len(rows)
            or not isinstance(size, int) or size < 1):
        raise ValueError("Real cache manifests/counts/preprocessing mismatch")
    expected = {f"shard_{i // size:06d}.npy" for i in range(0, len(rows), size)}
    arrays = {p.name for p in cache.glob("*.npy")}
    sidecars = {p.name[:-5] for p in cache.glob("*.npy.json")}
    if arrays - expected or (require_complete and arrays != expected):
        raise ValueError("Real cache missing/extra shards; restore the complete real bundle")
    if sidecars - expected or (require_complete and sidecars != expected):
        raise ValueError("Real cache missing/extra checksum sidecars; JPEG-free recovery requires the complete bundle")
    complete = arrays == sidecars == expected
    for i in range(0, len(rows), size):
        path = cache / f"shard_{i // size:06d}.npy"
        if path.name not in arrays or path.name not in sidecars:
            continue  # source mode can recover this from the same manifest/JPEGs
        if read_json(str(path) + ".json") != {"sha256": sha256(path), "rows_sha256": fingerprint(rows[i:i + size])}:
            raise ValueError(f"Real cache checksum mismatch: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.uint8 or array.shape != (min(size, len(rows) - i), 3, 64, 64):
            raise ValueError(f"Real cache shape/dtype mismatch: {path}")
    return meta if complete else None


def verify_manifest_bundle(manifests, canonical=True):
    from .common import read_jsonl
    from .data import MANIFEST_NAMES, canonical_mapping, verify_rows
    from .imagenet_input import standard_class_index
    manifests = Path(manifests)
    meta = read_json(manifests / "dataset_metadata.json")
    settings = meta["settings"]
    hashes = meta["manifest_sha256"]
    if not set(MANIFEST_NAMES[:3]) <= set(hashes):
        raise ValueError("Manifest bundle lacks required checksums")
    for name, digest in hashes.items():
        if Path(name).name != name or sha256(manifests / name) != digest:
            raise ValueError(f"Manifest checksum mismatch: {name}")
    mapping = read_json(manifests / "class_mapping.json")
    train, val = (read_jsonl(manifests / name) for name in MANIFEST_NAMES[:2])
    ids = settings["class_ids"]
    if (not isinstance(ids, list) or not all(type(c) is int and 0 <= c < 1000 for c in ids)
            or settings["preprocess"] != PREPROCESS or ids != sorted(set(ids))
            or [m["class_id"] for m in mapping] != ids
            or meta["split_seeds"] != {"train": settings["seed"], "val": settings["seed"] + 1}):
        raise ValueError("Manifest class IDs/seeds/preprocessing mismatch")
    index_copy = manifests / "canonical_class_index.json"
    if index_copy.exists():
        if ("canonical_class_index.json" not in hashes
                or sha256(index_copy) != settings["canonical_index_sha256"]):
            raise ValueError("Canonical class index checksum mismatch")
        full_mapping = canonical_mapping(index_copy)
        if mapping != [full_mapping[c] for c in ids]:
            raise ValueError("Manifest mapping differs from the original class index")
    if canonical:
        official = canonical_mapping(standard_class_index())
        if (ids != list(range(1000)) or settings["train_per_class"] != 100
                or settings["val_per_class"] != 10 or settings["seed"] != 42
                or [(r["class_id"], r["wnid"]) for r in mapping] != [(r["class_id"], r["wnid"]) for r in official]):
            raise ValueError("Canonical bundle requires original 1000 classes, 100/10 images per class, seeds 42/43")
    verify_rows(None, train, val, mapping,
                (settings["train_per_class"], settings["val_per_class"]), check_sources=False)
    identity = fingerprint({name: sha256(manifests / name) for name in MANIFEST_NAMES})
    return train, val, mapping, meta, identity


class FixedRealBundle:
    """Separate train/validation datasets; no original ImageNet dependency."""
    def __init__(self, train, validation, mapping, metadata, identity):
        self.train, self.validation = train, validation
        self.mapping, self.metadata, self.identity = mapping, metadata, identity


def load_real_bundle(root, *, canonical=True, expected_identity=None):
    """Reusable GRPO-facing API. Default enforces exactly 100k train / 10k val.

    This is data access only: no GRPO or online-discriminator training is run.
    `canonical=False` is reserved for explicitly smaller SMOKE/test bundles.
    Pin expected_identity in future experiment config to require the same bundle.
    """
    root = Path(root)
    try:
        rt, rv, mapping, metadata, identity = verify_manifest_bundle(root / "manifests", canonical)
        if expected_identity is not None and identity != expected_identity:
            raise ValueError("Real bundle identity differs from the pinned fixed subset")
        train = CachedRealDataset(None, rt, root / "uint8_cache/train")
        validation = CachedRealDataset(None, rv, root / "uint8_cache/val")
    except (FileNotFoundError, KeyError, TypeError, IndexError) as error:
        raise ValueError("Incomplete/incompatible real bundle. Restore manifests AND both train/val uint8 caches; original JPEGs are not required") from error
    return FixedRealBundle(train, validation, mapping, metadata, identity)


def load_fixed_real_train(root, *, expected_identity=None):
    """Training-only access to the canonical real subset for future online work."""
    return load_real_bundle(root, expected_identity=expected_identity).train


def import_real_bundle(source, destination, *, canonical=True):
    """Copy only the verified selected-image bundle, never the full ImageNet."""
    import shutil
    source, destination = Path(source).resolve(), Path(destination).resolve()
    bundle = load_real_bundle(source, canonical=canonical)
    if source == destination:
        return bundle
    files = [p for d in ("manifests", "uint8_cache") for p in (source / d).rglob("*") if p.is_file()]
    for p in files:
        target = destination / p.relative_to(source)
        if target.exists() and sha256(target) != sha256(p):
            raise ValueError(f"Real bundle import conflict: {target}; do not mix fixed subsets")
    for p in files:
        target = destination / p.relative_to(source)
        if not target.exists():
            def copy(dest, path=p):
                with path.open("rb") as original:
                    shutil.copyfileobj(original, dest)
            atomic_write(target, copy)
    return load_real_bundle(destination, canonical=canonical, expected_identity=bundle.identity)
