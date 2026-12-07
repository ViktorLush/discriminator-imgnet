"""Sharded uint8 cache with stable sample identity and verified resume."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from .common import atomic_write, fingerprint, read_json, sha256, write_json
from .data import normalize_uint8


def sample_plan(class_ids, train_per_class=16, val_per_class=4, seed=42):
    """Injective seed encoding; no hash collisions and disjoint split streams.

    Full and pilot retain the same IDs for shared samples. The plan is independent
    of batch size, worker count, shard size and device. max 1000 samples/class.
    """
    if not 0 < train_per_class <= 1000 or not 0 < val_per_class <= 1000:
        raise ValueError("Counts must be in [1,1000]")
    if not 0 <= seed <= 1000:
        raise ValueError("Seed must be in [0,1000] to reserve disjoint preview/benchmark streams")
    plan = []
    for split_id, (split, count) in enumerate((("train", train_per_class), ("validation", val_per_class))):
        for c in sorted(class_ids):
            if not 0 <= c < 1000:
                raise ValueError("Original class IDs must be in [0,999]")
            for i in range(count):
                plan.append({"sample_id": f"{split}/{c:04d}/{i:04d}", "split": split,
                             "class_id": c, "index": i,
                             "seed": seed * 2_000_000 + split_id * 1_000_000 + c * 1000 + i})
    if len({r["sample_id"] for r in plan}) != len(plan) or len({r["seed"] for r in plan}) != len(plan):
        raise ValueError("Duplicate sample IDs/seeds")
    return plan


def shard_plan(plan, shard_size=64):
    # Each shard holds a single sample index across a fixed group of original
    # class IDs. Increasing samples/class adds files; old files never change.
    groups = {}
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    for r in plan:
        key = (r["split"], r["index"], r["class_id"] // shard_size)
        groups.setdefault(key, []).append(r)
    return [(f"{s}/index_{i:04d}_group_{g:06d}.npz", sorted(rows, key=lambda r: r["class_id"]))
            for (s, i, g), rows in sorted(groups.items())]


def cache_header(plan, sampler, uvit, shard_size=64):
    return {"format_version": 2, "plan": plan, "sampler": sampler, "uvit": uvit,
            "generation_code_sha256": {name: sha256(Path(__file__).parent / name)
                                       for name in ("uvit_adapter.py", "generate_fake.py", "fake_cache.py", "common.py")},
            "shard_size": shard_size, "representation": "uint8 CHW; normalize float32 /127.5-1"}


def cache_identity(header):
    """Immutable provenance; requested sample counts are a view, not identity."""
    if header["format_version"] != 2:
        raise ValueError("Legacy cache v1 needs explicit migration; do not overwrite existing samples")
    bases = {r["seed"] - (r["split"] == "validation") * 1_000_000
             - r["class_id"] * 1000 - r["index"] for r in header["plan"]}
    if len(bases) != 1:
        raise ValueError("Inconsistent fake seed namespace")
    return {**{k: v for k, v in header.items() if k != "plan"},
            "class_ids": sorted({r["class_id"] for r in header["plan"]}), "seed_base": bases.pop()}


def validate_plan(plan):
    if len({r["sample_id"] for r in plan}) != len(plan) or len({r["seed"] for r in plan}) != len(plan):
        raise ValueError("Duplicate fake IDs/seeds")


def check_view(stored, requested):
    if cache_identity(stored) != cache_identity(requested):
        raise ValueError("Cache provenance differs")
    lookup = {r["sample_id"]: r for r in stored["plan"]}
    if any(lookup.get(r["sample_id"]) != r for r in requested["plan"]):
        raise ValueError("Requested plan is not registered in the cache")


def prepare_cache(root, header):
    root = Path(root)
    meta = root / "metadata.json"
    validate_plan(header["plan"])
    if meta.exists():
        old = read_json(meta)
        if cache_identity(old) != cache_identity(header):
            raise ValueError("Cache provenance changed; use a different cache directory")
        merged = {r["sample_id"]: r for r in old["plan"]}
        for r in header["plan"]:
            if r["sample_id"] in merged and merged[r["sample_id"]] != r:
                raise ValueError("Existing fake sample identity changed")
            merged[r["sample_id"]] = r
        combined = dict(old, plan=sorted(merged.values(), key=lambda r: r["sample_id"]))
        validate_plan(combined["plan"])
        # A registered plan can grow, never shrink (FULL -> PILOT is a view).
        if combined != old:
            write_json(meta, combined)
    else:
        if list(root.glob("*/*.npz")):
            raise ValueError("Cache shards exist without metadata")
        write_json(meta, header)
    return read_json(meta)


def save_shard(path, rows, images, header):
    if images.dtype != np.uint8 or images.shape != (len(rows), 3, 64, 64):
        raise ValueError("Wrong cache representation")
    if Path(path).exists():
        existing = load_shard(path, rows, header)
        if not np.array_equal(existing, images):
            raise ValueError("Cannot overwrite immutable fake samples")
        return
    import json
    embedded = {"cache_fingerprint": fingerprint(cache_identity(header)), "rows": rows,
                "images_sha256": hashlib.sha256(images.tobytes()).hexdigest()}
    atomic_write(path, lambda f: np.savez_compressed(
        f, images=images, classes=np.array([r["class_id"] for r in rows], dtype=np.int64),
        seeds=np.array([r["seed"] for r in rows], dtype=np.int64),
        sample_ids=np.array([r["sample_id"] for r in rows]), metadata=np.array(json.dumps(embedded))))
    write_json(str(path) + ".json", {"sha256": sha256(path), "samples": len(rows)})


def load_shard(path, rows, header):
    import json
    path = Path(path)
    sidecar = Path(str(path) + ".json")
    if sidecar.exists() and read_json(sidecar)["sha256"] != sha256(path):
        raise ValueError(f"Corrupt shard checksum: {path}")
    with np.load(path, allow_pickle=False) as data:
        images = data["images"].copy()
        embedded = json.loads(str(data["metadata"].item()))
        if (images.dtype != np.uint8 or images.shape != (len(rows), 3, 64, 64)
                or embedded["cache_fingerprint"] != fingerprint(cache_identity(header)) or embedded["rows"] != rows
                or embedded["images_sha256"] != hashlib.sha256(images.tobytes()).hexdigest()
                or data["classes"].tolist() != [r["class_id"] for r in rows]
                or data["seeds"].tolist() != [r["seed"] for r in rows]
                or data["sample_ids"].tolist() != [r["sample_id"] for r in rows]):
            raise ValueError(f"Invalid cache shard: {path}")
    # A crash between atomic NPZ replace and sidecar creation is recoverable
    # from the self-describing, checksummed NPZ without regenerating images.
    if not sidecar.exists():
        write_json(sidecar, {"sha256": sha256(path), "samples": len(rows)})
    return images


def validate_cache(root, header, require_complete=True):
    root = Path(root)
    stored = read_json(root / "metadata.json")
    validate_plan(stored["plan"])
    check_view(stored, header)
    expected = shard_plan(header["plan"], header["shard_size"])
    catalog = dict(shard_plan(stored["plan"], stored["shard_size"]))
    unexpected = {p.relative_to(root).as_posix() for p in root.glob("*/*.npz")} - set(catalog)
    if unexpected:
        raise ValueError(f"Unexpected cache shards: {unexpected}")
    count = 0
    # Also validate available FULL shards when a PILOT view is requested.
    for path in root.glob("*/*.npz"):
        load_shard(path, catalog[path.relative_to(root).as_posix()], stored)
    for name, rows in expected:
        path = root / name
        if path.exists():
            count += len(rows)
        elif require_complete:
            raise ValueError(f"Incomplete fake cache: {name}")
        elif Path(str(path) + ".json").exists():
            raise ValueError(f"Orphan checksum: {name}")
    return {"expected": len(header["plan"]), "complete": count,
            "split_counts": dict(Counter(r["split"] for r in header["plan"]))}


class FakeDataset(Dataset):
    """Load compact uint8 data once (~246 MB for all 20k full samples)."""
    def __init__(self, root, split, header):
        arrays, classes, ids = [], [], []
        for name, rows in shard_plan(header["plan"], header["shard_size"]):
            if rows[0]["split"] == split:
                arrays.append(load_shard(Path(root) / name, rows, header))
                classes.extend(r["class_id"] for r in rows)
                ids.extend(r["sample_id"] for r in rows)
        self.images = np.concatenate(arrays)
        self.classes = np.asarray(classes)
        self.sample_ids = ids

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return normalize_uint8(self.images[index]), int(self.classes[index])
