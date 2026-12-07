"""Deterministic, portable real manifests and class-matched real/fake batches."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .common import PREPROCESS, atomic_write, fingerprint, read_json, read_jsonl, sha256, write_json, write_jsonl
from .imagenet_input import IMAGENET_URL, ancillary_file, flat_validation_files

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif"}
MANIFEST_NAMES = ["real_train_manifest.jsonl", "real_val_manifest.jsonl",
                  "class_mapping.json", "dataset_metadata.json"]


def prepare_canonical_manifests(root, output, class_index_json, dataset_version, val_solution_csv=None):
    """One immutable real subset shared by PILOT, FULL and future online work.

    No mode parameter: its identity is always 100/10 per all 1000 classes, seed 42.
    Committed settings/checksums are verified by prepare_manifests on every reuse.
    """
    options = dict(train_per_class=100, val_per_class=10, seed=42)
    if val_solution_csv is not None:
        options["val_solution_csv"] = val_solution_csv
    return prepare_manifests(root, output, class_index_json, dataset_version, **options)


def center_crop_arr(image, size=64):
    """U-ViT datasets.py center_crop_arr, with modern Pillow enum names.

    Source: baofff/U-ViT (MIT), commit recorded by common.repo_provenance.
    No flips: exactly the same deterministic transform for every real split.
    """
    while min(image.size) >= 2 * size:
        image = image.resize(tuple(x // 2 for x in image.size), Image.Resampling.BOX)
    scale = size / min(image.size)
    image = image.resize(tuple(round(x * scale) for x in image.size), Image.Resampling.BICUBIC)
    arr = np.asarray(image)
    y, x = (arr.shape[0] - size) // 2, (arr.shape[1] - size) // 2
    return arr[y:y + size, x:x + size]


def real_uint8(path):
    with Image.open(path) as image:
        return center_crop_arr(image.convert("RGB")).transpose(2, 0, 1).copy()


def normalize_uint8(array):
    return torch.as_tensor(np.array(array, copy=True)).to(torch.float32).div(127.5).sub(1)


def safe_path(root, relative):
    path = (Path(root) / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Manifest path escapes dataset root: {relative}")
    return path


def canonical_mapping(class_index_json):
    """Read standard 0-based ImageNet class index, independent of folder naming."""
    index = read_json(class_index_json)
    if set(index) != {str(i) for i in range(1000)}:
        raise ValueError("Class index must contain exactly original IDs 0..999")
    wnids = [index[str(i)][0] for i in range(1000)]
    if len(set(wnids)) != 1000 or wnids != sorted(wnids):
        raise ValueError("Class index disagrees with sorted-WNID U-ViT conditioning")
    if not all(re.fullmatch(r"n\d{8}", w) for w in wnids):
        raise ValueError("Invalid ImageNet WNID")
    return [{"class_id": i, "wnid": w, "name": index[str(i)][1]} for i, w in enumerate(wnids)]


def verify_rows(root, train, val, mapping, counts, verify_hashes=True, check_sources=True):
    seen_paths, seen_hashes = set(), set()
    mapping = {m["class_id"]: m["wnid"] for m in mapping}
    for rows, split, count in [(train, "train", counts[0]), (val, "val", counts[1])]:
        if Counter(r["class_id"] for r in rows) != Counter({c: count for c in mapping}):
            raise ValueError(f"Wrong per-class count in {split}")
        for r in rows:
            p = Path(r["path"])
            grouped = len(p.parts) >= 3 and p.parts[:2] == (split, r["wnid"])
            flat_val = split == "val" and len(p.parts) == 2 and p.parts[0] == "val"
            if (r["split"] != split or r["wnid"] != mapping[r["class_id"]]
                    or not (grouped or flat_val) or p.is_absolute() or ".." in p.parts
                    or not re.fullmatch(r"[0-9a-f]{64}", r["sha256"])
                    or r.get("source_filename", p.name) != p.name):
                raise ValueError(f"Class/split mapping mismatch: {r}")
            path = safe_path(root, r["path"]) if check_sources else None
            if r["path"] in seen_paths or r["sha256"] in seen_hashes:
                raise ValueError("Duplicate path/content within or across real splits")
            if check_sources and (not path.is_file() or (verify_hashes and sha256(path) != r["sha256"])):
                raise ValueError(f"Missing/modified real file: {path}")
            seen_paths.add(r["path"])
            seen_hashes.add(r["sha256"])


def prepare_manifests(root, output, class_index_json, dataset_version, train_per_class=100,
                      val_per_class=10, seed=42, selected_class_ids=None, val_solution_csv=None):
    """Persist a subset once. Reuse verifies bytes and refuses changed settings.

    Read original train/WNID and either val/WNID or flat val with LOC_val_solution.csv.
    No image is moved, copied or extracted into a new dataset structure.
    """
    root, output = Path(root), Path(output)
    mapping = canonical_mapping(class_index_json)
    all_wnids = {r["wnid"] for r in mapping}
    train_folders = {p.name for p in (root / "train").iterdir() if p.is_dir()}
    if train_folders != all_wnids:
        raise ValueError("train must contain exactly the canonical 1000 WNID directories")
    val_folders = {p.name for p in (root / "val").iterdir() if p.is_dir()}
    flat_val = not val_folders
    validation_groups = None
    if flat_val:
        val_solution_csv = val_solution_csv or ancillary_file(root, "LOC_val_solution.csv")
        if val_solution_csv is None:
            raise ValueError("Flat validation requires LOC_val_solution.csv")
        validation_groups = flat_validation_files(root, val_solution_csv, mapping)
    elif val_folders != all_wnids:
        raise ValueError("val must contain exactly the canonical 1000 WNID directories or be flat with CSV labels")
    if selected_class_ids is not None:
        selected = set(selected_class_ids)
        if not selected or not selected <= set(range(1000)):
            raise ValueError("Invalid original class IDs")
        mapping = [r for r in mapping if r["class_id"] in selected]
    settings = {"dataset_version": dataset_version, "seed": seed,
                "algorithm": "python.random.Random.sample; sorted WNIDs and relative POSIX paths",
                "train_per_class": train_per_class, "val_per_class": val_per_class,
                "class_ids": [r["class_id"] for r in mapping],
                "canonical_index_sha256": sha256(class_index_json), "preprocess": PREPROCESS}
    if flat_val:
        settings["validation_layout"] = "flat_csv"
        settings["validation_labels_sha256"] = sha256(val_solution_csv)
    if not dataset_version:
        raise ValueError("Record the actual dataset release/source in dataset_version")
    metadata_file = output / "dataset_metadata.json"
    reused = metadata_file.exists()
    if reused:
        meta = read_json(metadata_file)
        if meta["settings"] != settings or read_json(output / "class_mapping.json") != mapping:
            raise ValueError("Existing manifest configuration differs; choose a different output directory")
        for name, digest in meta["manifest_sha256"].items():
            if sha256(output / name) != digest:
                raise ValueError(f"Modified manifest: {name}")
        train = read_jsonl(output / MANIFEST_NAMES[0])
        val = read_jsonl(output / MANIFEST_NAMES[1])
    else:
        # Metadata is the transaction commit. An interrupted creation may be retried,
        # but committed manifests are never silently resampled or repaired.
        rows = {}
        for split, count, split_seed in [("train", train_per_class, seed), ("val", val_per_class, seed + 1)]:
            rng = random.Random(split_seed)
            rows[split] = []
            for m in mapping:
                candidates = validation_groups[m["wnid"]] if split == "val" and flat_val else (
                    p for p in (root / split / m["wnid"]).rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
                files = sorted(candidates, key=lambda p: p.relative_to(root).as_posix())
                if len(files) < count:
                    raise ValueError(f"Not enough {split} images: {m['wnid']}")
                for p in sorted(rng.sample(files, count)):
                    # The official U-ViT derives training classes from filename prefixes.
                    if split == "train" and p.name.split("_")[0] != m["wnid"]:
                        raise ValueError(f"Filename disagrees with official U-ViT mapping: {p}")
                    rows[split].append({"path": p.relative_to(root).as_posix(), "split": split,
                                        "class_id": m["class_id"], "wnid": m["wnid"], "sha256": sha256(p),
                                        "source_filename": p.name})
        train, val = rows["train"], rows["val"]
        # Source bytes have just been hashed above; avoid reading the selected
        # ~110k original images several times on initial creation.
        verify_rows(root, train, val, mapping, (train_per_class, val_per_class), verify_hashes=False)
        write_jsonl(output / MANIFEST_NAMES[0], train)
        write_jsonl(output / MANIFEST_NAMES[1], val)
        write_json(output / "class_mapping.json", mapping)
        index_copy = output / "canonical_class_index.json"
        atomic_write(index_copy, lambda f: f.write(Path(class_index_json).read_bytes()))
        meta = {"settings": settings, "split_seeds": {"train": seed, "val": seed + 1},
                "manifest_sha256": {n: sha256(output / n) for n in MANIFEST_NAMES[:3] + ["canonical_class_index.json"]},
                "source_provenance": {"dataset_version": dataset_version,
                    "validation_layout": "flat_csv" if flat_val else "class_folders",
                    "source_reference": IMAGENET_URL if flat_val else None,
                    "validation_labels_filename": Path(val_solution_csv).name if flat_val else None,
                    "validation_labels_sha256": sha256(val_solution_csv) if flat_val else None,
                    "class_mapping": "original U-ViT sorted WNIDs, zero-based IDs"}}
        write_json(metadata_file, meta)
    if reused:
        verify_rows(root, train, val, mapping, (train_per_class, val_per_class))
    return train, val, mapping, meta


class RealDataset(Dataset):
    def __init__(self, root, rows):
        self.root, self.rows = root, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return normalize_uint8(real_uint8(safe_path(self.root, row["path"]))), row["class_id"]


class PairedDataset(Dataset):
    """A deterministic fake of the SAME class for every real image each epoch."""
    def __init__(self, real, fake, epoch, seed=42):
        self.real, self.fake = real, fake
        pools, real_indices = defaultdict(list), defaultdict(list)
        for i, c in enumerate(fake.classes):
            pools[int(c)].append(i)
        for i, row in enumerate(real.rows):
            real_indices[row["class_id"]].append(i)
        self.matches = np.empty(len(real), dtype=np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        for c, indices in sorted(real_indices.items()):
            if not pools[c]:
                raise ValueError(f"No fake samples for class {c}")
            # Cycle shuffled pools so reuse is balanced, with no unused fake when n_real>=n_fake.
            matched = []
            while len(matched) < len(indices):
                matched.extend(rng.permutation(pools[c]).tolist())
            self.matches[indices] = matched[:len(indices)]

    def __len__(self):
        return len(self.real)

    def __getitem__(self, index):
        real, c = self.real[index]
        fake, fc = self.fake[int(self.matches[index])]
        if c != fc:
            raise ValueError("Class composition mismatch")
        return real, fake, c

    def reuse_stats(self):
        uses = np.bincount(self.matches, minlength=len(self.fake))
        return {"unique_real": len(self.real), "unique_fake": int((uses > 0).sum()),
                "available_fake": len(uses), "fake_reuse_mean": float(uses.mean()),
                "fake_reuse_min": int(uses.min()), "fake_reuse_max": int(uses.max()),
                "fake_use_count_histogram": {str(k): int(v) for k, v in Counter(uses.tolist()).items()}}
