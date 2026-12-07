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
        meta = read_json(self.cache / "metadata.json")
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
