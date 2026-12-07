"""Persist concrete, class-stratified training diagnostics without changing training."""
import random

from torch.utils.data import Subset

from .common import fingerprint, read_json, write_json


def diagnostic_subsets(real, fake, path, seed=42, real_per_class=10, fake_per_class=4):
    if real_per_class < 1 or fake_per_class < 1:
        raise ValueError("Diagnostic counts must be positive")
    records = {"real": [{"class_id": r["class_id"], "path": r["path"], "sha256": r["sha256"]}
                        for r in real.rows],
               "fake": [{"class_id": int(c), "sample_id": sid}
                        for c, sid in zip(fake.classes, fake.sample_ids)]}
    selected, membership = {}, {}
    for offset, (split, count) in enumerate((("real", real_per_class), ("fake", fake_per_class))):
        groups = {}
        for i, row in enumerate(records[split]):
            groups.setdefault(row["class_id"], []).append(i)
        rng = random.Random(seed + offset)
        indices = []
        # Equal count in each class, capped by the smallest available class.
        cap = min(count, min(map(len, groups.values())))
        for c in sorted(groups):
            candidates = sorted(groups[c], key=lambda i: str(records[split][i]))
            indices.extend(sorted(rng.sample(candidates, cap)))
        selected[split] = Subset(real if split == "real" else fake, indices)
        membership[split] = [records[split][i] for i in indices]
    manifest = {"format_version": 1, "scope": "fixed_class_stratified_train_diagnostic_subset",
                "seed": seed, "fake_selection_seed": seed + 1,
                "requested_real_per_class": real_per_class, "requested_fake_per_class": fake_per_class,
                "training_dataset_fingerprints": {k: fingerprint(v) for k, v in records.items()},
                "membership": membership}
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Diagnostic subset differs from the persisted run membership")
    if not path.exists():
        write_json(path, manifest)
    return selected["real"], selected["fake"], fingerprint(manifest)
