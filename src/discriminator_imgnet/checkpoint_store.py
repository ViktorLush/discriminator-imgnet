"""Atomic checkpoint index is the commit; last/best .pt files are repairable aliases."""
from pathlib import Path
import uuid

import torch

from .common import atomic_write, read_json, sha256, write_json


class CheckpointStore:
    def __init__(self, root, alias_prefix="discriminator"):
        self.root = Path(root)
        self.index = self.root / "checkpoint_index.json"
        self.alias_prefix = alias_prefix

    def recover(self):
        if not self.index.exists():
            return None
        index = read_json(self.index)
        for key in ("last", "best"):
            record = index.get(key)
            if record is None:
                continue
            source = self.root / record["file"]
            if not source.is_file() or sha256(source) != record["sha256"]:
                raise ValueError(f"Committed checkpoint is missing/corrupt: {source}")
            alias = self.root / f"{self.alias_prefix}_{key}.pt"
            if not alias.exists() or sha256(alias) != record["sha256"]:
                atomic_write(alias, lambda f, p=source: f.write(p.read_bytes()))
        return index

    def commit(self, payload, is_best=False, crash_hook=None):
        hook = crash_hook or (lambda stage: None)
        previous = self.recover() or {"last": None, "best": None}
        relative = f"transactions/step_{payload['global_step']:09d}_{uuid.uuid4().hex}.pt"
        path = self.root / relative
        atomic_write(path, lambda f: torch.save(payload, f))
        record = {"file": relative, "sha256": sha256(path), "global_step": payload["global_step"],
                  "validation_step": payload.get("validation_step")}
        hook("after_generation")
        if is_best and (payload.get("validation_step") != payload["global_step"]
                        or payload.get("validation_metrics") is None):
            raise ValueError("Best checkpoint must have metrics for these exact weights")
        index = {"format_version": 1, "last": record, "best": record if is_best else previous["best"]}
        write_json(self.index, index)
        hook("after_index")
        # A crash at either alias write is harmless: recover() follows the index.
        for key in ("last", "best"):
            if index[key] is not None:
                source = self.root / index[key]["file"]
                atomic_write(self.root / f"{self.alias_prefix}_{key}.pt", lambda f, p=source: f.write(p.read_bytes()))
            hook(f"after_{key}_alias")
        retained = {r["file"] for r in (index["last"], index["best"]) if r is not None}
        for old in (self.root / "transactions").glob("*.pt"):
            if old.relative_to(self.root).as_posix() not in retained:
                old.unlink()
        return index
