"""Synthetic CPU integration run. No pretrained weights or ImageNet metrics."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .common import read_json, write_json
from .config import training_defaults
from .data import RealDataset, prepare_manifests
from .discriminator import Discriminator
from .fake_cache import (FakeDataset, cache_header, prepare_cache, sample_plan,
                         save_shard, shard_plan, validate_cache)
from .real_cache import CachedRealDataset, prepare_real_cache, verify_real_cache
from .training import load_checkpoint, train_discriminator


def run_synthetic_smoke(output):
    """Exercise manifests/caches, optimizer steps and relocated checkpoint loading."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Synthetic smoke output already exists; choose an empty directory")
    torch.set_num_threads(1)
    root = output / "synthetic_images"
    index = {str(c): [f"n{c:08d}", f"synthetic_{c}"] for c in range(1000)}
    index_path = output / "class_index.json"
    write_json(index_path, index)
    rng = np.random.default_rng(42)
    for split, count in (("train", 3), ("val", 1)):
        for c in range(1000):
            directory = root / split / index[str(c)][0]
            directory.mkdir(parents=True)
            if c in (2, 9):
                for i in range(count):
                    Image.fromarray(rng.integers(0, 256, (81, 103, 3), dtype=np.uint8)).save(directory / f"{index[str(c)][0]}_{i}.png")
    rows, val, _, _ = prepare_manifests(root, output / "manifests", index_path,
        "SYNTHETIC_TEST_ONLY", train_per_class=3, val_per_class=1, selected_class_ids=[2, 9])
    real_sets = []
    for name, split_rows in (("train", rows), ("val", val)):
        cache = output / "real_cache" / name
        prepare_real_cache(root, split_rows, cache)
        ds = CachedRealDataset(root, split_rows, cache)
        verify_real_cache(ds)
        real_sets.append(ds)
    header = cache_header(sample_plan([2, 9], 2, 1), {"synthetic": True}, {"synthetic": True})
    cache = output / "fake_cache"
    prepare_cache(cache, header)
    for name, group in shard_plan(header["plan"], header["shard_size"]):
        images = rng.integers(0, 256, (len(group), 3, 64, 64), dtype=np.uint8)
        save_shard(cache / name, group, images, header)
    validate_cache(cache, header)
    ft, fv = (FakeDataset(cache, split, header) for split in ("train", "validation"))
    h = training_defaults("SMOKE")
    h.update(real_batch_size=2, max_steps=2, epochs=1, checkpoint_every_steps=1)
    rt, rv = real_sets
    provenance = {"dataset": "SYNTHETIC_TEST_ONLY", "purpose": "CPU integration; no research results"}
    run = output / "run"
    train_discriminator(rt, ft, rv, fv, run, h, provenance, device="cpu", stop_after_steps=1)
    _, history = train_discriminator(rt, ft, rv, fv, run, h, provenance, device="cpu",
                                     resume=run / "checkpoints/discriminator_last.pt")
    model = Discriminator()
    state = load_checkpoint(run / "checkpoints/discriminator_best.pt", model, device="cpu",
                            expected_provenance=provenance, expected_hyperparameters=h)
    assert state["optimizer"]["state"] and state["validation_step"] == state["global_step"]
    model.eval()
    with torch.inference_mode():
        logits = model(torch.stack([rv[0][0], fv[0][0]]))
    assert logits.shape == (2,) and torch.isfinite(logits).all()
    result = dict(status="passed", synthetic_only=True, optimizer_steps=history[-1]["global_step"],
                  original_class_ids=[2, 9], checkpoint_round_trip=True,
                  exact_real_cache=True, research_metrics_produced=False)
    write_json(output / "smoke_report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run_synthetic_smoke(args.output))


if __name__ == "__main__":
    main()
