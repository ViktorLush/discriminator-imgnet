"""Small orchestration functions used directly by the Kaggle notebook."""
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

import torch

from .artifacts import export_snapshot, record_environment, restore_snapshot
from .checkpoint_store import CheckpointStore
from .common import (UVIT_COMMIT, experiment_layout, fingerprint, read_json,
                     repo_provenance, write_json)
from .data import RealDataset, prepare_canonical_manifests, prepare_manifests
from .fake_cache import (FakeDataset, cache_header, cache_identity, sample_plan,
                         validate_cache)
from .provenance import UVIT_URL, experiment_provenance, project_provenance, project_root


def snapshot(config, label, paths, with_code=False):
    root = Path(config["project_root"])
    relative = [Path(p).relative_to(root) for p in paths]
    archive = export_snapshot(root, config["export_dir"], label, relative,
                              source=project_root() if with_code else None)
    print("Download / Save Version:", archive, flush=True)
    return archive


def initialize(config, restore_archives=(), restore_updates=False):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    config["project"] = project_provenance()
    root, output = Path(config["project_root"]), Path(config["output"])
    for archive in restore_archives:
        print(restore_snapshot(archive, root, update=restore_updates))
    if config["mode"] != "SMOKE" and not (config["imagenet_root"] and config["uvit_checkpoint"]):
        raise ValueError("Set IMAGENET_ROOT and UVIT_CHECKPOINT for PILOT/FULL")
    # Effective, separately cloned upstream and class-index locations.
    if config["imagenet_root"] and config["uvit_checkpoint"]:
        config["uvit_repo"] = config["uvit_repo"] or str(root.parent / "U-ViT")
        config["class_index_json"] = config["class_index_json"] or str(Path(config["manifests_dir"]) / "imagenet_class_index.json")
    path = output / "config.json"
    if path.exists():
        old = read_json(path)
        comparable = {k: v for k, v in old.items() if k not in ("cache_header", "fake_cache")}
        new = {k: v for k, v in config.items() if k not in ("cache_header", "fake_cache")}
        if comparable != new:
            raise ValueError("Existing run configuration/revision differs; select a new OUTPUT_ROOT")
        for k in ("cache_header", "fake_cache"):
            if k in old:
                config[k] = old[k]
    write_json(path, config)
    environment = record_environment(output, project_root())
    write_json(output / "project_provenance.json", config["project"])
    print("Project:", config["project"], "CUDA devices:", torch.cuda.device_count())
    return environment


def prepare_inputs(config, allow_downloads=True):
    if not config["imagenet_root"] or not config["uvit_checkpoint"]:
        return None
    if not config["dataset_version"]:
        raise ValueError("Record actual DATASET_VERSION")
    if not Path(config["imagenet_root"]).is_dir() or not Path(config["uvit_checkpoint"]).is_file():
        raise FileNotFoundError("ImageNet/checkpoint input does not exist")
    repo = Path(config["uvit_repo"])
    if not repo.exists():
        if not allow_downloads:
            raise ValueError("Attach pinned U-ViT source or enable downloads")
        subprocess.run(["git", "clone", UVIT_URL, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", UVIT_COMMIT], check=True)
    print("Upstream:", repo_provenance(repo))
    index = Path(config["class_index_json"])
    if not index.exists():
        if not allow_downloads:
            raise ValueError("Attach official class index or enable downloads")
        index.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json", index)
    layout = experiment_layout(config["project_root"], config["mode"])
    args = (config["imagenet_root"], layout["manifests"], index, config["dataset_version"])
    if config["mode"] == "SMOKE":
        rt, rv, mapping, meta = prepare_manifests(*args, train_per_class=config["real_counts"][0],
                val_per_class=config["real_counts"][1], seed=config["canonical_real_seed"],
                selected_class_ids=config["class_ids"])
    else:
        rt, rv, mapping, meta = prepare_canonical_manifests(*args)
    prefix = "smoke" if config["mode"] == "SMOKE" else "canonical"
    snapshot(config, prefix + "_real", [layout["manifests"]], with_code=True)
    real_train, real_val = RealDataset(config["imagenet_root"], rt), RealDataset(config["imagenet_root"], rv)
    if config["use_real_cache"]:
        from .real_cache import CachedRealDataset, prepare_real_cache, verify_real_cache
        datasets = []
        for split, rows in (("train", rt), ("val", rv)):
            cache = layout["real_cache"] / split
            prepare_real_cache(config["imagenet_root"], rows, cache)
            dataset = CachedRealDataset(config["imagenet_root"], rows, cache)
            print(verify_real_cache(dataset, config["real_cache_verify_count"]))
            datasets.append(dataset)
        real_train, real_val = datasets
        if config["export_real_cache"]:
            snapshot(config, prefix + "_real_uint8", [layout["real_cache"]])
    if torch.cuda.device_count() < len(config["generation_gpus"]):
        raise RuntimeError("PILOT/FULL require two CUDA GPUs; SMOKE with real inputs requires one")
    return real_train, real_val


def visualize_reals(config, real):
    from .diagnostics import image_grid
    rows = real.rows
    classes = sorted({r["class_id"] for r in rows})
    chosen = classes[::max(1, len(classes) // 32)][:32]
    indices = [next(i for i, r in enumerate(rows) if r["class_id"] == c) for c in chosen]
    images = [real[i][0].add(1).mul(127.5).round().numpy().astype("uint8") for i in indices]
    path = Path(config["output"]) / "figures/real_samples.png"
    image_grid(images, [f"real | class {c}" for c in chosen], path)
    return path


def generation_action(config, action):
    path = Path(config["output"]) / "config.json"
    write_json(path, config)
    subprocess.run([sys.executable, "-m", "discriminator_imgnet.generate_fake", "--config", str(path),
                    "--action", action, "--batch-size", str(config["generation_batch_size"])], check=True,
                   env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8"))


def generate_cache(config, acceptable, review_note):
    if not acceptable or not review_note.strip():
        raise ValueError("Inspect preview images and record quality review before bulk generation")
    output = Path(config["output"])
    preview = read_json(output / "preview.json")
    write_json(output / "quality_review.json", dict(acceptable=True, preview_session=preview["session"],
        note=review_note.strip(), variant=f"em{config['sampler']['steps']}_{config['generation_precision']}"))
    header = cache_header(sample_plan(config["class_ids"], *config["fake_counts"], seed=config["seed"]),
                          config["sampler"], preview["uvit"], config["shard_size"])
    layout = experiment_layout(config["project_root"], config["mode"])
    root = layout["fake_base"] / fingerprint(cache_identity(header))[:20]
    config.update(fake_cache=str(root), cache_header=header)
    generation_action(config, "generate")
    print(validate_cache(root, header))
    return FakeDataset(root, "train", header), FakeDataset(root, "validation", header)


def train(config, real_train, fake_train, real_val, fake_val, environment, auto_resume=True):
    from .training import train_discriminator
    output = Path(config["output"])
    # Verify live source again, rather than trusting only the setup-time check.
    if project_provenance() != config["project"]:
        raise ValueError("Project revision changed during experiment")
    provenance = experiment_provenance(config, config["cache_header"], environment)
    provenance_path = output / "experiment_provenance.json"
    if provenance_path.exists() and read_json(provenance_path) != provenance:
        raise ValueError("Existing experiment provenance differs; choose a new OUTPUT_ROOT")
    write_json(provenance_path, provenance)
    store = CheckpointStore(output / "checkpoints")
    if auto_resume:
        store.recover()
    last = output / "checkpoints/discriminator_last.pt"
    def checkpoint_export():
        store.recover()
        return snapshot(config, config["mode"].lower() + "_run", [output, Path(config["manifests_dir"])], with_code=True)
    model, history = train_discriminator(real_train, fake_train, real_val, fake_val, output,
        config["training"], provenance, device="cuda:0",
        resume=last if auto_resume and last.exists() else None, export_callback=checkpoint_export)
    from .diagnostics import training_figures
    training_figures(output)
    checkpoint_export()
    return model, history


def export_all(config):
    paths = [Path(config["output"]), Path(config["manifests_dir"])]
    archives = [snapshot(config, config["mode"].lower() + "_run", paths, with_code=True)]
    if config.get("fake_cache"):
        cache = Path(config["fake_cache"])
        archives.append(snapshot(config, "fake_" + cache.name, [cache]))
    return archives
