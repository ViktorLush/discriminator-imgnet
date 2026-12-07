"""Packaging, notebook orchestration and review regression checks."""
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

import nbformat
import numpy as np
import pytest
import torch

from .test_pipeline import ROOT, toy
from discriminator_imgnet import generate_fake
from discriminator_imgnet.artifacts import export_snapshot, restore_snapshot
from discriminator_imgnet.checkpoint_store import CheckpointStore
from discriminator_imgnet.common import read_json, sha256, write_json
from discriminator_imgnet.config import ExperimentConfig, training_defaults
from discriminator_imgnet.data import RealDataset
from discriminator_imgnet.discriminator import Discriminator
from discriminator_imgnet.evaluation_subset import diagnostic_subsets
from discriminator_imgnet.fake_cache import (FakeDataset, prepare_cache, sample_plan,
    save_shard, shard_plan, validate_cache)
from discriminator_imgnet.training import load_checkpoint, train_discriminator


def datasets(toy):
    return (RealDataset(toy["root"], toy["train"]), FakeDataset(toy["cache"], "train", toy["header"]),
            RealDataset(toy["root"], toy["val"]), FakeDataset(toy["cache"], "validation", toy["header"]))


def test_installed_package_imports_from_unrelated_directory(tmp_path):
    result = subprocess.run([sys.executable, "-c",
        "import discriminator_imgnet, ml_collections; from discriminator_imgnet.discriminator import Discriminator; "
        "print(discriminator_imgnet.__file__); assert sum(p.numel() for p in Discriminator().parameters()) == 389633"],
        cwd=tmp_path, capture_output=True, text=True, check=True)
    assert str(ROOT / "src/discriminator_imgnet") in result.stdout
    assert importlib.metadata.version("discriminator-imgnet") == "0.1.0"
    import ml_collections  # declared runtime dependency, never silently skipped
    assert ml_collections.ConfigDict({"installed": True}).installed


def test_worker_module_entry_and_spawn_command(tmp_path, monkeypatch):
    result = subprocess.run([sys.executable, "-m", "discriminator_imgnet.generate_fake", "--help"],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "--worker" in result.stdout and "--precision" in result.stdout
    commands = []
    class Finished:
        returncode = 0
        def poll(self): return 0
        def wait(self, timeout=None): return 0
    def popen(command, **kwargs):
        commands.append(command)
        return Finished()
    monkeypatch.setattr(generate_fake.subprocess, "Popen", popen)
    generate_fake.run_workers(tmp_path / "unused.json", "generate", [0, 1], 8, tmp_path / "session")
    assert len(commands) == 2
    assert all(c[:3] == [sys.executable, "-m", "discriminator_imgnet.generate_fake"] for c in commands)


def test_notebook_is_readable_repository_orchestration_and_pins_research_revision():
    nb = nbformat.read(ROOT / "notebooks/discriminator_pretraining.ipynb", as_version=4)
    source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    for forbidden in ("EMBEDDED_SOURCE", "b85decode", "zlib", "sys.path", "class Discriminator", "def train_discriminator"):
        assert forbidden not in source
    assert "https://github.com/ViktorLush/discriminator-imgnet.git" in source
    assert "GIT_REVISION" in source and 'git("rev-parse", "HEAD")' in source
    assert "from discriminator_imgnet" in source and '"pip", "install", "-e"' in source
    setup = next(c.source for c in nb.cells if c.cell_type == "code")
    # Fail before any network operation when a research run has no concrete SHA.
    with pytest.raises(ValueError, match="40-character"):
        exec(setup.replace('MODE = "SMOKE"', 'MODE = "PILOT"'), {})
    assert not (ROOT / "build_notebook.py").exists()


def test_mode_defaults_and_shared_canonical_seed(tmp_path):
    configs = {mode: ExperimentConfig(mode=mode, output_root=str(tmp_path), seed=7).resolve()
               for mode in ("SMOKE", "PILOT", "FULL")}
    assert configs["PILOT"]["manifests_dir"] == configs["FULL"]["manifests_dir"]
    assert all(c["canonical_real_seed"] == 42 for c in configs.values())
    assert configs["PILOT"]["fake_counts"] == [4, 2] and configs["FULL"]["fake_counts"] == [16, 4]
    assert configs["FULL"]["training"]["diagnostic_real_per_class"] == 10
    assert configs["FULL"]["training"]["diagnostic_fake_per_class"] == 4
    with pytest.raises(ValueError, match="250..500"):
        ExperimentConfig(mode="PILOT", training={"max_steps": 20}).resolve()
    with pytest.raises(ValueError, match="Unknown training"):
        ExperimentConfig(training={"typo": 1}).resolve()


def test_diagnostic_membership_fixed_stratified_and_run_isolation(toy, tmp_path, monkeypatch):
    rt, ft, rv, fv = datasets(toy)
    membership = tmp_path / "diagnostic.json"
    a, b, digest = diagnostic_subsets(rt, ft, membership, real_per_class=2, fake_per_class=1)
    assert len(a) == 4 and len(b) == 2
    assert [a[i][1] for i in range(len(a))] == [2, 2, 9, 9]
    assert diagnostic_subsets(rt, ft, membership, real_per_class=2, fake_per_class=1)[2] == digest
    with pytest.raises(ValueError, match="membership"):
        diagnostic_subsets(rt, ft, membership, seed=7, real_per_class=2, fake_per_class=1)
    original = Discriminator.forward
    optimizer_modes = []
    def checked_forward(self, images):
        if torch.is_grad_enabled():
            optimizer_modes.append(self.training)
        return original(self, images)
    monkeypatch.setattr(Discriminator, "forward", checked_forward)
    h = training_defaults("SMOKE")
    h.update(real_batch_size=3, diagnostic_real_per_class=1, diagnostic_fake_per_class=1)
    output = tmp_path / "run"
    _, history = train_discriminator(rt, ft, rv, fv, output, h, {}, device="cpu")
    assert optimizer_modes == [True, True]  # validation between optimizer steps
    assert len(rt) == 10 and len(ft) == 6  # original training set intact
    assert all(r["train"]["real_count"] == r["train"]["fake_count"] == 2 for r in history)
    assert all(r["validation"]["real_count"] == 4 for r in history)
    assert all(r["train_scope"] == "fixed_class_stratified_train_diagnostic_subset" for r in history)
    with pytest.raises(ValueError, match="already contains training results"):
        train_discriminator(rt, ft, rv, fv, output, h, {}, device="cpu", resume=None)
    # State dictionaries contain no serialized old top-level module references.
    moved = tmp_path / "moved_run"
    shutil.copytree(output, moved)
    loaded = Discriminator()
    state = load_checkpoint(moved / "checkpoints/discriminator_best.pt", loaded, expected_provenance={})
    assert state["optimizer"]["state"]
    assert state["validation_step"] == state["global_step"]
    assert state["validation_metrics"]["bce"] == min(r["validation"]["bce"] for r in history)


def test_sequential_snapshots_extend_cache_and_advance_checkpoints(toy, tmp_path, monkeypatch):
    root = toy["cache"].parent
    exports = tmp_path.parent / (tmp_path.name + "_snapshots")
    restored = tmp_path.parent / (tmp_path.name + "_restore")
    store = CheckpointStore(root / "run/checkpoints")
    def payload(step):
        return dict(global_step=step, validation_step=step, validation_metrics={"bce": 1 / step},
                    model={"x": torch.tensor([step])}, optimizer={"moment": torch.tensor([step + 100])})
    store.commit(payload(1), is_best=True)
    path = export_snapshot(root, exports, "state", ["fake_cache", "run"])
    first = exports / "first.zip"
    shutil.copy2(path, first)
    restore_snapshot(first, restored)
    full = dict(toy["header"], plan=sample_plan([2, 9], 5, 3))
    prepare_cache(toy["cache"], full)
    rng = np.random.default_rng(42)
    for name, rows in shard_plan(full["plan"], full["shard_size"]):
        if not (toy["cache"] / name).exists():
            save_shard(toy["cache"] / name, rows, rng.integers(0, 256, (len(rows), 3, 64, 64), dtype=np.uint8), full)
    store.commit(payload(2), is_best=True)
    write_json(root / "run/metrics/history.json", {"step": 2})
    second = export_snapshot(root, exports, "state", ["fake_cache", "run"])
    with pytest.raises(ValueError, match="explicit update"):
        restore_snapshot(second, restored)
    from discriminator_imgnet import artifacts
    original_write = artifacts.atomic_write
    def interrupted_write(path, writer):
        if Path(path).name == "discriminator_best.pt":
            raise RuntimeError("simulated restore interruption")
        return original_write(path, writer)
    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "atomic_write", interrupted_write)
        with pytest.raises(RuntimeError, match="restore interruption"):
            restore_snapshot(second, restored, update=True)
    assert (restored / ".snapshot_state/state.pending.json").exists()
    assert restore_snapshot(second, restored, update=True)["advanced"]
    assert not (restored / ".snapshot_state/state.pending.json").exists()
    assert validate_cache(restored / "fake_cache", full)["complete"] == 16
    CheckpointStore(restored / "run/checkpoints").recover()
    for name in ("last", "best"):
        state = torch.load(restored / f"run/checkpoints/discriminator_{name}.pt", weights_only=False)
        assert state["global_step"] == state["validation_step"] == 2
        assert state["optimizer"]["moment"].item() == 102
    with pytest.raises(ValueError, match="compatible newer lineage"):
        restore_snapshot(first, restored, update=True)
    # Same export lineage cannot silently switch checkpoint/sampler identity.
    metadata = read_json(toy["cache"] / "metadata.json")
    metadata["sampler"]["steps"] = 100
    write_json(toy["cache"] / "metadata.json", metadata)
    third = export_snapshot(root, exports, "state", ["fake_cache", "run"])
    with pytest.raises(ValueError, match="Incompatible fake cache identity"):
        restore_snapshot(third, restored, update=True)


def test_generation_identity_ignores_docs_and_training_code(toy, monkeypatch):
    from discriminator_imgnet import fake_cache
    original = fake_cache.sha256
    calls = []
    def tracked(path):
        calls.append(Path(path).name)
        return original(path)
    monkeypatch.setattr(fake_cache, "sha256", tracked)
    fake_cache.cache_header(toy["header"]["plan"], {}, {})
    assert set(calls) == {"uvit_adapter.py", "generate_fake.py", "fake_cache.py", "common.py"}
    assert "training.py" not in calls
