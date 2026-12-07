"""CPU tests use clearly synthetic images/weights; no ImageNet quality claims."""
import ast
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
from discriminator_imgnet.common import PREPROCESS, fingerprint, read_json, repo_provenance, sha256, write_json
from discriminator_imgnet.data import (PairedDataset, RealDataset, canonical_mapping, center_crop_arr,
                  normalize_uint8, prepare_manifests, verify_rows)
from discriminator_imgnet.discriminator import Discriminator
from discriminator_imgnet.fake_cache import (FakeDataset, cache_header, prepare_cache, sample_plan,
                        save_shard, shard_plan, validate_cache)
from discriminator_imgnet.training import evaluate, load_checkpoint, metrics_from_logits, train_discriminator
from discriminator_imgnet.uvit_adapter import SampleNoise, official_modules, sample

torch.set_num_threads(1)


@pytest.fixture
def toy(tmp_path):
    root = tmp_path / "images"
    index = {str(i): [f"n{i:08d}", f"synthetic_{i}"] for i in range(1000)}
    class_index = tmp_path / "class_index.json"
    write_json(class_index, index)
    # All class folders exist to exercise strict mapping. Only IDs 2 and 9 are
    # selected, so tests also catch accidental renumbering to 0 and 1.
    for split in ("train", "val"):
        for i in range(1000):
            (root / split / index[str(i)][0]).mkdir(parents=True)
    rng = np.random.default_rng(10)
    for split, count in (("train", 5), ("val", 2)):
        for c in (2, 9):
            w = index[str(c)][0]
            for i in range(count):
                image = rng.integers(0, 256, (81, 103, 3), dtype=np.uint8)
                Image.fromarray(image).save(root / split / w / f"{w}_{i}.png")
    args = dict(root=root, output=tmp_path / "manifests", class_index_json=class_index,
                dataset_version="SYNTHETIC_TEST_ONLY", train_per_class=5, val_per_class=2,
                selected_class_ids=[2, 9])
    train, val, mapping, meta = prepare_manifests(**args)
    plan = sample_plan([2, 9], train_per_class=3, val_per_class=2)
    header = cache_header(plan, {"steps": 50}, {"checkpoint": "SYNTHETIC_TEST_ONLY"}, shard_size=4)
    cache = tmp_path / "fake_cache"
    prepare_cache(cache, header)
    for name, rows in shard_plan(plan, 4):
        images = rng.integers(0, 256, (len(rows), 3, 64, 64), dtype=np.uint8)
        save_shard(cache / name, rows, images, header)
    return {"root": root, "args": args, "train": train, "val": val, "mapping": mapping,
            "meta": meta, "header": header, "cache": cache}


def test_manifest_reuse_reproducibility_and_mapping(toy, tmp_path):
    args = toy["args"]
    first_bytes = {p.name: p.read_bytes() for p in args["output"].iterdir()}
    prepare_manifests(**args)
    assert first_bytes == {p.name: p.read_bytes() for p in args["output"].iterdir()}
    train2, val2, _, _ = prepare_manifests(**dict(args, output=tmp_path / "second"))
    assert toy["train"] == train2 and toy["val"] == val2
    assert {r["class_id"] for r in train2} == {2, 9}
    assert len({r["sha256"] for r in train2 + val2}) == len(train2 + val2)
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_manifests(**dict(args, seed=7))


def test_manifest_tamper_and_mapping_rejected(toy):
    index = read_json(toy["args"]["class_index_json"])
    index["0"], index["1"] = index["1"], index["0"]
    write_json(toy["args"]["class_index_json"], index)
    with pytest.raises(ValueError, match="conditioning"):
        canonical_mapping(toy["args"]["class_index_json"])


def test_source_corruption_rejected(toy):
    p = toy["root"] / toy["train"][0]["path"]
    p.write_bytes(p.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="modified"):
        prepare_manifests(**toy["args"])


def test_real_cross_split_content_duplicate_rejected(toy):
    import copy
    val = copy.deepcopy(toy["val"])
    val[0]["sha256"] = toy["train"][0]["sha256"]
    with pytest.raises(ValueError, match="Duplicate"):
        verify_rows(toy["root"], toy["train"], val, toy["mapping"], (5, 2), verify_hashes=False)


def test_sample_ids_and_worker_partitions():
    full = sample_plan(range(1000), 16, 4)
    pilot = sample_plan(range(1000), 4, 2)
    assert len(full) == 20_000 and len({r["seed"] for r in full}) == 20_000
    lookup = {r["sample_id"]: r for r in full}
    assert all(lookup[r["sample_id"]] == r for r in pilot)
    shards = shard_plan(full)
    partitions = [[row["sample_id"] for i, (_, rows) in enumerate(shards) if i % 2 == rank for row in rows]
                  for rank in (0, 1)]
    assert not set(partitions[0]) & set(partitions[1])
    assert set(partitions[0] + partitions[1]) == set(lookup)


def test_cache_resume_corruption_and_orphan_recovery(toy):
    root, header = toy["cache"], toy["header"]
    validate_cache(root, header)
    paths = list(root.glob("*/*.npz"))
    hashes = {p: sha256(p) for p in paths}
    paths[0].with_suffix(".npz.json").unlink()
    assert validate_cache(root, header)["complete"] == len(header["plan"])
    assert hashes == {p: sha256(p) for p in paths}
    assert paths[0].with_suffix(".npz.json").exists()
    paths[0].write_bytes(paths[0].read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        validate_cache(root, header)


def test_matched_batches_reuse_and_input_range(toy):
    real = RealDataset(toy["root"], toy["train"])
    fake = FakeDataset(toy["cache"], "train", toy["header"])
    pairs = PairedDataset(real, fake, 0)
    for i in range(len(pairs)):
        r, f, c = pairs[i]
        assert r.shape == f.shape == (3, 64, 64)
        assert r.dtype == f.dtype == torch.float32
        assert -1 <= r.min() <= r.max() <= 1
        assert -1 <= f.min() <= f.max() <= 1
        assert c == int(fake.classes[pairs.matches[i]])
    assert pairs.reuse_stats()["unique_real"] == 10
    assert pairs.reuse_stats()["unique_fake"] == 6
    assert pairs.reuse_stats()["fake_reuse_max"] == 2
    np.testing.assert_array_equal(pairs.matches, PairedDataset(real, fake, 0).matches)


def test_equal_prior_metrics_and_raw_logits():
    r, f = np.array([3., 1., -1.]), np.array([-2.])
    metrics = metrics_from_logits(r, f)
    manual = .5 * torch.nn.functional.softplus(-torch.tensor(r)).mean()
    manual += .5 * torch.nn.functional.softplus(torch.tensor(f)).mean()
    assert metrics["bce"] == pytest.approx(float(manual))
    assert metrics_from_logits(r, np.tile(f, 10))["bce"] == pytest.approx(metrics["bce"])
    model = Discriminator()
    assert not any(isinstance(layer, torch.nn.Sigmoid) for layer in model.modules())
    logits = model(torch.randn(4, 3, 64, 64))
    assert logits.shape == (4,)
    torch.nn.BCEWithLogitsLoss()(logits, torch.tensor([1., 1., 0., 0.])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_sample_noise_is_batch_independent():
    a = SampleNoise([42, 43])
    b = [SampleNoise([42]), SampleNoise([43])]
    for _ in range(5):
        combined = a.randn_like(torch.empty(2, 3, 8, 8))
        separate = torch.cat([rng.randn_like(torch.empty(1, 3, 8, 8)) for rng in b])
        torch.testing.assert_close(combined, separate, rtol=0, atol=0)


def official_repo():
    candidate = Path(os.environ.get("UVIT_REPO", ROOT / "U-ViT"))
    if not (candidate / "sde.py").is_file():
        pytest.skip("Official U-ViT not attached; sampler source test requires it")
    return candidate


def test_em_matches_original_and_batch_independence():
    _, sde, _, solver = official_modules(official_repo())
    class NoiseNet(torch.nn.Module):
        def forward(self, x, t, y):
            return x.tanh() * .1
    score = sde.ScoreModel(NoiseNet(), "noise_pred", sde.VPSDE())
    torch.manual_seed(42)
    x_init = torch.randn(1, 3, 64, 64)
    original = sde.euler_maruyama(sde.ReverseSDE(score), x_init, 5, y=torch.tensor([2]))
    adapted = sample(score, sde, solver, [2], [42], "cpu", steps=5)
    torch.testing.assert_close(original, adapted, rtol=0, atol=0)
    batched = sample(score, sde, solver, [2, 9], [42, 43], "cpu", steps=5)
    torch.testing.assert_close(batched[:1], adapted, rtol=0, atol=0)
    dpm = sample(score, sde, solver, [2], [42], "cpu", steps=5, algorithm="dpm_solver")
    assert dpm.shape == original.shape and torch.isfinite(dpm).all()


def test_original_preprocess_and_uvit_forward():
    repo = official_repo()
    # Extract the exact upstream helper without importing torchvision/fid dependencies.
    source = ast.parse((repo / "datasets.py").read_text())
    fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "center_crop_arr")
    namespace = {"np": np, "Image": Image}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "upstream_crop", "exec"), namespace)
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (320, 271, 3), dtype=np.uint8))
    np.testing.assert_array_equal(center_crop_arr(image), namespace["center_crop_arr"](image, 64))
    architecture, _, config, _ = official_modules(repo)
    kwargs = config.get_config().nnet.to_dict()
    assert {k: kwargs[k] for k in ("img_size", "patch_size", "embed_dim", "depth", "num_heads", "num_classes")} == {
        "img_size": 64, "patch_size": 4, "embed_dim": 768, "depth": 16, "num_heads": 12, "num_classes": 1000}
    # Tiny synthetic state only verifies API/strict loading, not the released weights.
    tiny = architecture.UViT(img_size=64, patch_size=4, embed_dim=24, depth=2, num_heads=3, num_classes=1000)
    tiny.eval().requires_grad_(False)
    with torch.inference_mode():
        output = tiny(torch.zeros(1, 3, 64, 64), torch.tensor([999.]), torch.tensor([2]))
    assert output.shape == (1, 3, 64, 64)
    broken = dict(tiny.state_dict())
    broken.pop(next(iter(broken)))
    with pytest.raises(RuntimeError, match="Missing key"):
        tiny.load_state_dict(broken, strict=True)
    repo_provenance(repo)


def test_training_checkpoint_and_exact_mid_epoch_resume(toy, tmp_path):
    rt, rv = (RealDataset(toy["root"], toy[s]) for s in ("train", "val"))
    ft, fv = (FakeDataset(toy["cache"], s, toy["header"]) for s in ("train", "validation"))
    h = {"seed": 42, "learning_rate": 2e-4, "weight_decay": 1e-4, "epochs": 2,
         "real_batch_size": 3, "gradient_clip": 5., "patience": 2, "num_workers": 0,
         "checkpoint_every_steps": 2}
    provenance = {"dataset": "SYNTHETIC_TEST_ONLY", "fake": toy["header"], "preprocess": PREPROCESS}
    full, history = train_discriminator(rt, ft, rv, fv, tmp_path / "full", h, provenance, device="cpu")
    resumed_dir = tmp_path / "resumed"
    train_discriminator(rt, ft, rv, fv, resumed_dir, h, provenance, device="cpu", stop_after_steps=1)
    resume = resumed_dir / "checkpoints" / "discriminator_last.pt"
    state = torch.load(resume, weights_only=False)
    assert state["next_batch"] == 1 and state["global_step"] == 1 and not state["complete_epoch"]
    resumed, history2 = train_discriminator(rt, ft, rv, fv, resumed_dir, h, provenance, device="cpu", resume=resume)
    for p, q in zip(full.parameters(), resumed.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    for filename in ("discriminator_best.pt", "discriminator_last.pt"):
        a = torch.load(tmp_path / "full" / "checkpoints" / filename, weights_only=False)
        b = torch.load(resumed_dir / "checkpoints" / filename, weights_only=False)
        assert a["global_step"] == b["global_step"]
        for key in a["model"]:
            torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
        for i in a["optimizer"]["state"]:
            for key, value in a["optimizer"]["state"][i].items():
                torch.testing.assert_close(value, b["optimizer"]["state"][i][key], rtol=0, atol=0)
    assert history[0]["reuse"]["unique_real"] == 10
    assert history[-1]["global_step"] == 8
    assert history[0]["optimizer_steps"] == 4  # partial final batch retained
    with pytest.raises(ValueError, match="provenance"):
        load_checkpoint(resume, Discriminator(), expected_provenance={"wrong": True})
    metrics, _ = evaluate(resumed, rv, fv, "cpu")
    assert set(metrics["per_class"]) == {"2", "9"}
    from discriminator_imgnet.diagnostics import training_figures
    from discriminator_imgnet.artifacts import export_results
    training_figures(tmp_path / "full")
    assert len(list((tmp_path / "full" / "figures").glob("*.png"))) == 9
    result_zip, cache_zip = export_results(tmp_path / "full", ROOT)
    assert result_zip.exists() and cache_zip is None


def test_worker_failure_terminates_peer(monkeypatch, tmp_path):
    from discriminator_imgnet import generate_fake
    class Child:
        def __init__(self, fail):
            self.returncode = 1 if fail else None
            self.terminated = False
        def poll(self):
            return self.returncode
        def terminate(self):
            self.terminated, self.returncode = True, -15
        def wait(self, timeout=None):
            return self.returncode
    children = [Child(True), Child(False)]
    iterator = iter(children)
    monkeypatch.setattr(generate_fake.subprocess, "Popen", lambda *a, **k: next(iterator))
    with pytest.raises(RuntimeError, match="worker failed"):
        generate_fake.run_workers(tmp_path / "config.json", "generate", [0, 1], 8, tmp_path / "workers")
    assert children[1].terminated


def test_notebook_syntax():
    import nbformat
    path = ROOT / "notebooks/discriminator_pretraining.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"{path.name}:cell{i}", "exec")
