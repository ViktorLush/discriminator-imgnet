"""CPU regression tests for shared data, cache expansion and crash consistency."""
import copy
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from .test_pipeline import toy, ROOT, official_repo
from discriminator_imgnet.common import experiment_layout, fingerprint, read_json, sha256, write_json
from discriminator_imgnet.data import RealDataset, prepare_canonical_manifests
from discriminator_imgnet.fake_cache import (FakeDataset, cache_header, cache_identity, prepare_cache, sample_plan,
                        save_shard, shard_plan, validate_cache)
from discriminator_imgnet.real_cache import CachedRealDataset, prepare_real_cache, verify_real_cache
from discriminator_imgnet.artifacts import export_snapshot, restore_snapshot
from discriminator_imgnet.checkpoint_store import CheckpointStore
from discriminator_imgnet.training import train_discriminator
from discriminator_imgnet.uvit_adapter import QUALITY_CLASS_IDS, StableModelForward, precision_config, sample, official_modules


def test_canonical_paths_independent_of_mode_and_counts_contract(tmp_path, monkeypatch):
    pilot = experiment_layout(tmp_path, "PILOT")
    full = experiment_layout(tmp_path, "FULL")
    assert pilot["manifests"] == full["manifests"] == tmp_path / "canonical_real/manifests"
    assert pilot["real_cache"] == full["real_cache"]
    assert pilot["fake_base"] == full["fake_base"]
    assert experiment_layout(tmp_path, "SMOKE TEST")["manifests"] != full["manifests"]
    from discriminator_imgnet import data
    calls = []
    monkeypatch.setattr(data, "prepare_manifests", lambda *a, **k: calls.append((a, k)))
    for mode in ("PILOT", "FULL"):
        prepare_canonical_manifests("root", experiment_layout(tmp_path, mode)["manifests"], "index", "release")
    assert calls[0] == calls[1]
    assert calls[0][1] == dict(train_per_class=100, val_per_class=10, seed=42)


def test_incremental_pilot_full_preserves_every_saved_byte(tmp_path, monkeypatch):
    from discriminator_imgnet import generate_fake
    from types import SimpleNamespace
    root = tmp_path / "cache"
    sampler = dict(algorithm="euler_maruyama_sde", steps=50, eps=.001, T=1., beta_min=.1,
                   beta_max=20., pred="noise_pred", time_scale=999, precision=precision_config(),
                   class_conditioning="uniform", rng="CPU Generator per sample",
                   final_step="deterministic mean")
    pilot = cache_header(sample_plan(range(8), 4, 2), sampler,
                         {"checkpoint_sha256": "synthetic"}, shard_size=4)
    full = dict(pilot, plan=sample_plan(range(8), 16, 4))
    assert cache_identity(pilot) == cache_identity(full)
    prepare_cache(root, pilot)
    rng = np.random.default_rng(42)
    saved = {}
    for name, rows in shard_plan(pilot["plan"], 4):
        save_shard(root / name, rows, rng.integers(0, 256, (len(rows), 3, 64, 64), dtype=np.uint8), pilot)
        saved[name] = sha256(root / name)
    before = FakeDataset(root, "train", pilot)
    original = {sid: x.copy() for sid, x in zip(before.sample_ids, before.images)}
    prepare_cache(root, full)
    generated = []
    lookup = {(r["class_id"], r["seed"]): r["sample_id"] for r in full["plan"]}
    def fake_sample(score, sde, solver, classes, seeds, device, **kwargs):
        generated.extend(lookup[c, s] for c, s in zip(classes, seeds))
        return torch.stack([torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(s)) * 2 - 1
                            for s in seeds])
    monkeypatch.setattr(generate_fake, "sample", fake_sample)
    monkeypatch.setattr(generate_fake, "configure_device", lambda gpu: "cpu")
    monkeypatch.setattr(generate_fake, "load_uvit", lambda *a: (None, None, None, None, full["uvit"]))
    config = dict(sampler=sampler, uvit_repo="synthetic", uvit_checkpoint="synthetic",
                  fake_cache=str(root), cache_header=full)
    write_json(tmp_path / "config.json", config)
    args = SimpleNamespace(config=tmp_path / "config.json", gpu=0, rank=0, world_size=1,
                           action="generate", session=tmp_path, batch_size=3, precision="fp32")
    generate_fake.worker(args)
    assert len(generated) == 8 * (20 - 6)
    assert not set(generated) & {r["sample_id"] for r in pilot["plan"]}
    assert validate_cache(root, full)["complete"] == 160
    assert validate_cache(root, pilot)["complete"] == 48
    after = FakeDataset(root, "train", full)
    assert len(after.sample_ids) == len(set(after.sample_ids)) == 128
    for sid, image in zip(after.sample_ids, after.images):
        if sid in original:
            np.testing.assert_array_equal(image, original[sid])
    assert all(sha256(root / name) == digest for name, digest in saved.items())
    prepare_cache(root, pilot)  # view must not shrink the on-disk FULL registry
    assert len(read_json(root / "metadata.json")["plan"]) == 160
    wrong = copy.deepcopy(full)
    wrong["sampler"]["precision"] = precision_config("fp16")
    with pytest.raises(ValueError, match="provenance"):
        prepare_cache(root, wrong)
    wrong = dict(full, plan=full["plan"] + [full["plan"][0]])
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_cache(root, wrong)


def test_real_cache_exact_reuse_corruption_and_orphan(toy, tmp_path):
    cache = tmp_path / "real_cache"
    prepare_real_cache(toy["root"], toy["train"], cache, shard_size=3)
    dataset = CachedRealDataset(toy["root"], toy["train"], cache)
    assert verify_real_cache(dataset) == {"verified": 10, "exact": True}
    paths = sorted(cache.glob("*.npy"))
    hashes = [sha256(p) for p in paths]
    Path(str(paths[0]) + ".json").unlink()
    prepare_real_cache(toy["root"], toy["train"], cache, shard_size=3)
    assert hashes == [sha256(p) for p in paths]
    paths[1].write_bytes(paths[1].read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        prepare_real_cache(toy["root"], toy["train"], cache, shard_size=3)


def test_fixed_quality_panel_and_precision_guards():
    assert len(QUALITY_CLASS_IDS) == len(set(QUALITY_CLASS_IDS)) == 64
    assert min(QUALITY_CLASS_IDS) == 0 and max(QUALITY_CLASS_IDS) == 999
    assert len({c // 100 for c in QUALITY_CLASS_IDS}) == 10
    for mode in ("fp32", "fp16"):
        cfg = precision_config(mode)
        assert cfg["sampler_state"] == cfg["sde_coefficients"] == cfg["model_output"] == "float32"
    class Network(torch.nn.Module):
        def forward(self, x, t):
            assert x.dtype == t.dtype == torch.float32
            return x
    x, t = torch.zeros(1, 3, 4, 4), torch.ones(1)
    assert StableModelForward(Network(), "fp32")(x, t).dtype == torch.float32
    with pytest.raises(ValueError, match="FP32"):
        StableModelForward(Network(), "fp32")(x.half(), t)
    with pytest.raises(ValueError, match="requires CUDA"):
        StableModelForward(Network(), "fp16")(x, t)
    with pytest.raises(ValueError, match="finite"):
        StableModelForward(Network(), "fp32")(x + float("nan"), t)


def test_em100_api_and_noise_initialization():
    _, sde, _, solver = official_modules(official_repo())
    class Network(torch.nn.Module):
        def forward(self, x, t, y):
            return x.tanh() * .1
    score = sde.ScoreModel(Network(), "noise_pred", sde.VPSDE())
    a = sample(score, sde, solver, [999], [42], "cpu", steps=100)
    b = sample(score, sde, solver, [0, 999], [43, 42], "cpu", steps=100)
    assert a.dtype == torch.float32 and torch.isfinite(a).all()
    torch.testing.assert_close(a, b[1:], rtol=0, atol=0)


@pytest.mark.parametrize("stage", ["after_generation", "after_index", "after_last_alias", "after_best_alias"])
def test_checkpoint_transaction_crash_recovery(tmp_path, stage):
    store = CheckpointStore(tmp_path / "checkpoints")
    def payload(step):
        return dict(global_step=step, validation_step=step, validation_metrics={"bce": 1 / step},
                    model={"x": torch.tensor([step])}, optimizer={"moment": torch.tensor([step + 100])})
    store.commit(payload(1), is_best=True)
    def crash(where):
        if where == stage:
            raise RuntimeError("simulated power loss")
    with pytest.raises(RuntimeError, match="power loss"):
        store.commit(payload(2), is_best=True, crash_hook=crash)
    index = store.recover()
    expected = 1 if stage == "after_generation" else 2
    assert index["last"]["global_step"] == index["best"]["global_step"] == expected
    for name in ("last", "best"):
        state = torch.load(store.root / f"discriminator_{name}.pt", weights_only=False)
        assert state["global_step"] == state["validation_step"] == expected
        assert state["validation_metrics"]["bce"] == 1 / expected
        assert state["model"]["x"].item() == expected
        assert state["optimizer"]["moment"].item() == expected + 100


def test_step_budget_and_resume_after_last_alias_crash(toy, tmp_path):
    rt, rv = (RealDataset(toy["root"], toy[s]) for s in ("train", "val"))
    ft, fv = (FakeDataset(toy["cache"], s, toy["header"]) for s in ("train", "validation"))
    h = dict(seed=42, learning_rate=2e-4, weight_decay=1e-4, epochs=2, real_batch_size=3,
             gradient_clip=5., patience=3, num_workers=0, checkpoint_every_steps=1,
             validation_interval_steps=2, max_steps=3)
    prov = {"dataset": "SYNTHETIC_TEST_ONLY"}
    continuous = tmp_path / "continuous"
    _, history = train_discriminator(rt, ft, rv, fv, continuous, h, prov, device="cpu")
    assert [r["global_step"] for r in history] == [2, 3]
    assert history[-1]["reuse"]["unique_real"] == 9
    assert sum(int(k) * v for k, v in history[-1]["reuse"]["fake_use_count_histogram"].items()) == 9
    interrupted = tmp_path / "interrupted"
    def crash(stage):
        if stage == "after_last_alias":
            index = read_json(interrupted / "checkpoints" / "checkpoint_index.json")
            if index["last"]["global_step"] == 2:
                raise RuntimeError("simulated alias failure")
    with pytest.raises(RuntimeError, match="alias failure"):
        train_discriminator(rt, ft, rv, fv, interrupted, h, prov, device="cpu", checkpoint_crash_hook=crash)
    _, resumed_history = train_discriminator(
        rt, ft, rv, fv, interrupted, h, prov, device="cpu",
        resume=interrupted / "checkpoints" / "discriminator_last.pt")
    assert [r["global_step"] for r in resumed_history] == [2, 3]
    for name in ("last", "best"):
        a = torch.load(continuous / "checkpoints" / f"discriminator_{name}.pt", weights_only=False)
        b = torch.load(interrupted / "checkpoints" / f"discriminator_{name}.pt", weights_only=False)
        assert a["global_step"] == a["validation_step"] == b["global_step"] == b["validation_step"]
        assert a["validation_metrics"] == b["validation_metrics"]
        for key in a["model"]:
            torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
        for i in a["optimizer"]["state"]:
            for key, value in a["optimizer"]["state"][i].items():
                torch.testing.assert_close(value, b["optimizer"]["state"][i][key], rtol=0, atol=0)
    last = torch.load(interrupted / "checkpoints" / "discriminator_last.pt", weights_only=False)
    assert last["budget_exhausted"] and not last["complete_epoch"] and last["next_batch"] == 3


def test_phase_snapshot_restore_and_conflicts(toy, tmp_path):
    exports = tmp_path.parent / (tmp_path.name + "_exports")
    restored = tmp_path.parent / (tmp_path.name + "_fresh_session")
    source = toy["cache"].parent
    archive = export_snapshot(source, exports, "canonical", ["manifests"], source=ROOT)
    restore_snapshot(archive, restored)
    assert sha256(source / "manifests/real_train_manifest.jsonl") == sha256(restored / "manifests/real_train_manifest.jsonl")
    cache_zip = export_snapshot(source, exports, "fake", ["fake_cache"])
    restore_snapshot(cache_zip, restored)
    assert validate_cache(restored / "fake_cache", toy["header"])["complete"] == len(toy["header"]["plan"])
    orphan = source / "fake_cache/train/never_saved.npz.json"
    write_json(orphan, {"sha256": "synthetic"})
    cache_zip = export_snapshot(source, exports, "fake", ["fake_cache"])
    with zipfile.ZipFile(cache_zip) as z:
        assert not any(name.endswith("never_saved.npz.json") for name in z.namelist())
    restore_snapshot(archive, restored)  # identical bytes are harmless
    (restored / "manifests/real_train_manifest.jsonl").write_text("modified")
    with pytest.raises(ValueError, match="Restore conflict"):
        restore_snapshot(archive, restored)


def test_unvalidated_checkpoint_does_not_claim_stale_metrics(toy, tmp_path):
    rt, rv = (RealDataset(toy["root"], toy[s]) for s in ("train", "val"))
    ft, fv = (FakeDataset(toy["cache"], s, toy["header"]) for s in ("train", "validation"))
    h = dict(seed=42, learning_rate=2e-4, weight_decay=1e-4, epochs=2, real_batch_size=3,
             gradient_clip=5., patience=3, num_workers=0, checkpoint_every_steps=1,
             validation_interval_steps=2, max_steps=None)
    out = tmp_path / "run"
    train_discriminator(rt, ft, rv, fv, out, h, {}, device="cpu", stop_after_steps=3)
    last = torch.load(out / "checkpoints/discriminator_last.pt", weights_only=False)
    best = torch.load(out / "checkpoints/discriminator_best.pt", weights_only=False)
    assert last["global_step"] == 3 and last["validation_metrics"] is None and last["validation_step"] is None
    assert last["latest_validation"]["step"] == 2
    assert best["global_step"] == best["validation_step"] == 2
    assert last["latest_validation"]["metrics"] == best["validation_metrics"]


def test_preview_uses_same_64_conditions_noises_for_all_variants(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from discriminator_imgnet import generate_fake
    calls = []
    def fake_sample(score, sde, solver, classes, seeds, device, steps, algorithm, precision):
        calls.append((algorithm, steps, precision, tuple(classes), tuple(seeds)))
        return torch.zeros(len(classes), 3, 64, 64)
    monkeypatch.setattr(generate_fake, "sample", fake_sample)
    monkeypatch.setattr(generate_fake, "configure_device", lambda gpu: "cpu")
    monkeypatch.setattr(generate_fake, "load_uvit", lambda *a: (None, None, None, None, {"test": True}))
    cfg = dict(uvit_repo="synthetic", uvit_checkpoint="synthetic", preview_em100=True,
               quality_class_ids=QUALITY_CLASS_IDS,
               sampler=dict(algorithm="euler_maruyama_sde", steps=50, eps=.001, T=1., beta_min=.1,
                            beta_max=20., pred="noise_pred", time_scale=999, precision=precision_config(),
                            class_conditioning="uniform", rng="CPU Generator per sample",
                            final_step="deterministic mean"))
    write_json(tmp_path / "config.json", cfg)
    args = SimpleNamespace(config=tmp_path / "config.json", gpu=0, rank=0, action="preview",
                           session=tmp_path, batch_size=7, precision="fp32")
    generate_fake.worker(args)
    variants = {(a, s, p) for a, s, p, _, _ in calls}
    assert len(variants) == 5
    conditions = {}
    for a, s, p, c, seeds in calls:
        conditions.setdefault((a, s, p), []).extend(zip(c, seeds))
    expected = list(zip(QUALITY_CLASS_IDS, range(7_000_000_000, 7_000_000_000 + 64)))
    assert all(v == expected for v in conditions.values())
    with np.load(tmp_path / "sampler_preview.npz") as data:
        assert data["em100_fp32"].shape == (64, 3, 64, 64)
        assert data["classes"].tolist() == QUALITY_CLASS_IDS
    class SyntheticReal:
        rows = [{"class_id": c} for c in QUALITY_CLASS_IDS]
        def __getitem__(self, i):
            return torch.full((3, 64, 64), QUALITY_CLASS_IDS[i] / 500 - 1), QUALITY_CLASS_IDS[i]
    from discriminator_imgnet.diagnostics import preview_figures
    write_json(tmp_path / "preview.json", {"session": str(tmp_path)})
    preview_figures(tmp_path, SyntheticReal())
    assert len(list((tmp_path / "figures").glob("sampler_comparison_page_*.png"))) == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA FP16 stability requires Kaggle GPU")
def test_cuda_autocast_only_model_and_finite_em():
    _, sde, _, solver = official_modules(official_repo())
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 1)
        def forward(self, x, t, y):
            return self.conv(x).tanh() * .1
    score = sde.ScoreModel(Network().cuda().eval(), "noise_pred", sde.VPSDE())
    for p in ("fp32", "fp16"):
        x = sample(score, sde, solver, [0], [42], "cuda", steps=50, precision=p)
        assert x.dtype == torch.float32 and torch.isfinite(x).all()
