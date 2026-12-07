"""Synthetic Kaggle tree, portable real bundle and checkpoint acquisition tests."""
import copy
import csv
import io
from pathlib import Path
import shutil
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

from .test_pipeline import ROOT, toy, official_repo
from discriminator_imgnet import inputs, pipeline, weights
from discriminator_imgnet.artifacts import export_snapshot, restore_snapshot
from discriminator_imgnet.common import PREPROCESS, fingerprint, read_json, sha256, write_json
from discriminator_imgnet.config import ExperimentConfig, training_defaults
from discriminator_imgnet.data import (RealDataset, canonical_mapping, normalize_uint8,
    prepare_manifests, real_uint8)
from discriminator_imgnet.fake_cache import FakeDataset
from discriminator_imgnet.imagenet_input import (IMAGENET_URL, flat_validation_files, official_wnids,
    resolve_imagenet_source, standard_class_index, validation_labels, walk_inputs)
from discriminator_imgnet.real_cache import (import_real_bundle, load_fixed_real_train,
    load_real_bundle, prepare_real_cache, verify_manifest_bundle)
from discriminator_imgnet.training import train_discriminator


@pytest.fixture
def kaggle(tmp_path):
    input_root = tmp_path / "input"
    competition = input_root / "imagenet-object-localization-challenge"
    root = competition / "ILSVRC/Data/CLS-LOC"
    (root / "val").mkdir(parents=True)
    mapping = canonical_mapping(standard_class_index())
    rng = np.random.default_rng(42)
    sample = io.BytesIO()
    Image.fromarray(np.full((12, 12, 3), 127, dtype=np.uint8)).save(sample, format="JPEG")
    entries = []
    for c, m in enumerate(mapping):
        directory = root / "train" / m["wnid"]
        directory.mkdir(parents=True)
        for split, count in (("train", 5 if c in (2, 9) else 0), ("val", 3 if c in (2, 9) else 1)):
            for i in range(count):
                image_id = f"ILSVRC2012_val_{c * 10 + i + 1:08d}" if split == "val" else f"{m['wnid']}_{i}"
                path = (root / "val" if split == "val" else directory) / (image_id + ".JPEG")
                if c in (2, 9):
                    Image.fromarray(rng.integers(0, 256, (153, 191, 3), dtype=np.uint8)).save(path)
                else:
                    path.write_bytes(sample.getvalue())
                if split == "val":
                    entries.append({"ImageId": image_id,
                        "PredictionString": f"{m['wnid']} 0 0 10 10 {m['wnid']} 1 1 8 8"})
    csv_path = competition / "LOC_val_solution.csv"
    def save(rows):
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["ImageId", "PredictionString"])
            writer.writeheader()
            writer.writerows(rows)
    save(entries[::-1])
    args = dict(root=root, output=tmp_path / "bundle/manifests", class_index_json=standard_class_index(),
        dataset_version="SYNTHETIC_KAGGLE_STRUCTURE_ONLY", train_per_class=5, val_per_class=2,
        selected_class_ids=[2, 9], val_solution_csv=csv_path)
    return dict(root=root, input_root=input_root, competition=competition, csv=csv_path,
                args=args, entries=entries, save_csv=save)


def test_original_kaggle_tree_csv_and_deterministic_selection(kaggle, tmp_path):
    source_before = {p.relative_to(kaggle["competition"]).as_posix(): sha256(p)
                     for p in kaggle["competition"].rglob("*") if p.is_file()}
    resolved = resolve_imagenet_source(input_root=kaggle["input_root"])
    assert resolved["root"] == str(kaggle["root"])
    assert resolved["val_solution_csv"] == str(kaggle["csv"])
    assert resolved["validation_layout"] == "flat_csv"
    assert resolve_imagenet_source(kaggle["competition"]) == resolved
    assert resolve_imagenet_source(kaggle["root"], kaggle["csv"]) == resolved
    rt, rv, mapping, meta = prepare_manifests(**kaggle["args"])
    assert len(rt) == 10 and len(rv) == 4
    assert [r["class_id"] for r in mapping] == [2, 9]
    expected = validation_labels(kaggle["csv"], official_wnids())
    for row in rv:
        assert len(Path(row["path"]).parts) == 2  # flat val retained, never reorganized
        assert expected[Path(row["path"]).stem] == row["wnid"]
        assert row["source_filename"] == Path(row["path"]).name
    assert not {r["sha256"] for r in rt} & {r["sha256"] for r in rv}
    assert meta["split_seeds"] == {"train": 42, "val": 43}
    assert meta["settings"]["preprocess"] == PREPROCESS
    assert meta["source_provenance"]["source_reference"] == IMAGENET_URL
    assert meta["settings"]["validation_labels_sha256"] == sha256(kaggle["csv"])
    assert prepare_manifests(**kaggle["args"])[:2] == (rt, rv)
    second = prepare_manifests(**dict(kaggle["args"], output=tmp_path / "second"))
    assert second[:2] == (rt, rv)
    assert source_before == {p.relative_to(kaggle["competition"]).as_posix(): sha256(p)
                     for p in kaggle["competition"].rglob("*") if p.is_file()}
    # Detection must not enumerate any ImageNet JPEG directories.
    visited = [p for p, _ in walk_inputs(kaggle["input_root"])]
    assert not any("train" in p.parts or "val" in p.parts for p in visited)
    assert canonical_mapping(standard_class_index())[207]["wnid"] == "n02099601"


@pytest.mark.parametrize("kind", ["unknown", "ambiguous", "duplicate", "missing", "malformed"])
def test_validation_label_errors_are_rejected(kaggle, kind):
    entries = copy.deepcopy(kaggle["entries"])
    if kind == "unknown": entries[0]["PredictionString"] = "n99999999 0 0 10 10"
    elif kind == "ambiguous": entries[0]["PredictionString"] += f" {official_wnids()[9]} 0 0 10 10"
    elif kind == "duplicate": entries.append(entries[0])
    elif kind == "missing": entries.pop()
    else: entries[0]["PredictionString"] = "n01440764 0 0"
    kaggle["save_csv"](entries)
    with pytest.raises(ValueError):
        prepare_manifests(**kaggle["args"])


def test_csv_change_mapping_change_and_ambiguous_discovery_rejected(kaggle, tmp_path):
    prepare_manifests(**kaggle["args"])
    # Even equivalent labels with different source bytes cannot silently replace provenance.
    kaggle["csv"].write_text(kaggle["csv"].read_text() + "\n")
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_manifests(**kaggle["args"])
    wrong = {str(i): [f"n{i:08d}", "test"] for i in range(1000)}
    index = tmp_path / "wrong.json"
    write_json(index, wrong)
    with pytest.raises(ValueError, match="original U-ViT"):
        flat_validation_files(kaggle["root"], kaggle["csv"], canonical_mapping(index))
    other = kaggle["input_root"] / "other"
    (other / "train").mkdir(parents=True)
    (other / "val").mkdir()
    with pytest.raises(ValueError, match="Multiple ImageNet roots"):
        resolve_imagenet_source(input_root=kaggle["input_root"])
    assert resolve_imagenet_source(kaggle["root"])["root"] == str(kaggle["root"])
    kaggle["csv"].unlink()
    with pytest.raises(FileNotFoundError, match="LOC_val_solution.csv"):
        resolve_imagenet_source(kaggle["root"])


@pytest.fixture
def real_bundle(toy):
    root = toy["args"]["output"].parent
    for split, rows in (("train", toy["train"]), ("val", toy["val"])):
        prepare_real_cache(toy["root"], rows, root / "uint8_cache" / split, shard_size=3)
    return root


def test_cache_only_archive_restores_identical_images_without_jpegs(toy, real_bundle, tmp_path):
    original = load_real_bundle(real_bundle, canonical=False)
    tensors = {name: [ds[i][0].clone() for i in range(len(ds))]
               for name, ds in (("train", original.train), ("val", original.validation))}
    archive = export_snapshot(real_bundle, tmp_path.parent / (tmp_path.name + "_exports"),
                              "real", ["manifests", "uint8_cache"])
    restored = tmp_path / "restored"
    restore_snapshot(archive, restored)
    shutil.rmtree(toy["root"])
    bundle = load_real_bundle(restored, canonical=False, expected_identity=original.identity)
    assert bundle.identity == original.identity
    for name, ds in (("train", bundle.train), ("val", bundle.validation)):
        assert ds.root is None
        for i in range(len(ds)):
            torch.testing.assert_close(ds[i][0], tensors[name][i], rtol=0, atol=0)
            assert ds.rows[i]["split"] == ("train" if name == "train" else "val")
    assert len(bundle.train) == 10 and len(bundle.validation) == 4
    with pytest.raises(ValueError, match="Canonical bundle"):
        load_fixed_real_train(restored)  # cannot mistake reduced SMOKE for 110k canonical
    with pytest.raises(ValueError, match="identity differs"):
        load_real_bundle(restored, canonical=False, expected_identity="another subset")
    with pytest.raises(FileNotFoundError, match="No new subset"):
        inputs.resolve_real_data(ExperimentConfig(mode="FULL", real_data_mode="cache_only",
            output_root=str(tmp_path / "missing"), input_root=str(tmp_path / "empty")).resolve())


def test_real_bundle_rejects_missing_corrupt_shards_manifests_and_preprocessing(toy, real_bundle):
    bundle = load_real_bundle(real_bundle, canonical=False)
    row = bundle.train.rows[0]
    source = toy["root"] / row["path"]
    torch.testing.assert_close(bundle.train[0][0], normalize_uint8(real_uint8(source)), rtol=0, atol=0)
    path = real_bundle / "uint8_cache/train/shard_000000.npy"
    content = path.read_bytes()
    path.write_bytes(content + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_real_bundle(real_bundle, canonical=False)
    path.write_bytes(content)
    sidecar = Path(str(path) + ".json")
    original_sidecar = sidecar.read_bytes()
    sidecar.unlink()
    with pytest.raises(ValueError, match="sidecars"):
        load_real_bundle(real_bundle, canonical=False)
    sidecar.write_bytes(original_sidecar)
    meta_path = real_bundle / "uint8_cache/train/metadata.json"
    meta = read_json(meta_path)
    write_json(meta_path, dict(meta, count=999))
    with pytest.raises(ValueError, match="counts"):
        load_real_bundle(real_bundle, canonical=False)
    write_json(meta_path, meta)
    manifest = real_bundle / "manifests/real_train_manifest.jsonl"
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="Manifest checksum"):
        load_real_bundle(real_bundle, canonical=False)


def test_corrupt_real_archives_fail_before_restoring_payload(toy, real_bundle, tmp_path):
    exports = tmp_path.parent / (tmp_path.name + "_export")
    archive = export_snapshot(real_bundle, exports, "real", ["manifests", "uint8_cache"])
    original = archive.read_bytes()
    archive.write_bytes(original[:-20])
    target = tmp_path / "restored"
    with pytest.raises(ValueError, match="archive checksum"):
        restore_snapshot(archive, target)
    assert not target.exists()
    Path(str(archive) + ".json").unlink()
    with pytest.raises(ValueError, match="Corrupt/incomplete"):
        restore_snapshot(archive, target)
    archive.write_bytes(original)
    # Repack with valid ZIP CRC but divergent inner payload hash.
    bad = exports / "bad_payload.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(bad, "w") as dest:
        for name in source.namelist():
            value = source.read(name)
            if name.endswith("real_train_manifest.jsonl"): value += b"\n"
            dest.writestr(name, value)
    with pytest.raises(ValueError, match="content checksum"):
        restore_snapshot(bad, target)
    assert not target.exists()


def test_training_rejects_validation_as_training_data(toy, tmp_path):
    rt, rv = (RealDataset(toy["root"], toy[s]) for s in ("train", "val"))
    ft, fv = (FakeDataset(toy["cache"], s, toy["header"]) for s in ("train", "validation"))
    with pytest.raises(ValueError, match="validation leakage"):
        train_discriminator(rv, ft, rv, fv, tmp_path / "bad", training_defaults("SMOKE"), {}, device="cpu")
    assert not (tmp_path / "bad").exists()


@pytest.fixture
def tiny_checkpoint(tmp_path, monkeypatch):
    class Network(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 1)
    config = SimpleNamespace(nnet=SimpleNamespace(to_dict=lambda: {"name": "uvit"}))
    monkeypatch.setattr(weights, "repo_provenance", lambda repo: {"commit": "synthetic"})
    monkeypatch.setattr(weights, "official_modules", lambda repo: (SimpleNamespace(UViT=Network), None,
        SimpleNamespace(get_config=lambda: config), None))
    path = tmp_path / "weights.pth"
    torch.save(Network().state_dict(), path)
    return path


def test_weights_download_atomic_reuse_and_input_override(tiny_checkpoint, tmp_path, monkeypatch):
    import gdown
    original = tiny_checkpoint.read_bytes()
    tiny_checkpoint.unlink()
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        Path(kwargs["output"]).write_bytes(original)
        return kwargs["output"]
    monkeypatch.setattr(gdown, "download", download)
    destination = tmp_path / "download/uvit.pth"
    path, info = weights.ensure_uvit_checkpoint("synthetic", destination, input_root=tmp_path / "empty")
    assert path == str(destination) and info["strict_load"] and info["finite_tensors"]
    assert info["sha256"] == sha256(destination)
    assert len(calls) == 1 and calls[0]["id"] == weights.UVIT_WEIGHTS_ID
    assert not Path(str(destination) + ".part").exists()
    assert weights.ensure_uvit_checkpoint("synthetic", destination)[1]["sha256"] == info["sha256"]
    assert len(calls) == 1
    attached = tmp_path / "input/model/weights.pth"
    attached.parent.mkdir(parents=True)
    attached.write_bytes(original)
    path, info2 = weights.ensure_uvit_checkpoint("synthetic", tmp_path / "unused/weights.pth",
        input_root=tmp_path / "input", allow_downloads=False)
    assert path == str(attached) and info2["acquisition"] == "kaggle_input"
    assert not (tmp_path / "unused").exists()
    assert weights.ensure_uvit_checkpoint("synthetic", destination, checkpoint=attached)[0] == str(attached)


@pytest.mark.parametrize("kind", ["html", "shape", "nan", "sha"])
def test_invalid_checkpoints_never_trigger_silent_replacement(tiny_checkpoint, tmp_path, monkeypatch, kind):
    import gdown
    calls = []
    monkeypatch.setattr(gdown, "download", lambda **kw: calls.append(kw))
    if kind == "html": tiny_checkpoint.write_text("<html>Google Drive quota</html>")
    elif kind == "shape": torch.save({"conv.weight": torch.zeros(1)}, tiny_checkpoint)
    elif kind == "nan":
        state = torch.load(tiny_checkpoint, weights_only=True)
        state["conv.weight"].fill_(float("nan"))
        torch.save(state, tiny_checkpoint)
    digest = sha256(tiny_checkpoint)
    with pytest.raises(ValueError, match="SHA-256|Corrupt/incompatible"):
        weights.ensure_uvit_checkpoint("synthetic", tiny_checkpoint,
            expected_sha256="0" * 64 if kind == "sha" else None)
    assert sha256(tiny_checkpoint) == digest and not calls


def test_drive_failure_and_corrupt_download_do_not_publish_final(tiny_checkpoint, tmp_path, monkeypatch):
    import gdown
    destination = tmp_path / "download/uvit.pth"
    def fail(**kw): raise RuntimeError("quota exceeded")
    monkeypatch.setattr(gdown, "download", fail)
    with pytest.raises(RuntimeError, match="Kaggle Input"):
        weights.ensure_uvit_checkpoint("synthetic", destination, input_root=tmp_path / "empty")
    assert not destination.exists()
    def html(**kw):
        Path(kw["output"]).write_text("<html>quota</html>")
        return kw["output"]
    monkeypatch.setattr(gdown, "download", html)
    with pytest.raises(RuntimeError, match="verification failed"):
        weights.ensure_uvit_checkpoint("synthetic", destination, input_root=tmp_path / "empty")
    assert not destination.exists()


def test_original_m4_meta_construction_without_allocating_release_weights():
    from discriminator_imgnet.uvit_adapter import official_modules
    architecture, _, config_module, _ = official_modules(official_repo())
    kwargs = config_module.get_config().nnet.to_dict()
    kwargs.pop("name")
    with torch.device("meta"):
        model = architecture.UViT(**kwargs)
    assert model.num_classes == 1000 and all(p.is_meta for p in model.parameters())


def test_runtime_paths_do_not_change_scientific_configuration():
    a = ExperimentConfig(mode="FULL").resolve()
    b = dict(a, imagenet_root=None, input_root="/another/mount", real_data_mode="cache_only",
             uvit_checkpoint="/another/weights.pth", real_bundle_root="/another/bundle")
    assert inputs.experiment_configuration(a) == inputs.experiment_configuration(b)
    b["seed"] = 43
    assert inputs.experiment_configuration(a) != inputs.experiment_configuration(b)


def test_pipeline_source_to_cache_only_resume_with_no_original_images(kaggle, toy, tmp_path, monkeypatch):
    """Synthetic CPU integration of orchestration; CUDA/weight acquisition mocked."""
    from discriminator_imgnet import training
    fake_project = {"url": "unit-test", "commit": "synthetic", "clean": True, "working_tree_status": ""}
    monkeypatch.setattr(pipeline, "project_provenance", lambda: fake_project)
    monkeypatch.setattr(pipeline, "record_environment", lambda *a: {"purpose": "synthetic CPU integration"})
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    def generator(config, allow_downloads=True):
        config["checkpoint_sha256"] = "synthetic"
    monkeypatch.setattr(inputs, "resolve_generator", generator)
    output = tmp_path / "experiment"
    def config(mode):
        cfg = ExperimentConfig(mode="SMOKE", real_data_mode=mode,
            imagenet_root=str(kaggle["root"]) if mode == "source" else None,
            output_root=str(output), export_dir=str(tmp_path.parent / (tmp_path.name + "_phase_exports")),
            input_root=str(tmp_path / "empty"), dataset_version="SYNTHETIC_KAGGLE_STRUCTURE_ONLY",
            training={"real_batch_size": 3, "checkpoint_every_steps": 1}).resolve()
        cfg.update(class_ids=[2, 9], real_counts=[5, 2], fake_counts=[3, 2])
        return cfg
    first = config("source")
    environment = pipeline.initialize(first, allow_downloads=False)
    rt, rv = pipeline.prepare_inputs(first)
    exports = Path(first["export_dir"])
    archive = exports / "smoke_real_uint8_latest.zip"
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert "data/smoke_real/manifests/real_train_manifest.jsonl" in names
        assert any("uint8_cache/train/shard_" in name for name in names)
        assert any("uint8_cache/val/shard_" in name for name in names)
    ft, fv = (FakeDataset(toy["cache"], s, toy["header"]) for s in ("train", "validation"))
    first["cache_header"] = toy["header"]
    first["fake_cache"] = str(toy["cache"])
    write_json(Path(first["output"]) / "config.json", first)
    original_train = training.train_discriminator
    def interrupted(*a, **kwargs):
        kwargs["device"] = "cpu"
        def crash(stage):
            if stage == "after_last_alias": raise RuntimeError("synthetic interruption")
        kwargs["checkpoint_crash_hook"] = crash
        return original_train(*a, **kwargs)
    monkeypatch.setattr(training, "train_discriminator", interrupted)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        pipeline.train(first, rt, ft, rv, fv, environment)
    shutil.rmtree(kaggle["root"])
    second = config("cache_only")
    assert pipeline.initialize(second, allow_downloads=False) == environment
    cached_train, cached_val = pipeline.prepare_inputs(second)
    assert cached_train.root is cached_val.root is None
    assert second["real_bundle_identity"] == first["real_bundle_identity"]
    def resumed(*a, **kwargs):
        kwargs["device"] = "cpu"
        return original_train(*a, **kwargs)
    monkeypatch.setattr(training, "train_discriminator", resumed)
    _, history = pipeline.train(second, cached_train, ft, cached_val, fv, environment)
    assert [r["global_step"] for r in history] == [1, 2]
    last = torch.load(Path(second["output"]) / "checkpoints/discriminator_last.pt", weights_only=False)
    assert last["global_step"] == last["validation_step"] == 2 and last["optimizer"]["state"]
    assert last["provenance"]["resolved_configuration"]["real_bundle_identity"] == first["real_bundle_identity"]


def test_automatic_real_archive_discovery_and_explicit_bundle_import(toy, real_bundle, tmp_path, monkeypatch):
    # Compact synthetic bundle exercises discovery; strict canonical enforcement
    # is tested separately and never disabled by the production configuration.
    project = tmp_path / "saved"
    canonical = project / "canonical_real"
    canonical.mkdir(parents=True)
    shutil.copytree(real_bundle / "manifests", canonical / "manifests")
    shutil.copytree(real_bundle / "uint8_cache", canonical / "uint8_cache")
    attached = tmp_path.parent / (tmp_path.name + "_attached")
    archive = export_snapshot(project, attached / "dataset", "canonical_real_uint8",
                              ["canonical_real/manifests", "canonical_real/uint8_cache"])
    cfg = ExperimentConfig(mode="FULL", output_root=str(tmp_path / "new_session"),
                           input_root=str(attached), real_data_mode="cache_only").resolve()
    with pytest.raises(ValueError, match="Canonical bundle"):
        inputs.resolve_real_data(cfg)  # discovery succeeds, strict FULL count guard rejects the compact fixture
    assert cfg["runtime_inputs"]["auto_restored_real_archives"] == [str(archive)]
    bundle_path = Path(cfg["project_root"]) / "canonical_real"
    assert load_real_bundle(bundle_path, canonical=False).identity == load_real_bundle(real_bundle, canonical=False).identity
    with pytest.raises(ValueError, match="Canonical bundle"):
        load_real_bundle(bundle_path)  # rejects reduced test data as a FULL dataset
    smoke = ExperimentConfig(mode="SMOKE", output_root=str(tmp_path / "manual_session"),
        input_root=str(tmp_path / "empty"), real_data_mode="cache_only", real_bundle_root=str(real_bundle)).resolve()
    inputs.resolve_real_data(smoke)
    assert smoke["runtime_inputs"]["real_access"] == "cache_only"
    imported = Path(smoke["project_root"]) / "smoke_real"
    assert load_real_bundle(imported, canonical=False).identity == load_real_bundle(real_bundle, canonical=False).identity
    shutil.copytree(attached / "dataset", attached / "ambiguous")
    with pytest.raises(ValueError, match="Multiple real snapshots"):
        inputs.resolve_real_data(ExperimentConfig(mode="FULL", output_root=str(tmp_path / "ambiguous_session"),
            input_root=str(attached), real_data_mode="cache_only").resolve())


def test_missing_source_and_weights_have_actionable_errors(tmp_path, tiny_checkpoint):
    with pytest.raises(FileNotFoundError, match="Add Input"):
        resolve_imagenet_source(input_root=tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="enable downloads"):
        weights.ensure_uvit_checkpoint("synthetic", tmp_path / "missing/weights.pth",
            input_root=tmp_path / "empty", allow_downloads=False)
    one = tmp_path / "input/a.pth"
    one.parent.mkdir()
    shutil.copyfile(tiny_checkpoint, one)
    shutil.copyfile(tiny_checkpoint, one.with_name("b.pth"))
    with pytest.raises(ValueError, match="UVIT_CHECKPOINT explicitly"):
        weights.ensure_uvit_checkpoint("synthetic", tmp_path / "missing/weights.pth", input_root=one.parent)


def test_interrupted_real_cache_build_reuses_committed_rows(kaggle, tmp_path):
    cfg = ExperimentConfig(mode="SMOKE", imagenet_root=str(kaggle["root"]),
        output_root=str(tmp_path / "resume_real"), input_root=str(kaggle["input_root"]),
        export_dir=str(tmp_path.parent / (tmp_path.name + "_exports"))).resolve()
    cfg.update(class_ids=[2, 9], real_counts=[5, 2])
    manifests = Path(cfg["manifests_dir"])
    rt, rv, _, _ = prepare_manifests(**dict(kaggle["args"], output=manifests))
    before = {p.name: p.read_bytes() for p in manifests.iterdir()}
    cache = manifests.parent / "uint8_cache"
    prepare_real_cache(kaggle["root"], rt, cache / "train")  # interrupted before validation cache
    old_arrays = {p: sha256(p) for p in cache.rglob("*.npy")}
    inputs.resolve_real_data(cfg)
    assert cfg["runtime_inputs"]["real_access"] == "source"
    assert cfg["dataset_version"] == "SYNTHETIC_KAGGLE_STRUCTURE_ONLY"
    real_train, real_val = pipeline.prepare_inputs(cfg)
    assert len(real_train) == 10 and len(real_val) == 4
    assert before == {p.name: p.read_bytes() for p in manifests.iterdir()}
    assert all(sha256(p) == digest for p, digest in old_arrays.items())
    (manifests / "dataset_metadata.json").unlink()
    with pytest.raises(ValueError, match="Refusing new selection"):
        inputs.resolve_real_data(cfg)


def test_rejected_new_configuration_preserves_previous_weight_provenance(kaggle, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "project_provenance", lambda: {"commit": "synthetic", "clean": True})
    monkeypatch.setattr(pipeline, "record_environment", lambda *a: {})
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    attempts = []
    def generator(config, allow_downloads=True):
        attempts.append(1)
        config["checkpoint_sha256"] = "synthetic"
        config["weights_acquisition"] = {"sha256": "synthetic", "attempt": len(attempts)}
    monkeypatch.setattr(inputs, "resolve_generator", generator)
    def config(seed):
        return ExperimentConfig(mode="SMOKE", imagenet_root=str(kaggle["root"]),
            real_data_mode="source", output_root=str(tmp_path / "experiment"), seed=seed,
            input_root=str(kaggle["input_root"])).resolve()
    first = config(42)
    pipeline.initialize(first)
    path = Path(first["output"])
    before = {name: (path / name).read_bytes() for name in ("config.json", "weights_provenance.json")}
    with pytest.raises(ValueError, match="scientific configuration"):
        pipeline.initialize(config(43))
    assert before == {name: (path / name).read_bytes() for name in before}
