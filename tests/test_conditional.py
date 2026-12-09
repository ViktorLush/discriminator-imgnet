"""Synthetic cache-only conditional pipeline regression tests; no pretrained inputs."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import zipfile

import nbformat
import numpy as np
import pytest
import torch

from discriminator_imgnet.augmentation import DiscriminatorAugmentation, gaussian_blur
from discriminator_imgnet.artifacts import export_snapshot
from discriminator_imgnet.checkpoint_store import CheckpointStore
from discriminator_imgnet.common import read_json, sha256, write_json
from discriminator_imgnet.conditional import ConditionalDiscriminator, warm_start
from discriminator_imgnet.conditional_config import AugmentationConfig, ConditionalConfig
from discriminator_imgnet.conditional_data import extract_bundle, load_datasets, resolve_bundle
from discriminator_imgnet.conditional_evaluation import (conditioning_diagnostics, evaluate_conditional,
    robustness_diagnostics, wrong_class_mapping)
from discriminator_imgnet.conditional_pipeline import (compare_unconditional, export_final, final_evaluation,
    restore_final, verify_final_archive)
from discriminator_imgnet.conditional_smoke import synthetic_bundles
from discriminator_imgnet.conditional_training import load_conditional_checkpoint, train_conditional
from discriminator_imgnet.data import PairedDataset
from discriminator_imgnet.discriminator import Discriminator

torch.set_num_threads(1)


@pytest.fixture
def inputs(tmp_path):
    real, fake = synthetic_bundles(tmp_path / 'inputs')
    datasets, provenance = load_datasets(real, fake, canonical=False,
        expected_real_identity=None, expected_fake_identity=None)
    return real, fake, datasets, provenance


def config(**kwargs):
    settings = dict(real_batch_size=2, epochs=1, num_workers=0, evaluation_batch_size=4,
        validation_interval_steps=2, checkpoint_every_steps=1, patience=10)
    return ConditionalConfig(**(settings | kwargs))


def test_projection_forward_backward_and_warm_start(tmp_path):
    torch.manual_seed(42)
    model = ConditionalDiscriminator()
    assert sum(p.numel() for p in model.parameters()) == 645633
    x, y = torch.randn(4, 3, 64, 64), torch.tensor([0, 2, 9, 999])
    logits = model(x, y)
    assert logits.shape == (4,)
    torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([1., 1., 0., 0.])).backward()
    assert model.features[0].weight.grad.norm() > 0
    assert (model.class_embedding.weight.grad[y].norm(dim=1) > 0).all()
    assert model.class_embedding.weight.grad[1].norm() == 0
    with pytest.raises(ValueError):
        model(x, y.float())
    original = Discriminator().eval()
    path = tmp_path / 'discriminator_best.pt'
    torch.save({'model': original.state_dict()}, path)
    assert warm_start(model, path, x, y)['max_absolute_logit_difference'] == 0
    assert torch.count_nonzero(model.class_embedding.weight) == 0
    with torch.no_grad():
        assert torch.equal(original(x), model(x, y))


def test_augmentations_seed_range_identity_and_differentiability():
    x = torch.linspace(-1, 1, 8 * 3 * 64 * 64).reshape(8, 3, 64, 64)
    aug = DiscriminatorAugmentation(AugmentationConfig())
    a = aug(x, generator=torch.Generator().manual_seed(7))
    b = aug(x, generator=torch.Generator().manual_seed(7))
    c = aug(x, generator=torch.Generator().manual_seed(8))
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.dtype == torch.float32 and a.min() >= -1 and a.max() <= 1
    assert torch.equal(gaussian_blur(x, 0), x)
    disabled = DiscriminatorAugmentation(AugmentationConfig(enabled=False))
    assert disabled(x, generator=torch.Generator()) is x
    x.requires_grad_()
    blurred = gaussian_blur(x, .8)
    blurred.sum().backward()
    assert x.grad.isfinite().all() and x.grad.norm() > 0
    assert torch.allclose(gaussian_blur(torch.ones_like(x), .8), torch.ones_like(x), atol=1e-6)
    optional = DiscriminatorAugmentation(AugmentationConfig(blur_probability=0, noise_probability=0,
        flip_probability=1, brightness_probability=1, contrast_probability=1))
    assert torch.isfinite(optional(x, generator=torch.Generator().manual_seed(3))).all()
    with pytest.raises(ValueError):
        AugmentationConfig(blur_probability=1.1)


def test_augmentation_probability_and_unchanged_images():
    # Identical samples: changed/not changed can be measured without image-content confounds.
    x = torch.zeros(2048, 3, 8, 8)
    aug = DiscriminatorAugmentation(AugmentationConfig(blur_probability=0, noise_probability=.2))
    out = aug(x, generator=torch.Generator().manual_seed(42))
    changed = (out != x).flatten(1).any(1).float()
    assert .16 < changed.mean() < .24
    assert abs(float(changed[:1024].mean() - changed[1024:].mean())) < .06


def test_cache_only_loading_counts_mapping_normalization_and_pairs(inputs):
    real, fake, (rt, ft, rv, fv), provenance = inputs
    assert (len(rt), len(ft), len(rv), len(fv)) == (8, 4, 4, 2)
    assert not (real.parent / 'synthetic_sources').exists()
    x, y = rt[0]
    direct = np.load(real / 'uint8_cache/train/shard_000000.npy')[0]
    np.testing.assert_array_equal(x.numpy(), direct.astype('float32') / 127.5 - 1)
    assert y in (2, 9)
    pair = PairedDataset(rt, ft, 0)
    for i in range(len(pair)):
        _, _, c = pair[i]
        assert c == ft.classes[pair.matches[i]]
    assert pair.reuse_stats()['unique_fake'] == len(ft)
    with pytest.raises(ValueError, match='identity'):
        load_datasets(real, fake, canonical=False, expected_real_identity='wrong', expected_fake_identity=None)
    with pytest.raises(ValueError, match='Fake cache identity'):
        load_datasets(real, fake, canonical=False, expected_real_identity=None, expected_fake_identity='wrong')
    # A missing sidecar must not be repaired in read-only training mode.
    sidecar = next(fake.glob('*/*.npz.json'))
    sidecar.unlink()
    with pytest.raises(ValueError, match='sidecars'):
        load_datasets(real, fake, canonical=False, expected_real_identity=None, expected_fake_identity=None)
    assert not sidecar.exists()


@pytest.mark.parametrize('kind', ['real', 'fake'])
def test_dataset_corruption_rejected(inputs, kind):
    real, fake, _, _ = inputs
    path = next((real / 'uint8_cache/train').glob('*.npy')) if kind == 'real' else next(fake.glob('*/*.npz'))
    with path.open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        load_datasets(real, fake, canonical=False, expected_real_identity=None, expected_fake_identity=None)


def test_zip_and_directory_resolution_and_checksums(inputs, tmp_path):
    real, fake, _, _ = inputs
    for kind, root, label in (('real', real, 'canonical_real_uint8'), ('fake', fake, 'fake_synthetic')):
        assert resolve_bundle(root, kind, tmp_path, tmp_path / 'restore') == root
        archive = export_snapshot(real.parent, tmp_path / 'exports', label, [root.relative_to(real.parent)])
        # Also exercise a wrapper directory inside the ZIP, as in mounted Kaggle datasets.
        wrapped = tmp_path / f'{kind}_wrapped.zip'
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(wrapped, 'w') as dest:
            for name in source.namelist():
                dest.writestr('bundle/' + name, source.read(name))
        restored = resolve_bundle(wrapped, kind, tmp_path, tmp_path / 'restore')
        assert restored.is_dir()
        for p in root.rglob('*'):
            if p.is_file():
                assert sha256(restored / p.relative_to(root)) == sha256(p)
        extract_bundle(wrapped, tmp_path / 'retry')
        extract_bundle(wrapped, tmp_path / 'retry')
        damaged = tmp_path / f'{kind}_damaged.zip'
        with zipfile.ZipFile(wrapped) as source, zipfile.ZipFile(damaged, 'w') as dest:
            first = True
            for name in source.namelist():
                content = source.read(name)
                if '/data/' in name and first:
                    content += b'changed'
                    first = False
                dest.writestr(name, content)
        with pytest.raises(ValueError, match='checksum'):
            extract_bundle(damaged, tmp_path / 'bad')
    ambiguous = tmp_path / 'ambiguous'
    shutil.copytree(real, ambiguous / 'one')
    shutil.copytree(real, ambiguous / 'two')
    with pytest.raises(ValueError, match='Multiple'):
        resolve_bundle(None, 'real', ambiguous, tmp_path / 'restore')


def test_zip_traversal_rejected(tmp_path):
    path = tmp_path / 'bad.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('../outside', 'evil')
    with pytest.raises(ValueError, match='Unsafe'):
        extract_bundle(path, tmp_path / 'restore')


@pytest.mark.parametrize('interrupt_at', [1, 2, 4])
def test_exact_resume_with_augmentation_and_configuration_guards(inputs, tmp_path, interrupt_at):
    _, _, datasets, provenance = inputs
    h = config(epochs=2)
    full, _, _ = train_conditional(*datasets, tmp_path / 'full', h, provenance, device='cpu')
    interrupted = tmp_path / 'interrupted'
    train_conditional(*datasets, interrupted, h, provenance, device='cpu', stop_after_steps=interrupt_at)
    last = interrupted / 'checkpoints/conditional_discriminator_last.pt'
    state = load_conditional_checkpoint(last)
    assert state['global_step'] == interrupt_at
    if interrupt_at == 1:
        assert state['validation_metrics'] is None
        assert state['validation_step'] is None and state['latest_validation']['step'] == 0
    resumed, _, _ = train_conditional(*datasets, interrupted, h, provenance, device='cpu', resume=last)
    for key, value in full.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key]), key
    fresh = ConditionalDiscriminator()
    payload = load_conditional_checkpoint(last, fresh)
    for key, value in resumed.state_dict().items():
        assert torch.equal(value, fresh.state_dict()[key])
    assert payload['epoch'] == 2 and payload['next_batch'] == 0
    assert payload['global_step'] == 8 and len(payload['steps']) == 8
    assert payload['augmentation'] == h.to_dict()['augmentation']
    with pytest.raises(ValueError, match='configuration'):
        load_conditional_checkpoint(last, config=replace(h, learning_rate=.001))
    with pytest.raises(ValueError, match='provenance'):
        load_conditional_checkpoint(last, provenance={})
    with pytest.raises(ValueError, match='Existing'):
        train_conditional(*datasets, interrupted, h, provenance, device='cpu')
    # Atomic index repairs a corrupt public alias without touching the committed weights.
    last.write_bytes(b'broken alias')
    CheckpointStore(last.parent, alias_prefix='conditional_discriminator').recover()
    assert load_conditional_checkpoint(last)['global_step'] == 8


def test_early_stopping_state_and_best_selection_survive_resume(inputs, tmp_path):
    _, _, datasets, provenance = inputs
    # Sub-float32 update: validation stays exactly constant, so patience triggers.
    h = config(epochs=3, patience=1, learning_rate=1e-100)
    output = tmp_path / 'run'
    train_conditional(*datasets, output, h, provenance, device='cpu')
    last = output / 'checkpoints/conditional_discriminator_last.pt'
    best = output / 'checkpoints/conditional_discriminator_best.pt'
    state = load_conditional_checkpoint(last)
    assert state['early_stopped'] and state['bad_validation_checks'] == 1
    assert state['global_step'] == 2 and load_conditional_checkpoint(best)['global_step'] == 0
    train_conditional(*datasets, output, h, provenance, device='cpu', resume=last)
    assert load_conditional_checkpoint(last)['global_step'] == 2


def test_full_evaluation_robustness_conditioning_and_export(inputs, tmp_path):
    _, _, datasets, provenance = inputs
    h = config(blur_sigmas=(0., .5), noise_sigmas=(0., .02))
    output = tmp_path / 'run'
    train_conditional(*datasets, output, h, provenance, device='cpu')
    model, final = final_evaluation(output, datasets[2], datasets[3], h, 'cpu')
    assert final['real_count'] == 4 and final['fake_count'] == 2
    assert sum(sum(row) for row in final['confusion_matrix']) == 6
    wrong = wrong_class_mapping([2, 9], 10)
    assert wrong[2] == 9 and wrong[9] == 2
    conditioning = conditioning_diagnostics(model, datasets[2], datasets[3], output, h, 'cpu')
    assert conditioning['deltas']['real']['mean_absolute'] > 0
    rows = robustness_diagnostics(model, datasets[2], datasets[3], output, h, 'cpu')
    assert len(rows) == 2 * 2 * 4
    assert all(r['real_mean_absolute_logit_delta'] == 0 and r['fake_mean_absolute_logit_delta'] == 0
               for r in rows if r['sigma'] == 0)
    assert all(r['fake_mean_logit_delta'] == 0 for r in rows if not r['transform_fake'])
    assert all(r['real_mean_logit_delta'] == 0 for r in rows if not r['transform_real'])
    old_checkpoint = tmp_path / 'old_discriminator.pt'
    torch.save({'model': Discriminator().state_dict()}, old_checkpoint)
    comparison = compare_unconditional(old_checkpoint, datasets[2], datasets[3], output, h, 'cpu', rows)
    assert len(comparison) == len(rows)
    assert (output / 'figures/robustness_comparison.png').is_file()
    archive = export_final(output, tmp_path / 'exports', Path(__file__).resolve().parents[1])
    sums = verify_final_archive(archive)
    assert 'outputs/checkpoints/conditional_discriminator_best.pt' in sums
    assert 'source/notebooks/imagenet64_conditional_discriminator.ipynb' in sums
    assert 'source/requirements-conditional.txt' in sums
    assert not any('/uint8_cache/' in n or '/fake_caches/' in n for n in sums)
    restored = restore_final(archive, tmp_path / 'restored_run')
    last = restored / 'checkpoints/conditional_discriminator_last.pt'
    assert load_conditional_checkpoint(last)['global_step'] == 4
    # Complete-run resume is a no-op and keeps the selected best checkpoint.
    train_conditional(*datasets, restored, h, provenance, device='cpu', resume=last)


def test_notebook_schema_and_code_syntax():
    path = Path(__file__).resolve().parents[1] / 'notebooks/imagenet64_conditional_discriminator.ipynb'
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == 'code':
            compile(cell.source, f'{path.name}:cell{i}', 'exec')
            assert cell.execution_count is None and not cell.outputs
    source = '\n'.join(c.source for c in notebook.cells if c.cell_type == 'code')
    assert 'generation_action' not in source and 'generate_cache' not in source
    assert 'uvit_checkpoint' not in source and 'SAMPLER_QUALITY_ACCEPTABLE' not in source
