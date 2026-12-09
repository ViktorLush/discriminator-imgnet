"""Synthetic CPU integration only. Never reports ImageNet training results."""
import argparse
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

from .artifacts import export_snapshot
from .common import fingerprint, write_json
from .conditional_config import ConditionalConfig
from .conditional_data import load_datasets, resolve_bundle
from .conditional_evaluation import conditioning_diagnostics, robustness_diagnostics
from .conditional_pipeline import export_final, final_evaluation, visualize_augmentations
from .conditional_training import train_conditional
from .data import prepare_manifests
from .fake_cache import cache_header, prepare_cache, sample_plan, save_shard, shard_plan
from .real_cache import prepare_real_cache


def synthetic_bundles(output):
    """Build small test inputs using the EXISTING manifest/cache writers."""
    output = Path(output)
    root = output / 'synthetic_sources'
    index = {str(c): [f'n{c:08d}', f'SYNTHETIC_{c}'] for c in range(1000)}
    index_path = output / 'synthetic_index.json'
    write_json(index_path, index)
    rng = np.random.default_rng(42)
    for split, count in (('train', 4), ('val', 2)):
        for c in range(1000):
            directory = root / split / index[str(c)][0]
            directory.mkdir(parents=True, exist_ok=True)
            if c in (2, 9):
                for i in range(count):
                    pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(directory / f'{index[str(c)][0]}_{i}.png')
    real_root = output / 'canonical_real'
    rt, rv, _, _ = prepare_manifests(root, real_root / 'manifests', index_path,
        'SYNTHETIC_TEST_ONLY', train_per_class=4, val_per_class=2, selected_class_ids=[2, 9])
    for split, rows in (('train', rt), ('val', rv)):
        prepare_real_cache(root, rows, real_root / 'uint8_cache' / split, shard_size=3)
    header = cache_header(sample_plan([2, 9], 2, 1), {'SYNTHETIC': True}, {'SYNTHETIC': True}, shard_size=4)
    fake_root = output / 'fake_caches' / fingerprint(header)[:20]
    prepare_cache(fake_root, header)
    for name, rows in shard_plan(header['plan'], header['shard_size']):
        save_shard(fake_root / name, rows, rng.integers(0, 256, (len(rows), 3, 64, 64), dtype=np.uint8), header)
    # Prove the training/evaluation run cannot fall back to source images.
    shutil.rmtree(root)
    return real_root, fake_root


def run_synthetic_smoke(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose an empty synthetic smoke directory')
    torch.set_num_threads(1)
    real, fake = synthetic_bundles(output / 'inputs')
    snapshots = output / 'input_exports'
    real_zip = export_snapshot(real.parent, snapshots, 'canonical_real_uint8', [real.relative_to(real.parent)])
    fake_zip = export_snapshot(fake.parent.parent, snapshots, 'fake_synthetic', [fake.relative_to(fake.parent.parent)])
    real = resolve_bundle(real_zip, 'real', output, output / 'restored_inputs')
    fake = resolve_bundle(fake_zip, 'fake', output, output / 'restored_inputs')
    datasets, provenance = load_datasets(real, fake, canonical=False, expected_real_identity=None, expected_fake_identity=None)
    provenance['purpose'] = 'SYNTHETIC CPU ONLY; no ImageNet quality/robustness claims'
    config = ConditionalConfig(real_batch_size=2, epochs=1, num_workers=0,
        checkpoint_every_steps=1, validation_interval_steps=2, patience=10,
        evaluation_batch_size=4, blur_sigmas=(0., .5), noise_sigmas=(0., .02))
    run = output / 'run'
    write_json(run / 'config.json', config.to_dict())
    write_json(run / 'dataset_provenance.json', provenance)
    visualize_augmentations(datasets[0], datasets[1], run, config)
    train_conditional(*datasets, run, config, provenance, device='cpu', stop_after_steps=1)
    train_conditional(*datasets, run, config, provenance, device='cpu',
        resume=run / 'checkpoints/conditional_discriminator_last.pt')
    model, _ = final_evaluation(run, datasets[2], datasets[3], config, 'cpu')
    robustness_diagnostics(model, datasets[2], datasets[3], run, config, 'cpu')
    conditioning_diagnostics(model, datasets[2], datasets[3], run, config, 'cpu')
    archive = export_final(run, output / 'exports', Path(__file__).resolve().parents[2])
    report = {'status': 'passed', 'purpose': provenance['purpose'], 'archive': str(archive),
              'optimizer_steps': 4, 'datasets_loaded_from_zip': True,
              'source_images_removed_before_loading': True}
    write_json(output / 'synthetic_smoke_report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    print(run_synthetic_smoke(parser.parse_args().output))
