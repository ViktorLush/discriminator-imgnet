"""Notebook orchestration and small, checksummed, generator-free result exports."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import time
import zipfile

import numpy as np
import torch

from .artifacts import record_environment, source_files
from .augmentation import DiscriminatorAugmentation
from .common import atomic_write, read_json, sha256, write_json
from .conditional import ConditionalDiscriminator, load_unconditional
from .conditional_data import _safe_relative, progress
from .conditional_evaluation import (evaluate_conditional, robustness_diagnostics,
    save_evaluation, training_plots, write_csv)
from .conditional_training import PREFIX, load_conditional_checkpoint
from .provenance import project_provenance


class _Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.file.write(text)
        self.file.flush()
        return self.stream.write(text)

    def flush(self):
        self.file.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_logging(output):
    """Keep Python stdout/stderr (including progress) as notebook-visible text and a log."""
    path = Path(output) / 'logs/run.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(sys.stdout, _Tee):
        return
    file = path.open('a', buffering=1)
    sys.stdout, sys.stderr = _Tee(sys.stdout, file), _Tee(sys.stderr, file)
    print(f'Conditional experiment session: {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}', flush=True)


def initialize_run(output, source, config, dataset_provenance, *, warm_start_path=None,
                   require_clean=True):
    output, source = Path(output), Path(source)
    project = project_provenance(source, require_clean=require_clean)
    # Only training/evaluation source defines this experiment. Notebook outputs and
    # runtime paths do not change the scientific identity on relocation/resume.
    provenance = {**dataset_provenance, 'project': project,
                  'source_sha256': {p.relative_to(source).as_posix(): sha256(p)
                                    for p in sorted((source / 'src').rglob('*.py'))},
                  'initialization': {'mode': 'warm_start' if warm_start_path else 'scratch',
                                     'unconditional_sha256': sha256(warm_start_path) if warm_start_path else None}}
    effective = {'training': config.to_dict(), 'architecture': 'projection CNN 645633 parameters',
                 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss',
                 'precision': 'float32', 'num_classes': 1000, 'real_label': 1, 'fake_label': 0,
                 'validation_bce': '0.5 * mean(real BCE) + 0.5 * mean(fake BCE)'}
    for name, value in (('config.json', effective), ('dataset_provenance.json', provenance)):
        path = output / name
        if path.exists() and read_json(path) != value:
            raise ValueError(f'Existing {name} differs; use a new OUTPUT_ROOT')
    # Check every identity before touching committed configuration/provenance.
    write_json(output / 'config.json', effective)
    write_json(output / 'dataset_provenance.json', provenance)
    record_environment(output, source)
    return provenance


def visualize_augmentations(real, fake, output, config, device='cpu'):
    from .diagnostics import image_grid
    images, titles = [], []
    for domain, dataset in (('real', real), ('fake', fake)):
        # Spread over original ordered class IDs rather than previewing one class.
        indices = np.linspace(0, len(dataset) - 1, min(8, len(dataset)), dtype=int)
        samples = [dataset[int(i)] for i in indices]
        x = torch.stack([x for x, _ in samples]).to(device)
        gen = torch.Generator(device=device).manual_seed(config.seed + 741)
        aug = DiscriminatorAugmentation(config.augmentation)(x, generator=gen)
        for name, batch in (('original', x), ('augmented', aug)):
            images.extend(batch.add(1).mul(127.5).round().byte().cpu().numpy())
            titles.extend(f'{domain} {name} | y={y}' for _, y in samples)
    path = Path(output) / 'figures/original_and_augmented.png'
    image_grid(images, titles, path)
    return path


def final_evaluation(output, real_val, fake_val, config, device):
    output = Path(output)
    model = ConditionalDiscriminator().to(device)
    state = load_conditional_checkpoint(output / f'checkpoints/{PREFIX}_best.pt', model, device=device)
    metrics, scores = evaluate_conditional(model, real_val, fake_val, device,
        batch_size=config.evaluation_batch_size, workers=config.num_workers, description='Best checkpoint')
    metrics.update(selected_step=state['global_step'], selected_epoch=state['epoch'],
                   selection='minimum equal-prior unaugmented validation BCE',
                   checkpoint_sha256=sha256(output / f'checkpoints/{PREFIX}_best.pt'))
    save_evaluation(output, 'final', metrics, scores)
    last = load_conditional_checkpoint(output / f'checkpoints/{PREFIX}_last.pt')
    with np.load(output / 'metrics/before_training_logits.npz', allow_pickle=False) as data:
        before = {k: data[k].copy() for k in data.files}
    training_plots(output, last['history'], last['steps'], before, scores)
    return model, metrics


def compare_unconditional(path, real, fake, output, config, device, conditional_rows):
    model = load_unconditional(path, device)
    metrics, logits = evaluate_conditional(model, real, fake, device, conditional=False,
        batch_size=config.evaluation_batch_size, workers=config.num_workers, description='Old unconditional')
    metrics['checkpoint_sha256'] = sha256(path)
    save_evaluation(output, 'unconditional_final', metrics, logits)
    rows = robustness_diagnostics(model, real, fake, output, config, device,
                                   conditional=False, label='unconditional')
    write_csv(Path(output) / 'metrics/robustness_comparison.csv', conditional_rows + rows)
    from .conditional_evaluation import _pyplot
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind in zip(axes, ('blur', 'noise')):
        for name, values in (('conditional + augmentation', conditional_rows), ('unconditional', rows)):
            subset = [r for r in values if r['kind'] == kind and not r['transform_real'] and r['transform_fake']]
            ax.plot([r['sigma'] for r in subset], [r['fake_as_real_fraction'] for r in subset], marker='o', label=name)
        ax.set(xlabel=f'{kind} sigma (fake only)', ylabel='Fraction fake predicted real'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(Path(output) / 'figures/robustness_comparison.png'); plt.close(fig)
    write_json(Path(output) / 'metrics/comparison_interpretation.json', {
        'unconditional_checkpoint_sha256': sha256(path),
        'note': 'Joint effect of conditioning and augmentation. Isolate augmentation using a separate conditional run with augmentation.enabled=False. Reward hacking needs a later GRPO experiment.'})
    return rows


def _export_source(source):
    # Do not silently include the user's untracked executed reference notebook or
    # unrelated large artifacts. Save the runnable notebook plus package/docs/tests.
    return [name for name in source_files(source) + ['requirements-conditional.txt']
            if not name.startswith('notebooks/') or name == 'notebooks/imagenet64_conditional_discriminator.ipynb']


def export_final(output, export_dir, source):
    output, export_dir, source = Path(output).resolve(), Path(export_dir).resolve(), Path(source).resolve()
    if export_dir.is_relative_to(output):
        raise ValueError('EXPORT_DIR must be outside OUTPUT_ROOT')
    for name in ('best', 'last'):
        path = output / f'checkpoints/{PREFIX}_{name}.pt'
        with torch.random.fork_rng(devices=[]):
            load_conditional_checkpoint(path, ConditionalDiscriminator())
    readme = '''# Conditional ImageNet64 discriminator experiment

Real=1, fake=0; raw logits; 1000 original zero-based ImageNet conditions.
Best selection: minimum equal-prior BCE on the full unaugmented validation split.
Checkpoints include optimizer, exact cursor, RNG, configuration and provenance.
To resume: restore this archive with restore_final(), attach the same datasets,
and use the same recorded Git commit, initialization and configuration. Then
resume from outputs/checkpoints/conditional_discriminator_last.pt (restored under OUTPUT_ROOT).

See config.json, dataset_provenance.json, environment.json, metrics/, figures/,
logs/ and source/notebooks/imagenet64_conditional_discriminator.ipynb.
Blur diagnostics use the same reflect-padded 5x5 Gaussian for both models;
large sigmas are truncated by this finite kernel. Noise is seeded and clipped.
Wrong conditions need not lower logits. Per-class metrics (10 real / 4 fake)
have high uncertainty. Augmentation estimates transformed density ratios.
Accuracy alone does not establish robustness or eliminate reward hacking.
Only a subsequent GRPO experiment can test the latter claim.
No datasets, original ImageNet, U-ViT weights, or generation are included.
'''
    atomic_write(output / 'README.md', lambda f: f.write(readme.encode()))
    allowed_files = ('config.json', 'dataset_provenance.json', 'environment.json',
                     'environment_requirements.txt', 'initialization.json', 'README.md')
    entries = {'outputs/' + name: output / name for name in allowed_files if (output / name).is_file()}
    for directory in ('checkpoints', 'metrics', 'figures', 'logs'):
        for path in sorted((output / directory).rglob('*')):
            if path.is_file() and path.suffix != '.tmp':
                entries['outputs/' + path.relative_to(output).as_posix()] = path
    entries.update({'source/' + name: source / name for name in _export_source(source) if (source / name).is_file()})
    archive = export_dir / 'conditional_discriminator_final_complete.zip'
    with progress('Writing final complete ZIP'):
        def writer(dest):
            with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
                sums = {}
                for name, path in sorted(entries.items()):
                    # Snapshot each file once; tee logs can change while exporting.
                    content = path.read_bytes()
                    z.writestr(name, content)
                    sums[name] = hashlib.sha256(content).hexdigest()
                z.writestr('SHA256SUMS.json', json.dumps(sums, sort_keys=True, indent=2))
        atomic_write(archive, writer)
        verify_final_archive(archive)
    write_json(str(archive) + '.json', {'sha256': sha256(archive), 'bytes': archive.stat().st_size})
    print('Verified final archive:', archive, flush=True)
    return archive


def verify_final_archive(archive):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError('Duplicate final ZIP entries')
        for name in names:
            _safe_relative(name)
        sums = json.loads(z.read('SHA256SUMS.json'))
        if set(sums) != set(names) - {'SHA256SUMS.json'}:
            raise ValueError('Final ZIP manifest differs from members')
        for name, digest in sums.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f'Final ZIP checksum mismatch: {name}')
        if z.testzip() is not None:
            raise ValueError('Final ZIP CRC failure')
    return sums


def restore_final(archive, output):
    """Restore an export's outputs, including atomic checkpoint store, to an empty run."""
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Restore requires an empty OUTPUT_ROOT')
    with progress('Verifying/restoring conditional run ZIP'):
        sums = verify_final_archive(archive)
        with zipfile.ZipFile(archive) as z:
            for name in sums:
                if name.startswith('outputs/'):
                    relative = Path(*PurePosixPath(name).parts[1:])
                    target = (output / relative).resolve()
                    if not target.is_relative_to(output):
                        raise ValueError('Unsafe final export target')
                    atomic_write(target, lambda f, n=name: f.write(z.read(n)))
    return output
