"""Full equal-prior validation and paired frequency/conditioning diagnostics."""
import csv
import io
from pathlib import Path
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from .augmentation import gaussian_blur
from .common import atomic_write, write_json
from .training import loader, metrics_from_logits, save_logits


def summarize(real, fake):
    metrics = metrics_from_logits(real, fake)
    # Rows: true fake, true real; columns: predicted fake, predicted real.
    metrics['confusion_matrix'] = [[int((fake < 0).sum()), int((fake >= 0).sum())],
                                   [int((real < 0).sum()), int((real >= 0).sum())]]
    metrics['confusion_matrix_labels'] = ['fake', 'real']
    return metrics


def write_csv(path, rows):
    if not rows:
        return
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda f: f.write(stream.getvalue().encode()))


def scalar_metrics(metrics):
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}


@torch.inference_mode()
def evaluate_conditional(model, real, fake, device, *, batch_size=128, workers=0,
                         conditional=True, transform=None, wrong_mapping=None,
                         per_class=True, description='Validation'):
    model.eval()
    outputs = {}
    start = time.perf_counter()
    for name, dataset in (('real', real), ('fake', fake)):
        scores, classes, supplied = [], [], []
        for images, labels in tqdm(loader(dataset, batch_size, workers), desc=f'{description} {name}', leave=False):
            images, labels = images.to(device), labels.to(device)
            if transform is not None:
                images = transform(images, name)
            conditions = labels if wrong_mapping is None else wrong_mapping.to(device)[labels]
            values = model(images, conditions) if conditional else model(images)
            scores.append(values.cpu().numpy())
            classes.append(labels.cpu().numpy())
            supplied.append(conditions.cpu().numpy())
        outputs[name + '_logits'] = np.concatenate(scores)
        outputs[name + '_classes'] = np.concatenate(classes)
        outputs[name + '_conditions'] = np.concatenate(supplied)
    metrics = summarize(outputs['real_logits'], outputs['fake_logits'])
    if per_class:
        metrics['per_class'] = {
            str(c): summarize(outputs['real_logits'][outputs['real_classes'] == c],
                              outputs['fake_logits'][outputs['fake_classes'] == c])
            for c in sorted(set(outputs['real_classes'].tolist()))}
    metrics['evaluation_seconds'] = time.perf_counter() - start
    return metrics, outputs


def save_evaluation(output, name, metrics, logits):
    output = Path(output)
    write_json(output / 'metrics' / (name + '.json'), metrics)
    save_logits(output / 'metrics' / (name + '_logits.npz'), logits)


def wrong_class_mapping(class_ids, seed):
    """Random derangement preserves the class histogram for balanced datasets."""
    ids = np.asarray(sorted(set(class_ids)))
    if len(ids) < 2:
        raise ValueError('Conditioning diagnostic requires at least two classes')
    order = np.random.default_rng(seed).permutation(ids)
    mapping = torch.arange(1000)
    mapping[torch.tensor(order)] = torch.tensor(np.roll(order, 1))
    return mapping


def conditioning_diagnostics(model, real, fake, output, config, device):
    correct, baseline = evaluate_conditional(model, real, fake, device,
        batch_size=config.evaluation_batch_size, workers=config.num_workers, description='Correct labels')
    mapping = wrong_class_mapping(baseline['real_classes'], config.seed + 819)
    wrong, changed = evaluate_conditional(model, real, fake, device,
        batch_size=config.evaluation_batch_size, workers=config.num_workers,
        wrong_mapping=mapping, description='Wrong labels')
    norms = model.class_embedding.weight.detach().norm(dim=1).cpu().numpy()
    result = {'correct': correct, 'wrong': wrong, 'mapping': mapping.tolist(), 'seed': config.seed + 819,
              'bce_change': wrong['bce'] - correct['bce'], 'auc_change': wrong['roc_auc'] - correct['roc_auc'],
              'embedding_norms': norms.tolist(), 'deltas': {},
              'interpretation': 'Wrong labels need not lower logits; these are conditional density ratios, not semantic match scores.'}
    for name in ('real', 'fake'):
        delta = changed[name + '_logits'] - baseline[name + '_logits']
        changed[name + '_logit_delta'] = delta
        result['deltas'][name] = {'mean_signed': float(delta.mean()), 'mean_absolute': float(abs(delta).mean()),
                                  'rms': float(np.sqrt(np.mean(delta ** 2))), 'max_absolute': float(abs(delta).max())}
    save_evaluation(output, 'conditioning_correct', correct, baseline)
    save_evaluation(output, 'conditioning_wrong', wrong, changed)
    write_json(Path(output) / 'metrics/conditioning_diagnostics.json', result)
    _conditioning_plot(output, norms, changed)
    return result


def robustness_diagnostics(model, real, fake, output, config, device, *, conditional=True, label='conditional'):
    """Compute each transformed domain once; combine the same aligned scores in four scenarios."""
    output = Path(output)
    baseline_metrics, baseline = evaluate_conditional(model, real, fake, device, conditional=conditional,
        batch_size=config.evaluation_batch_size, workers=config.num_workers, per_class=False,
        description=f'{label} robustness baseline')
    save_evaluation(output, f'{label}_robustness_baseline', baseline_metrics, baseline)
    rows = []
    for kind, sigmas in (('blur', config.blur_sigmas), ('noise', config.noise_sigmas)):
        for sigma in sigmas:
            generators = {name: torch.Generator(device=device).manual_seed(config.seed + offset)
                          for name, offset in (('real', 920), ('fake', 921))}
            def transform(images, domain):
                if kind == 'blur':
                    # Fixed 5x5 also for the old model; record truncation in the report.
                    return gaussian_blur(images, sigma, 5).clamp(-1, 1)
                noise = torch.randn(images.shape, dtype=images.dtype, device=images.device,
                                    generator=generators[domain])
                return (images + sigma * noise).clamp(-1, 1)
            if sigma == 0:
                changed = baseline
            else:
                _, changed = evaluate_conditional(model, real, fake, device, conditional=conditional,
                    batch_size=config.evaluation_batch_size, workers=config.num_workers, per_class=False,
                    transform=transform, description=f'{label} {kind} sigma={sigma:g}')
            paired = dict(changed)
            for name in ('real', 'fake'):
                paired[name + '_logit_delta'] = changed[name + '_logits'] - baseline[name + '_logits']
            save_logits(output / 'metrics' / f'{label}_{kind}_{sigma:g}_logits.npz', paired)
            for transform_real, transform_fake in ((False, False), (False, True), (True, False), (True, True)):
                r = (changed if transform_real else baseline)['real_logits']
                f = (changed if transform_fake else baseline)['fake_logits']
                metrics = summarize(r, f)
                row = {'model': label, 'kind': kind, 'sigma': float(sigma),
                       'transform_real': transform_real, 'transform_fake': transform_fake,
                       **scalar_metrics(metrics), 'mean_real_logit': float(r.mean()),
                       'mean_fake_logit': float(f.mean()), 'fake_as_real_fraction': float((f >= 0).mean())}
                for name, values in (('real', r), ('fake', f)):
                    delta = values - baseline[name + '_logits']
                    row[name + '_mean_logit_delta'] = float(delta.mean())
                    row[name + '_mean_absolute_logit_delta'] = float(abs(delta).mean())
                rows.append(row)
            print(f'{label} {kind} sigma={sigma:g}: paired evaluation complete', flush=True)
    write_json(output / 'metrics' / f'{label}_robustness.json', {
        'blur_kernel_size': 5, 'padding': 'reflect', 'noise_seed': config.seed,
        'note': 'Fixed 5x5 Gaussian is truncated for larger sigma; no reward-hacking guarantee.', 'rows': rows})
    write_csv(output / 'metrics' / f'{label}_robustness.csv', rows)
    _robustness_plot(output, rows, label)
    return rows


def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _conditioning_plot(output, norms, changed):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(norms, bins=40)
    axes[0].set(xlabel='Class embedding L2 norm', ylabel='Classes')
    for domain in ('real', 'fake'):
        axes[1].hist(changed[domain + '_logit_delta'], bins=50, alpha=.5, label=domain)
    axes[1].set(xlabel='Wrong label logit - correct label logit', ylabel='Images')
    axes[1].legend()
    path = Path(output) / 'figures/conditioning.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _robustness_plot(output, rows, label):
    plt = _pyplot()
    for kind in ('blur', 'noise'):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for tr, tf in ((False, False), (False, True), (True, False), (True, True)):
            subset = [r for r in rows if r['kind'] == kind and r['transform_real'] == tr and r['transform_fake'] == tf]
            name = f'real {"+T" if tr else "clean"}, fake {"+T" if tf else "clean"}'
            for ax, metric in zip(axes.flat, ('mean_fake_logit', 'mean_real_logit', 'roc_auc', 'fake_as_real_fraction')):
                ax.plot([r['sigma'] for r in subset], [r[metric] for r in subset], marker='o', label=name)
                ax.set(xlabel=f'{kind} sigma', ylabel=metric)
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        path = Path(output) / 'figures' / f'{label}_{kind}_robustness.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path); plt.close(fig)


def training_plots(output, history, steps, before=None, after=None):
    plt = _pyplot()
    output = Path(output)
    (output / 'figures').mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    x = [r['step'] for r in history]
    for ax, key in zip(axes.flat[:3], ('bce', 'roc_auc', 'balanced_accuracy')):
        for domain in ('train', 'validation'):
            ax.plot(x, [r[domain][key] for r in history], label=domain)
        ax.set(xlabel='Optimizer step', ylabel=key); ax.legend()
    sx = [s['step'] for s in steps]
    for ax, key in zip(axes.flat[3:], ('gradient_norm', 'embedding_gradient_norm', 'images_per_second')):
        ax.plot(sx, [s[key] for s in steps]); ax.set(xlabel='Optimizer step', ylabel=key)
    fig.tight_layout(); fig.savefig(output / 'figures/training_curves.png'); plt.close(fig)
    if before is not None and after is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, data, title in zip(axes, (before, after), ('Before training', 'Best checkpoint')):
            for domain in ('real', 'fake'):
                ax.hist(data[domain + '_logits'], bins=60, density=True, alpha=.5, label=domain)
            ax.set(title=title, xlabel='Raw real/fake logit', ylabel='Density'); ax.legend()
        fig.tight_layout(); fig.savefig(output / 'figures/logit_distributions.png'); plt.close(fig)
