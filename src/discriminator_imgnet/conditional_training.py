"""FP32 projection-discriminator training with exact optimizer-step resume."""
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .augmentation import DiscriminatorAugmentation
from .checkpoint_store import CheckpointStore
from .common import PREPROCESS, fingerprint, write_json
from .conditional import CONDITIONAL_ARCHITECTURE, ConditionalDiscriminator, warm_start
from .conditional_evaluation import (evaluate_conditional, save_evaluation, scalar_metrics,
                                     write_csv)
from .data import PairedDataset
from .evaluation_subset import diagnostic_subsets
from .training import restore_rng, rng_states, seed_everything

PREFIX = 'conditional_discriminator'


def load_conditional_checkpoint(path, model=None, optimizer=None, *, device='cpu', config=None,
                                provenance=None, augmentation_generator=None):
    """Trusted .pt only. A last file is portable; the atomic store index repairs aliases in-place."""
    path = Path(path)
    store = CheckpointStore(path.parent, alias_prefix=PREFIX)
    store.recover()
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if (payload.get('format_version') != 1 or payload.get('architecture') != CONDITIONAL_ARCHITECTURE
            or payload.get('preprocessing') != PREPROCESS or payload.get('num_classes') != 1000):
        raise ValueError('Conditional checkpoint architecture/preprocessing mismatch')
    if config is not None and payload['hyperparameters'] != config.to_dict():
        raise ValueError('Resume configuration differs')
    if provenance is not None and payload['provenance'] != provenance:
        raise ValueError('Resume dataset/code/initialization provenance differs')
    if model is not None:
        model.load_state_dict(payload['model'], strict=True)
        model.to(device)
    if optimizer is not None:
        optimizer.load_state_dict(payload['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and key != 'step':
                    state[key] = value.to(device)
        restore_rng(payload['rng_states'])
        if augmentation_generator is None:
            raise ValueError('Resume requires the augmentation generator')
        augmentation_generator.set_state(payload['augmentation_rng_state'].cpu())
    return payload


def _check_splits(real_train, fake_train, real_val, fake_val):
    rt, rv = real_train.rows, real_val.rows
    if (any(r['split'] != 'train' for r in rt) or any(r['split'] != 'val' for r in rv)
            or {r['path'] for r in rt} & {r['path'] for r in rv}
            or {r['sha256'] for r in rt} & {r['sha256'] for r in rv}
            or set(fake_train.sample_ids) & set(fake_val.sample_ids)):
        raise ValueError('Training/validation split leakage')


def train_conditional(real_train, fake_train, real_val, fake_val, output, config, provenance,
                      *, device='cuda:0', resume=None, warm_start_path=None, stop_after_steps=None):
    """One epoch visits every real training row; fake reuse stays class balanced.

    stop_after_steps is an interruption hook for smoke/resume tests, NOT an extra
    validation or an early-stopping event. Last always contains the next cursor.
    """
    _check_splits(real_train, fake_train, real_val, fake_val)
    output = Path(output)
    if not resume and ((output / 'checkpoints/checkpoint_index.json').exists()
                       or any((output / 'checkpoints').rglob('*.pt'))
                       or (output / 'metrics/before_training.json').exists()):
        raise ValueError('Existing training results; resume or choose a separate OUTPUT_ROOT')
    for name in ('checkpoints', 'metrics', 'figures', 'logs'):
        (output / name).mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    model = ConditionalDiscriminator().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    augmentation = DiscriminatorAugmentation(config.augmentation)
    generator = torch.Generator(device=device).manual_seed(config.seed + 104729)
    criterion = nn.BCEWithLogitsLoss()
    store = CheckpointStore(output / 'checkpoints', alias_prefix=PREFIX)
    store.recover()
    diagnostic_real, diagnostic_fake, subset_id = diagnostic_subsets(real_train, fake_train,
        output / 'metrics/train_diagnostic_manifest.json', seed=config.seed,
        real_per_class=config.diagnostic_real_per_class, fake_per_class=config.diagnostic_fake_per_class)
    epoch, cursor, step, bad_checks = 0, 0, 0, 0
    history, steps, latest, best, best_bce, stopped = [], [], None, None, None, False
    total_train_seconds, total_validation_seconds = 0., 0.
    previous_wall_seconds = 0.
    session_start = time.perf_counter()
    initialization = {'mode': 'scratch'}

    def evaluate_pair(number):
        start = time.perf_counter()
        train, train_scores = evaluate_conditional(model, diagnostic_real, diagnostic_fake, device,
            batch_size=config.evaluation_batch_size, workers=config.num_workers, description='Train diagnostic')
        val, val_scores = evaluate_conditional(model, real_val, fake_val, device,
            batch_size=config.evaluation_batch_size, workers=config.num_workers, description='Full validation')
        save_evaluation(output, f'train_step_{number:09d}', train, train_scores)
        save_evaluation(output, f'validation_step_{number:09d}', val, val_scores)
        return train, val, val_scores, time.perf_counter() - start

    def write_histories():
        write_json(output / 'metrics/training_history.json', history)
        write_json(output / 'metrics/optimizer_steps.json', steps)
        write_csv(output / 'metrics/optimizer_steps.csv', steps)
        write_csv(output / 'metrics/training_history.csv', [
            {'step': row['step'], 'epoch': row['epoch'], 'validation_seconds': row['validation_seconds'],
             **{'train_' + k: v for k, v in row['train'].items()},
             **{'validation_' + k: v for k, v in row['validation'].items()}}
            for row in history])

    def commit(is_best=False):
        current = latest is not None and latest['step'] == step
        payload = {'format_version': 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                   'optimizer_name': 'AdamW', 'loss': 'BCEWithLogitsLoss',
                   'architecture': CONDITIONAL_ARCHITECTURE, 'num_classes': 1000,
                   'hyperparameters': config.to_dict(), 'augmentation': config.to_dict()['augmentation'],
                   'precision': 'float32', 'epoch': epoch, 'next_batch': cursor, 'global_step': step,
                   'rng_states': rng_states(), 'augmentation_rng_state': generator.get_state(),
                   'best_validation_bce': best_bce, 'best_validation_metrics': best,
                   'validation_metrics': latest['metrics'] if current else None,
                   'validation_step': step if current else None, 'latest_validation': latest,
                   'bad_validation_checks': bad_checks, 'early_stopped': stopped,
                   'history': history, 'steps': steps, 'initialization': initialization,
                   'train_seconds': total_train_seconds, 'validation_seconds': total_validation_seconds,
                   'training_wall_seconds': previous_wall_seconds + time.perf_counter() - session_start,
                   'diagnostic_subset_identity': subset_id, 'preprocessing': PREPROCESS,
                   'dataset_identities': {k: provenance.get(k) for k in ('real_identity', 'fake_identity')},
                   'git_commit': provenance.get('project', {}).get('commit'), 'provenance': provenance}
        store.commit(payload, is_best=is_best)
        # Construct a genuinely new model and verify all tensors after deserialization.
        # Keep verification from consuming the training RNG stream.
        with torch.random.fork_rng(devices=[]):
            fresh = ConditionalDiscriminator()
            loaded = load_conditional_checkpoint(output / f'checkpoints/{PREFIX}_last.pt', fresh)
            for key, value in model.state_dict().items():
                if not torch.equal(value.detach().cpu(), fresh.state_dict()[key]):
                    raise ValueError(f'Checkpoint roundtrip changed tensor {key}')
            if loaded['global_step'] != step:
                raise ValueError('Checkpoint step mismatch')
        write_histories()

    if resume:
        state = load_conditional_checkpoint(resume, model, optimizer, device=device, config=config,
                                            provenance=provenance, augmentation_generator=generator)
        if state['diagnostic_subset_identity'] != subset_id:
            raise ValueError('Resume diagnostic membership differs')
        epoch, cursor, step = state['epoch'], state['next_batch'], state['global_step']
        history, steps = state['history'], state['steps']
        latest, best, best_bce = state['latest_validation'], state['best_validation_metrics'], state['best_validation_bce']
        bad_checks, stopped = state['bad_validation_checks'], state['early_stopped']
        initialization = state['initialization']
        total_train_seconds, total_validation_seconds = state['train_seconds'], state['validation_seconds']
        previous_wall_seconds = state['training_wall_seconds']
        # A standalone last checkpoint carries resume state, but preserving best
        # requires the same run directory (or a restored final-complete archive).
        recovered = store.recover()
        if recovered is None or recovered['best'] is None:
            raise ValueError('Resume requires the original run/checkpoint store including best; restore the complete export')
        write_histories()
    else:
        if warm_start_path:
            samples = [real_val[i] for i in range(min(16, len(real_val)))]
            x = torch.stack([x for x, _ in samples]).to(device)
            y = torch.tensor([y for _, y in samples], device=device)
            initialization = {'mode': 'unconditional_warm_start', **warm_start(model, warm_start_path, x, y)}
        write_json(output / 'initialization.json', initialization)
        train, val, scores, seconds = evaluate_pair(0)
        save_evaluation(output, 'before_training', val, scores)
        latest = {'step': 0, 'metrics': val}
        best, best_bce = val, val['bce']
        total_validation_seconds += seconds
        history.append({'step': 0, 'epoch': 0, 'train': scalar_metrics(train),
                        'validation': scalar_metrics(val), 'validation_seconds': seconds})
        commit(is_best=True)

    total_steps = config.epochs * ((len(real_train) + config.real_batch_size - 1) // config.real_batch_size)
    print(f'Projection CNN: {sum(p.numel() for p in model.parameters()):,} parameters; FP32; {device}', flush=True)
    while epoch < config.epochs and not stopped:
        pair = PairedDataset(real_train, fake_train, epoch, config.seed)
        order = torch.randperm(len(pair), generator=torch.Generator().manual_seed(config.seed + epoch)).tolist()
        batches = [order[i:i + config.real_batch_size] for i in range(0, len(order), config.real_batch_size)]
        train_loader = DataLoader(pair, batch_sampler=batches[cursor:], num_workers=config.num_workers,
            pin_memory=torch.device(device).type == 'cuda', generator=torch.Generator().manual_seed(1729 + epoch))
        if torch.device(device).type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        iteration_start = time.perf_counter()
        for real, fake, classes in train_loader:
            start = iteration_start  # include fetching the next batch; exclude validation/checkpoint overhead
            model.train()
            x = torch.cat((real, fake)).to(device, non_blocking=True)
            y = torch.cat((classes, classes)).to(device, non_blocking=True)
            labels = torch.cat((torch.ones(len(real)), torch.zeros(len(fake)))).to(device)
            x = augmentation(x, generator=generator)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, y), labels)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            embedding_grad = model.class_embedding.weight.grad.detach().norm().item()
            per_embedding_grad = model.class_embedding.weight.grad.detach().norm(dim=1).cpu().numpy()
            norm = nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            if torch.device(device).type == 'cuda':
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - start
            total_train_seconds += seconds
            step += 1
            cursor += 1
            row = {'step': step, 'epoch': epoch, 'train_augmented_bce': float(loss.detach()),
                   'gradient_norm': float(norm), 'embedding_gradient_norm': embedding_grad,
                   'embedding_weight_norm': float(model.class_embedding.weight.detach().norm()),
                   'step_seconds': seconds, 'steps_per_second': 1 / seconds,
                   'images_per_second': 2 * len(real) / seconds,
                   'peak_gpu_allocated_gib': (torch.cuda.max_memory_allocated(device) / 2**30
                                              if torch.device(device).type == 'cuda' else 0.),
                   'peak_gpu_reserved_gib': (torch.cuda.max_memory_reserved(device) / 2**30
                                             if torch.device(device).type == 'cuda' else 0.),
                   'training_seconds': total_train_seconds, 'validation_seconds': total_validation_seconds}
            # Include expected remaining periodic validation, based on measurements.
            mean_val = total_validation_seconds / max(1, len(history))
            row['estimated_remaining_seconds'] = max(0, total_steps - step) * (
                total_train_seconds / step + mean_val / config.validation_interval_steps)
            steps.append(row)
            if step % config.log_every_steps == 0 or step == 1:
                print(f"step {step}/{total_steps}: BCE={row['train_augmented_bce']:.5f}, "
                      f"{row['steps_per_second']:.2f} steps/s, {row['images_per_second']:.1f} images/s, "
                      f"GPU={row['peak_gpu_allocated_gib']:.3f} GiB, ETA~{row['estimated_remaining_seconds'] / 60:.1f} min", flush=True)
            epoch_done = cursor == len(batches)
            improved = False
            validate = epoch_done or step % config.validation_interval_steps == 0
            if validate:
                train, val, _, seconds = evaluate_pair(step)
                total_validation_seconds += seconds
                latest = {'step': step, 'metrics': val}
                improved = val['bce'] < best_bce
                if improved:
                    best, best_bce, bad_checks = val, val['bce'], 0
                else:
                    bad_checks += 1
                stopped = bad_checks >= config.patience
                history.append({'step': step, 'epoch': epoch, 'train': scalar_metrics(train),
                                'validation': scalar_metrics(val), 'validation_seconds': seconds})
                write_json(output / f'metrics/class_embeddings_step_{step:09d}.json', {
                    'weight_norms': model.class_embedding.weight.detach().norm(dim=1).cpu().tolist(),
                    'last_batch_gradient_norms_before_clipping': per_embedding_grad.tolist(),
                    'step': step, 'last_batch_classes': sorted(set(classes.tolist()))})
                print(f"validation step {step}: BCE={val['bce']:.6f}, AUC={val['roc_auc']:.6f}, "
                      f"balanced accuracy={val['balanced_accuracy']:.5f}, {seconds:.1f}s, patience={bad_checks}/{config.patience}", flush=True)
            if epoch_done:
                write_json(output / f'metrics/epoch_{epoch:03d}_pairing.json', pair.reuse_stats())
                epoch, cursor = epoch + 1, 0
            interrupt = stop_after_steps is not None and step >= stop_after_steps
            if validate or step % config.checkpoint_every_steps == 0 or interrupt:
                commit(is_best=improved)
            if stopped or epoch_done or interrupt:
                break
            iteration_start = time.perf_counter()
        if stop_after_steps is not None and step >= stop_after_steps:
            break
    write_json(output / 'metrics/runtime_summary.json', {
        'optimizer_steps': step, 'training_seconds_including_data_loading': total_train_seconds,
        'training_diagnostic_and_validation_seconds': total_validation_seconds,
        'training_wall_seconds': previous_wall_seconds + time.perf_counter() - session_start,
        'early_stopped': stopped, 'completed_epochs': epoch, 'next_batch': cursor,
        'mean_steps_per_training_second': step / total_train_seconds if total_train_seconds else 0.,
        'device': str(device), 'precision': 'float32',
        'eta_note': 'Upper estimate without early stopping; periodic validation included, export excluded.'})
    return model, history, steps
