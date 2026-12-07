"""Equal-prior BCE training, held-out diagnostics and resumable checkpoints."""
import csv
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader

from .common import PREPROCESS, atomic_write, fingerprint, read_json, sha256, write_json
from .data import PairedDataset
from .discriminator import ARCHITECTURE, Discriminator
from .checkpoint_store import CheckpointStore
from .evaluation_subset import diagnostic_subsets
from .config import training_defaults


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def rng_states():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch_cpu"].cpu())
    if states["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in states["torch_cuda"]])


def logit_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std()),
            "quantiles": {str(q): float(np.quantile(values, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)},
            "abs_logit_gt_10": float((np.abs(values) > 10).mean()),
            "probability_saturated_001": float((np.abs(values) > math.log(999)).mean())}


def metrics_from_logits(real_logits, fake_logits):
    """BCE is 1/2 mean(real) + 1/2 mean(fake), even when counts differ."""
    r, f = np.asarray(real_logits, dtype=np.float64), np.asarray(fake_logits, dtype=np.float64)
    if len(r) == 0 or len(f) == 0 or not np.isfinite(r).all() or not np.isfinite(f).all():
        raise ValueError("Empty/nonfinite evaluation logits")
    real_acc, fake_acc = float((r >= 0).mean()), float((f < 0).mean())
    return {"bce": float(.5 * np.logaddexp(0, -r).mean() + .5 * np.logaddexp(0, f).mean()),
            "roc_auc": float(roc_auc_score(np.r_[np.ones(len(r)), np.zeros(len(f))], np.r_[r, f])),
            "balanced_accuracy": .5 * (real_acc + fake_acc),
            "real_accuracy": real_acc, "fake_accuracy": fake_acc,
            "real_count": len(r), "fake_count": len(f),
            "real_logits": logit_summary(r), "fake_logits": logit_summary(f)}


def loader(dataset, batch_size, workers=0, **kwargs):
    # A separate generator means DataLoader iterator creation never consumes the
    # model's RNG stream; this matters for exact optimizer-step resume.
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                      pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(1729), **kwargs)


@torch.inference_mode()
def evaluate(model, real, fake, device, batch_size=128, workers=0):
    model.eval()
    outputs = {}
    for name, dataset in (("real", real), ("fake", fake)):
        logits, classes = [], []
        for images, c in loader(dataset, batch_size, workers):
            scores = model(images.to(device, non_blocking=True))
            logits.append(scores.cpu().numpy())
            classes.append(c.numpy())
        outputs[name + "_logits"] = np.concatenate(logits)
        outputs[name + "_classes"] = np.concatenate(classes)
    metrics = metrics_from_logits(outputs["real_logits"], outputs["fake_logits"])
    per_class = {}
    for c in sorted(set(outputs["real_classes"].tolist())):
        per_class[str(c)] = metrics_from_logits(
            outputs["real_logits"][outputs["real_classes"] == c],
            outputs["fake_logits"][outputs["fake_classes"] == c])
    metrics["per_class"] = per_class
    return metrics, outputs


def save_logits(path, outputs):
    atomic_write(path, lambda f: np.savez_compressed(f, **outputs))


def checkpoint_payload(model, optimizer, *, hyperparameters, provenance, epoch, next_batch,
                    global_step, best_bce, validation_metrics, history, epoch_accumulator=None,
                    complete_epoch=False, early_stopped=False, validation_step=None,
                    latest_validation=None, budget_exhausted=False):
    if validation_metrics is not None and validation_step is None:
        validation_step = global_step
    payload = {"format_version": 2, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "architecture": ARCHITECTURE, "hyperparameters": hyperparameters,
               "epoch": epoch, "next_batch": next_batch, "complete_epoch": complete_epoch,
               "global_step": global_step, "best_validation_bce": best_bce,
               "seed": hyperparameters["seed"], "rng_states": rng_states(),
               "validation_metrics": validation_metrics, "history": history,
               "epoch_accumulator": epoch_accumulator, "early_stopped": early_stopped,
               "preprocessing": PREPROCESS, "provenance": provenance}
    payload.update(validation_step=validation_step, latest_validation=latest_validation,
                   budget_exhausted=budget_exhausted)
    return payload


def save_checkpoint(path, model, optimizer, **kwargs):
    payload = checkpoint_payload(model, optimizer, **kwargs)
    atomic_write(path, lambda f: torch.save(payload, f))


def load_checkpoint(path, model, optimizer=None, device="cpu", expected_provenance=None,
                    expected_hyperparameters=None):
    # Our own checkpoints contain Python/NumPy RNG state. Only load trusted files.
    path = Path(path)
    if path.name in ("discriminator_last.pt", "discriminator_best.pt"):
        CheckpointStore(path.parent).recover()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["architecture"] != ARCHITECTURE or checkpoint["preprocessing"] != PREPROCESS:
        raise ValueError("Checkpoint architecture/preprocessing mismatch")
    if expected_provenance is not None and checkpoint["provenance"] != expected_provenance:
        raise ValueError("Checkpoint dataset/U-ViT/sampler provenance differs")
    if expected_hyperparameters is not None and checkpoint["hyperparameters"] != expected_hyperparameters:
        raise ValueError("Resume hyperparameters differ")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                # Adam step counters remain on CPU for the default noncapturable AdamW.
                if torch.is_tensor(value) and key != "step":
                    state[key] = value.to(device)
        restore_rng(checkpoint["rng_states"])
    return checkpoint


def write_history(output, history):
    write_json(output / "metrics" / "training_history.json", history)
    rows = []
    for h in history:
        row = {k: v for k, v in h.items() if not isinstance(v, dict)}
        for name in ("train", "validation", "reuse"):
            row.update({name + "_" + k: v for k, v in h[name].items() if not isinstance(v, dict)})
        rows.append(row)
    if rows:
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_write(output / "metrics" / "training_history.csv", lambda dest: dest.write(f.getvalue().encode()))
    else:
        (output / "metrics" / "training_history.csv").unlink(missing_ok=True)


def train_discriminator(real_train, fake_train, real_val, fake_val, output, hyperparameters,
                        provenance, device="cuda:0", resume=None, stop_after_steps=None,
                        export_callback=None, checkpoint_crash_hook=None):
    """Step validation and finite PILOT budget, with exact partial-epoch resume.

    CheckpointStore commits last/best together via one atomic index. Aliases can
    always be repaired after interruption. Metrics on unvalidated weights are
    explicitly None; latest_validation carries its own optimizer-step reference.
    """
    if (any(r["split"] != "train" for r in real_train.rows)
            or any(r["split"] != "val" for r in real_val.rows)
            or {r["path"] for r in real_train.rows} & {r["path"] for r in real_val.rows}
            or {r["sha256"] for r in real_train.rows} & {r["sha256"] for r in real_val.rows}):
        raise ValueError("Real training/validation leakage or incorrect split; validation images cannot train the discriminator")
    output = Path(output)
    if resume is None and (any((output / "checkpoints").rglob("*.pt"))
                           or (output / "checkpoints/checkpoint_index.json").exists()
                           or (output / "metrics/before_training_metrics.json").exists()
                           or (output / "metrics/training_history.json").exists()):
        raise ValueError("Run directory already contains training results; enable resume or choose a new OUTPUT_ROOT")
    for name in ("checkpoints", "metrics", "figures"):
        (output / name).mkdir(parents=True, exist_ok=True)
    h = hyperparameters
    diagnostic_defaults = training_defaults("FULL", h["seed"])
    diagnostic_real, diagnostic_fake, diagnostic_sha = diagnostic_subsets(
        real_train, fake_train, output / "metrics/train_diagnostic_manifest.json",
        seed=h.get("diagnostic_seed", diagnostic_defaults["diagnostic_seed"]),
        real_per_class=h.get("diagnostic_real_per_class", diagnostic_defaults["diagnostic_real_per_class"]),
        fake_per_class=h.get("diagnostic_fake_per_class", diagnostic_defaults["diagnostic_fake_per_class"]))
    validation_interval = h.get("validation_interval_steps")
    max_steps = h.get("max_steps")
    if validation_interval is not None and validation_interval < 1:
        raise ValueError("validation_interval_steps must be positive or None")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive or None")
    seed_everything(h["seed"])
    model = Discriminator().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=h["learning_rate"], weight_decay=h["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()
    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    store = CheckpointStore(output / "checkpoints")
    store.recover()
    epoch, next_batch, global_step, best_bce = 0, 0, 0, float("inf")
    history, accumulator, latest_validation, stopped = [], None, None, False
    if resume:
        state = load_checkpoint(resume, model, optimizer, device,
                                expected_provenance=provenance, expected_hyperparameters=h)
        epoch = state["epoch"] + int(state["complete_epoch"])
        next_batch = 0 if state["complete_epoch"] else state["next_batch"]
        global_step, best_bce = state["global_step"], state["best_validation_bce"]
        history, latest_validation, stopped = state["history"], state.get("latest_validation"), state["early_stopped"]
        accumulator = None if state["complete_epoch"] else state["epoch_accumulator"]
        # Diagnostics written just before a pre-index interruption are not committed.
        for pattern in ("train_step_*.npz", "validation_step_*.npz"):
            for path in (output / "metrics").glob(pattern):
                if int(path.stem.rsplit("_", 1)[1]) > global_step:
                    path.unlink()
        last_logits = output / "metrics" / "last_validation_logits.npz"
        last_logits.unlink(missing_ok=True)
        if latest_validation:
            committed = output / "metrics" / f"validation_step_{latest_validation['step']:09d}.npz"
            if committed.exists():
                atomic_write(last_logits, lambda f: f.write(committed.read_bytes()))
    else:
        before, outputs = evaluate(model, real_val, fake_val, device, workers=h["num_workers"])
        write_json(output / "metrics" / "before_training_metrics.json", before)
        save_logits(output / "metrics" / "before_training_logits.npz", outputs)
    write_history(output, history)

    def commit(epoch_index, cursor, complete=False, is_best=False):
        current = latest_validation is not None and latest_validation["step"] == global_step
        payload = checkpoint_payload(
            model, optimizer, hyperparameters=h, provenance=provenance, epoch=epoch_index,
            next_batch=cursor, global_step=global_step, best_bce=best_bce,
            validation_metrics=latest_validation["metrics"] if current else None,
            validation_step=global_step if current else None, latest_validation=latest_validation,
            history=history, epoch_accumulator=None if complete else accumulator,
            complete_epoch=complete, early_stopped=stopped,
            budget_exhausted=max_steps is not None and global_step >= max_steps)
        store.commit(payload, is_best=is_best, crash_hook=checkpoint_crash_hook)
        if export_callback is not None:
            export_callback()

    for epoch_index in range(epoch, h["epochs"]):
        if stopped or (max_steps is not None and global_step >= max_steps):
            break
        pair = PairedDataset(real_train, fake_train, epoch_index, h["seed"])
        order = torch.randperm(len(pair), generator=torch.Generator().manual_seed(h["seed"] + epoch_index)).tolist()
        batch_size = h["real_batch_size"]
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        train_loader = DataLoader(pair, batch_sampler=batches[next_batch:], num_workers=h["num_workers"],
                                  pin_memory=torch.cuda.is_available(),
                                  generator=torch.Generator().manual_seed(1729 + epoch_index))
        if accumulator is None:
            accumulator = {"loss_sum": 0., "pairs": 0, "gradient_norm_sum": 0., "steps": 0,
                           "gradient_norm_max": 0., "training_seconds": 0., "peak_allocated_gib": 0.,
                           "fake_uses": np.zeros(len(fake_train), dtype=np.int64)}
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        start = time.perf_counter()
        previous_elapsed = 0.
        for batch_index, (real, fake, _) in enumerate(train_loader, start=next_batch):
            images = torch.cat((real, fake)).to(device, non_blocking=True)
            labels = torch.cat((torch.ones(len(real)), torch.zeros(len(fake)))).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), h["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            global_step += 1
            accumulator["loss_sum"] += float(loss.detach()) * len(real)
            accumulator["pairs"] += len(real)
            accumulator["gradient_norm_sum"] += float(norm)
            accumulator["gradient_norm_max"] = max(accumulator["gradient_norm_max"], float(norm))
            accumulator["steps"] += 1
            np.add.at(accumulator["fake_uses"], pair.matches[batches[batch_index]], 1)
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
                accumulator["peak_allocated_gib"] = max(accumulator["peak_allocated_gib"],
                                                        torch.cuda.max_memory_allocated(device) / 2**30)
            elapsed = time.perf_counter() - start
            accumulator["training_seconds"] += elapsed - previous_elapsed
            previous_elapsed = elapsed
            epoch_done = batch_index + 1 == len(batches)
            budget_done = max_steps is not None and global_step >= max_steps
            validate = epoch_done or budget_done or (validation_interval and global_step % validation_interval == 0)
            improved = False
            if validate:
                train_metrics, train_logits = evaluate(model, diagnostic_real, diagnostic_fake, device, workers=h["num_workers"])
                validation, val_logits = evaluate(model, real_val, fake_val, device, workers=h["num_workers"])
                latest_validation = {"step": global_step, "metrics": validation}
                improved = validation["bce"] < best_bce
                if improved:
                    best_bce = validation["bce"]
                uses = accumulator["fake_uses"]
                counts, frequencies = np.unique(uses, return_counts=True)
                reuse = {"unique_real": accumulator["pairs"], "unique_fake": int((uses > 0).sum()),
                         "available_fake": len(uses), "fake_reuse_mean": float(uses.mean()),
                         "fake_reuse_min": int(uses.min()), "fake_reuse_max": int(uses.max()),
                         "fake_repeat_presentations": int(uses.sum() - (uses > 0).sum()),
                         "fake_use_count_histogram": {str(k): int(v) for k, v in zip(counts, frequencies)}}
                entry = {"epoch": epoch_index + 1, "global_step": global_step,
                         "optimizer_steps": global_step - (history[-1]["global_step"] if history else 0),
                         "epoch_optimizer_steps": accumulator["steps"], "complete_epoch": epoch_done,
                         "online_train_bce": accumulator["loss_sum"] / accumulator["pairs"],
                         "gradient_norm_mean": accumulator["gradient_norm_sum"] / accumulator["steps"],
                         "gradient_norm_max": accumulator["gradient_norm_max"],
                         "training_seconds": accumulator["training_seconds"],
                         "peak_allocated_gib": accumulator["peak_allocated_gib"],
                         "generalization_gap_bce": validation["bce"] - train_metrics["bce"],
                         "train_scope": "fixed_class_stratified_train_diagnostic_subset",
                         "train_diagnostic_manifest_sha256": diagnostic_sha,
                         "validation_scope": "full_held_out_validation",
                         "train": train_metrics, "validation": validation, "reuse": reuse}
                history.append(entry)
                stale = len(history) - 1 - int(np.argmin([r["validation"]["bce"] for r in history]))
                stopped = stale >= h["patience"]
                save_logits(output / "metrics" / f"validation_step_{global_step:09d}.npz", val_logits)
                save_logits(output / "metrics" / f"train_step_{global_step:09d}.npz", train_logits)
                save_logits(output / "metrics" / "last_validation_logits.npz", val_logits)
                write_history(output, history)
                print(f"step {global_step}: diagnostic train BCE={train_metrics['bce']:.4f}, "
                      f"val BCE={validation['bce']:.4f}, AUC={validation['roc_auc']:.4f}", flush=True)
                model.train()
                previous_elapsed = time.perf_counter() - start
            stop_for_test = stop_after_steps is not None and global_step >= stop_after_steps
            if validate or global_step % h["checkpoint_every_steps"] == 0 or stop_for_test:
                commit(epoch_index, batch_index + 1, complete=epoch_done, is_best=improved)
            if stop_for_test:
                return model, history
            if budget_done or stopped:
                break
        if epoch_done and (accumulator["pairs"] != len(real_train) or accumulator["steps"] != len(batches)):
            raise ValueError("Epoch coverage differs from one full pass over real data")
        if budget_done or stopped:
            break
        next_batch, accumulator = 0, None
    store.recover()
    best_path = output / "checkpoints" / "discriminator_best.pt"
    if not best_path.exists():
        raise ValueError("No validated checkpoint available")
    best = load_checkpoint(best_path, model, device=device, expected_provenance=provenance)
    final_metrics, val_logits = evaluate(model, real_val, fake_val, device, workers=h["num_workers"])
    final_metrics.update({"selected_epoch": best["epoch"] + 1, "selected_step": best["global_step"],
                          "checkpoint_sha256": sha256(best_path),
                          "selection": "minimum equal-prior validation BCE", "seed": h["seed"]})
    write_json(output / "metrics" / "final_metrics.json", final_metrics)
    save_logits(output / "metrics" / "validation_logits.npz", val_logits)
    if export_callback is not None:
        export_callback()
    return model, history
