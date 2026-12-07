"""Publication-friendly PNG diagnostics from measured experiment artifacts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .common import read_json

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 220, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def save_figure(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def image_grid(arrays, titles, path, columns=8):
    arrays = list(arrays)
    columns = min(columns, len(arrays))
    rows = (len(arrays) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2.2 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(arrays):
            image = np.asarray(arrays[i])
            if image.shape[0] == 3:
                image = image.transpose(1, 2, 0)
            ax.imshow(image)
            ax.set_title(titles[i], fontsize=9)
    save_figure(fig, path)


def preview_figures(output, real_dataset):
    output = Path(output)
    preview = read_json(output / "preview.json")
    with np.load(Path(preview["session"]) / "sampler_preview.npz", allow_pickle=False) as data:
        classes = data["classes"]
        variants = [k for k in ("dpm50_fp32", "em50_fp32", "em50_fp16", "em100_fp32", "em100_fp16") if k in data]
        for start in range(0, len(classes), 8):
            images, titles = [], []
            for variant in variants:
                images.extend(data[variant][start:start + 8])
                titles.extend(f"{variant} | class {int(c)}" for c in classes[start:start + 8])
            image_grid(images, titles, output / "figures" / f"sampler_comparison_page_{start // 8:02d}.png", columns=8)
            if start == 0:
                image_grid(images, titles, output / "figures" / "sampler_comparison.png", columns=8)
        available = {r["class_id"] for r in real_dataset.rows}
        positions = [i for i, c in enumerate(classes) if int(c) in available]
        ids = classes[positions]
        indices = [next(i for i, r in enumerate(real_dataset.rows) if r["class_id"] == int(c)) for c in ids]
        reals = [real_dataset[i][0].add(1).mul(127.5).round().numpy().astype(np.uint8) for i in indices]
        image_grid(reals, [f"real | class {c}" for c in ids], output / "figures" / "real_samples.png")
        em = data["em50_fp32"]
        image_grid(em, [f"EM50 FP32 | class {c}" for c in classes], output / "figures" / "uvit_samples.png")
        # A compact spread for the real/fake panel; the detailed pages cover all 64.
        positions = positions[::max(1, len(positions) // 8)][:8]
        real_positions = [next(i for i, c in enumerate(ids) if c == classes[p]) for p in positions]
        image_grid([reals[i] for i in real_positions] + list(em[positions]),
                   [f"real | class {classes[p]}" for p in positions] + [f"fake | class {classes[p]}" for p in positions],
                   output / "figures" / "real_vs_fake.png", columns=len(positions))


def training_figures(output):
    output = Path(output)
    figures = output / "figures"
    history = read_json(output / "metrics" / "training_history.json")
    epochs = [h["global_step"] for h in history]
    for key, title, filename in [("bce", "Equal-prior BCE", "bce.png"),
                                 ("roc_auc", "ROC AUC", "auc.png"),
                                 ("balanced_accuracy", "Balanced accuracy", "accuracy.png")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for split in ("train", "validation"):
            ax.plot(epochs, [h[split][key] for h in history], "o-", label="train diagnostic subset" if split == "train" else "full validation")
        if key == "bce":
            ax.plot(epochs, [h["online_train_bce"] for h in history], "--", label="online training BCE")
        ax.set(xlabel="Optimizer step", ylabel=title, xticks=epochs)
        ax.legend()
        save_figure(fig, figures / filename)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("real_accuracy", "fake_accuracy")):
        for split in ("train", "validation"):
            ax.plot(epochs, [h[split][key] for h in history], "o-", label="train diagnostic subset" if split == "train" else "full validation")
        ax.set(xlabel="Optimizer step", ylabel=key.replace("_", " "), xticks=epochs)
        ax.legend()
    save_figure(fig, figures / "source_accuracy.png")
    with np.load(output / "metrics" / "validation_logits.npz", allow_pickle=False) as data:
        real, fake = data["real_logits"], data["fake_logits"]
    with np.load(output / "metrics" / "before_training_logits.npz", allow_pickle=False) as before:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, label, r, f in [(axes[0], "Before training", before["real_logits"], before["fake_logits"]),
                                 (axes[1], "Best validation BCE checkpoint", real, fake)]:
            edges = np.histogram_bin_edges(np.r_[r, f], bins=40)
            ax.hist(r, bins=edges, density=True, alpha=.55, label="real (1)")
            ax.hist(f, bins=edges, density=True, alpha=.55, label="fake (0)")
            ax.set(title=label, xlabel="Raw logit", ylabel="Density")
            ax.legend()
        save_figure(fig, figures / "logits_before_after.png")
    fig, ax = plt.subplots(figsize=(6, 4))
    edges = np.histogram_bin_edges(np.r_[real, fake], bins=50)
    ax.hist(real, bins=edges, density=True, alpha=.55, label="real")
    ax.hist(fake, bins=edges, density=True, alpha=.55, label="fake")
    ax.set(xlabel="Raw logit", ylabel="Density")
    ax.legend()
    save_figure(fig, figures / "validation_logit_histogram.png")
    fig, ax = plt.subplots(figsize=(5, 5))
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(real)), np.zeros(len(fake))], np.r_[real, fake])
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate (fake classified real)", ylabel="True positive rate (real)")
    save_figure(fig, figures / "roc_curve.png")
    metrics = read_json(output / "metrics" / "final_metrics.json")
    ids = sorted(map(int, metrics["per_class"]))
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    for ax, key in zip(axes, ("roc_auc", "balanced_accuracy")):
        ax.scatter(ids, [metrics["per_class"][str(c)][key] for c in ids], s=7)
        ax.axhline(.5, linestyle="--", color="gray")
        ax.set(ylabel=key.replace("_", " "), ylim=(-.02, 1.02))
    axes[-1].set_xlabel("Original ImageNet class ID (0–999)")
    save_figure(fig, figures / "per_class.png")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(epochs, [h["gradient_norm_mean"] for h in history], "o-")
    axes[0].set(xlabel="Optimizer step", ylabel="Gradient norm before clipping (mean)")
    axes[1].plot(epochs, [h["generalization_gap_bce"] for h in history], "o-")
    axes[1].set(xlabel="Optimizer step", ylabel="Full validation BCE − train diagnostic BCE")
    for split in ("real", "fake"):
        axes[2].plot(epochs, [h["validation"][split + "_logits"]["probability_saturated_001"] for h in history],
                     "o-", label="train diagnostic subset" if split == "train" else "full validation")
    axes[2].set(xlabel="Optimizer step", ylabel="Saturation: sigmoid <.001 or >.999")
    axes[2].legend()
    save_figure(fig, figures / "training_diagnostics.png")


def benchmark_figures(output):
    output = Path(output)
    results = read_json(output / "metrics" / "generation_benchmark.json")["results"]
    rows = [r for r in results if r["status"] == "ok"]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    groups = sorted({(len(r["gpus"]), r["precision"]["model_forward"]) for r in rows})
    for count, precision in groups:
        selected = sorted([r for r in rows if len(r["gpus"]) == count
                           and r["precision"]["model_forward"] == precision], key=lambda r: r["batch_size"])
        axes[0].plot([r["batch_size"] for r in selected], [r["images_per_second"] for r in selected],
                     "o-", label=f"{count} GPU, {precision}")
        axes[1].plot([r["batch_size"] for r in selected], [r["peak_allocated_gib"] for r in selected],
                     "o-", label=f"{count} GPU, {precision}, max per worker")
    axes[0].set(xlabel="Batch size per worker", ylabel="Combined steady-state images/s")
    axes[1].set(xlabel="Batch size per worker", ylabel="Peak GPU allocated memory (GiB)")
    for ax in axes:
        ax.legend()
    save_figure(fig, output / "figures" / "generation_benchmark.png")
