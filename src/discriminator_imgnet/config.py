"""One source of defaults, resolved before any experiment stage."""
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .common import PREPROCESS, experiment_layout
from .uvit_adapter import QUALITY_CLASS_IDS, precision_config

MODE_PROFILES = {
    "SMOKE": dict(real_counts=(2, 1), fake_counts=(1, 1), class_ids=[0, 207, 388, 999],
                  generation_gpus=[0], training=dict(epochs=1, real_batch_size=4, num_workers=0,
                  validation_interval_steps=1, max_steps=2, diagnostic_real_per_class=2, diagnostic_fake_per_class=1)),
    "PILOT": dict(real_counts=(100, 10), fake_counts=(4, 2), class_ids=list(range(1000)),
                  generation_gpus=[0, 1], training=dict(max_steps=500, diagnostic_real_per_class=4, diagnostic_fake_per_class=2)),
    "FULL": dict(real_counts=(100, 10), fake_counts=(16, 4), class_ids=list(range(1000)),
                 generation_gpus=[0, 1], training={}),
}


def training_defaults(mode="FULL", seed=42):
    base = dict(seed=seed, learning_rate=2e-4, weight_decay=1e-4, real_batch_size=64,
                epochs=2, gradient_clip=5., num_workers=2, checkpoint_every_steps=100,
                patience=3, validation_interval_steps=250, max_steps=None,
                diagnostic_seed=seed, diagnostic_real_per_class=10, diagnostic_fake_per_class=4)
    base.update(MODE_PROFILES[mode]["training"])
    return base


@dataclass
class ExperimentConfig:
    mode: str = "SMOKE"
    imagenet_root: str | None = None
    val_solution_csv: str | None = None
    input_root: str = "/kaggle/input"
    real_data_mode: str = "auto"  # auto / source / cache_only
    real_bundle_root: str | None = None
    uvit_checkpoint: str | None = None
    uvit_repo: str | None = None
    output_root: str = "/kaggle/working/imagenet64_discriminator"
    export_dir: str = "/kaggle/working/imagenet64_exports"
    class_index_json: str | None = None
    dataset_version: str = ""
    checkpoint_sha256: str | None = None
    seed: int = 42
    generation_precision: str = "fp32"
    generation_batch_size: int = 8
    sampling_steps: int = 50
    training: dict = field(default_factory=dict)  # overrides only
    benchmark_batch_sizes: tuple = (4, 8, 16)
    benchmark_repeats: int = 3
    preview_em100: bool = False
    shard_size: int = 64
    cache_export_seconds: int = 600
    use_real_cache: bool = True
    real_cache_verify_count: int | None = 64
    export_real_cache: bool = True

    def resolve(self):
        if self.mode not in MODE_PROFILES:
            raise ValueError("MODE must be SMOKE, PILOT or FULL")
        if self.real_data_mode not in ("auto", "source", "cache_only"):
            raise ValueError("REAL_DATA_MODE must be auto, source or cache_only")
        if self.sampling_steps not in (50, 100):
            raise ValueError("Research sampler must use reviewed EM50 or EM100")
        if self.generation_batch_size < 1:
            raise ValueError("Generation batch size must be positive")
        precision = precision_config(self.generation_precision)
        cfg = asdict(self)
        profile = MODE_PROFILES[self.mode]
        training = training_defaults(self.mode, self.seed)
        unknown = set(self.training) - set(training)
        if unknown:
            raise ValueError(f"Unknown training keys: {sorted(unknown)}")
        training.update(self.training)
        if self.mode == "PILOT" and not 250 <= training["max_steps"] <= 500:
            raise ValueError("PILOT max_steps must be 250..500")
        if training["seed"] != self.seed:
            raise ValueError("Use SEED to configure both generation and training")
        for name in ("imagenet_root", "uvit_checkpoint", "uvit_repo", "output_root", "export_dir", "class_index_json", "input_root", "val_solution_csv", "real_bundle_root"):
            if cfg[name] is not None:
                cfg[name] = str(Path(cfg[name]).expanduser().resolve())
        layout = experiment_layout(cfg["output_root"], self.mode)
        cfg.update(project_root=cfg["output_root"], output=str(layout["run"]),
                   manifests_dir=str(layout["manifests"]), canonical_real_seed=42,
                   class_ids=profile["class_ids"], real_counts=list(profile["real_counts"]),
                   fake_counts=list(profile["fake_counts"]), generation_gpus=profile["generation_gpus"],
                   quality_class_ids=QUALITY_CLASS_IDS, preprocessing=PREPROCESS, training=training,
                   fake_cache=None,
                   sampler=dict(algorithm="euler_maruyama_sde", steps=self.sampling_steps, eps=1e-3,
                                T=1., beta_min=.1, beta_max=20., pred="noise_pred", time_scale=999,
                                precision=precision, class_conditioning="uniform",
                                rng="CPU Generator per sample", final_step="deterministic mean"))
        # JSON normalization: tuples never create spurious provenance mismatches.
        import json
        return json.loads(json.dumps(cfg))
