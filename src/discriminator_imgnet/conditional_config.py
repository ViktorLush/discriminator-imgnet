"""Independent cache-only experiment settings. No generator settings or imports."""
from dataclasses import asdict, dataclass, field
import math

EXPECTED_REAL_IDENTITY = "33bed852f01d69f6961265b0c1200ef1ca3448efd0bfeeedcb7dba9b9c05101d"
EXPECTED_FAKE_IDENTITY = "683649ec75584e2331f3"


@dataclass
class AugmentationConfig:
    enabled: bool = True
    blur_probability: float = .3
    blur_sigma: tuple = (.3, .8)
    blur_kernel_size: int = 5
    noise_probability: float = .2
    noise_sigma: tuple = (.01, .03)
    flip_probability: float = 0.
    brightness_probability: float = 0.
    brightness_delta: tuple = (-.1, .1)
    contrast_probability: float = 0.
    contrast_factor: tuple = (.8, 1.2)

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key.endswith("probability") and not 0 <= value <= 1:
                raise ValueError(f"Invalid {key}")
        for key in ("blur_sigma", "noise_sigma", "brightness_delta", "contrast_factor"):
            low, high = getattr(self, key)
            if not all(math.isfinite(x) for x in (low, high)) or low > high:
                raise ValueError(f"Invalid {key} range")
            if key != "brightness_delta" and low < 0:
                raise ValueError(f"Negative {key}")
        if self.blur_sigma[0] <= 0 or self.blur_kernel_size != 5:
            raise ValueError("Training blur requires positive sigma and kernel size 5")


@dataclass
class ConditionalConfig:
    seed: int = 42
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    real_batch_size: int = 64
    epochs: int = 5
    gradient_clip: float = 5.
    checkpoint_every_steps: int = 100
    validation_interval_steps: int = 250
    patience: int = 3
    evaluation_batch_size: int = 128
    num_workers: int = 2
    log_every_steps: int = 25
    diagnostic_real_per_class: int = 10
    diagnostic_fake_per_class: int = 4
    blur_sigmas: tuple = (0., .25, .5, .75, 1., 1.5)
    noise_sigmas: tuple = (0., .01, .02, .03, .05, .1)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    def __post_init__(self):
        for key in ("real_batch_size", "epochs", "checkpoint_every_steps", "validation_interval_steps",
                    "patience", "evaluation_batch_size", "log_every_steps", "diagnostic_real_per_class",
                    "diagnostic_fake_per_class"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.num_workers < 0 or self.learning_rate <= 0 or self.gradient_clip <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid training hyperparameters")
        for sigmas in (self.blur_sigmas, self.noise_sigmas):
            if not sigmas or any(s < 0 or not math.isfinite(s) for s in sigmas):
                raise ValueError("Invalid diagnostic sigmas")

    def to_dict(self):
        # JSON roundtrip makes tuple/list representation stable across resume.
        import json
        return json.loads(json.dumps(asdict(self)))
