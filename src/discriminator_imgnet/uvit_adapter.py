"""Load the unchanged official U-ViT and call its original samplers."""
import importlib
import copy
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

from .common import repo_provenance, sha256

# Fixed semantic coverage: animals (including birds/fish/insects), artifacts,
# vehicles, instruments, foods, plants. These are original ImageNet class IDs.
QUALITY_CLASS_IDS = [0, 2, 7, 10, 14, 24, 33, 45, 65, 80, 89, 99, 107, 130, 145, 151,
                     154, 176, 207, 235, 248, 269, 281, 285, 291, 294, 309, 323, 330, 340,
                     355, 360, 366, 388, 397, 404, 417, 436, 449, 470, 483, 497, 508, 530,
                     548, 566, 579, 599, 604, 620, 640, 653, 671, 690, 717, 740, 766, 791,
                     817, 847, 883, 924, 949, 999]


def precision_config(mode="fp32"):
    if mode not in ("fp32", "fp16"):
        raise ValueError("Precision must be fp32 or fp16")
    return {"model_forward": "fp16_autocast" if mode == "fp16" else "fp32",
            "model_weights": "float32", "sampler_state": "float32", "sde_coefficients": "float32",
            "model_output": "float32", "check_finite_each_forward": True}


class StableModelForward(torch.nn.Module):
    """Autocast ONLY the network. All SDE/solver operations stay outside autocast."""
    def __init__(self, network, precision):
        super().__init__()
        self.network, self.precision = network, precision

    def forward(self, x, t, **kwargs):
        if x.dtype != torch.float32 or t.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError("Sampler states/times must remain finite FP32")
        if self.precision == "fp16" and x.device.type != "cuda":
            raise ValueError("FP16 autocast benchmark requires CUDA")
        with torch.autocast(device_type=x.device.type, dtype=torch.float16,
                            enabled=self.precision == "fp16"):
            output = self.network(x, t, **kwargs)
        output = output.float()
        if not torch.isfinite(output).all():
            raise ValueError("Nonfinite model prediction; reject this precision configuration")
        return output


def validate_sampler_config(config):
    fixed = {"algorithm": "euler_maruyama_sde", "eps": 1e-3, "T": 1.,
             "beta_min": .1, "beta_max": 20., "pred": "noise_pred", "time_scale": 999,
             "class_conditioning": "uniform",
             "rng": "CPU Generator per sample", "final_step": "deterministic mean"}
    if any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError("Sampler metadata differs from the supported original VP-SDE implementation")
    if not isinstance(config.get("steps"), int) or config["steps"] < 2:
        raise ValueError("Sampler steps must be an integer >=2")
    if config.get("precision") not in (precision_config("fp32"), precision_config("fp16")):
        raise ValueError("Unsupported precision configuration; SDE must remain FP32")


def official_modules(repo):
    repo = str(Path(repo).resolve())
    package_name = "_imagenet64_official_uvit"
    if package_name in sys.modules and sys.modules[package_name].__path__ != [repo]:
        raise ValueError("Two U-ViT source roots in the same process")
    package = types.ModuleType(package_name)
    package.__path__ = [repo]
    sys.modules[package_name] = package
    return tuple(importlib.import_module(f"{package_name}.{name}") for name in
                 ("libs.uvit", "sde", "configs.imagenet64_uvit_mid", "dpm_solver_pytorch"))


def load_uvit(repo, checkpoint, device, expected_sha256=None):
    provenance = repo_provenance(repo)
    digest = sha256(checkpoint)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("U-ViT checkpoint SHA-256 mismatch")
    architecture, sde, config_module, solver = official_modules(repo)
    config = config_module.get_config()
    kwargs = config.nnet.to_dict()
    kwargs.pop("name")
    model = architecture.UViT(**kwargs)
    # Official eval.py loads a raw state_dict, including the EMA release checkpoint.
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    result = model.load_state_dict(weights, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(str(result))
    model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    # Gradient checkpointing is a training-time memory option, with no parameters.
    # Disable it for frozen inference (also avoids PyTorch reentrant API warnings).
    for block in model.modules():
        if hasattr(block, "use_checkpoint"):
            block.use_checkpoint = False
    provenance.update({"checkpoint_sha256": digest, "config": config.to_dict(),
                       "missing_keys": result.missing_keys, "unexpected_keys": result.unexpected_keys,
                       "torch": torch.__version__, "weight_precision": "float32",
                       "inference_gradient_checkpointing": False})
    provenance = json.loads(json.dumps(provenance))
    score = sde.ScoreModel(model, pred=config.pred, sde=sde.VPSDE())
    return model, score, sde, solver, provenance


class SampleNoise:
    """One CPU RNG stream per sample, independent of GPU, batching and resumption."""
    def __init__(self, seeds):
        self.generators = [torch.Generator(device="cpu").manual_seed(int(s)) for s in seeds]

    def randn_like(self, x):
        if x.shape[0] != len(self.generators):
            raise ValueError("RNG/sample count mismatch")
        return torch.stack([torch.randn(tuple(x.shape[1:]), generator=g, dtype=torch.float32)
                            for g in self.generators]).to(device=x.device, dtype=x.dtype)


class TorchNoiseProxy:
    """Override only the original sampler's randn_like through function globals.

    Never monkey-patch torch or edit sde.py. All other torch operations delegate
    unchanged. Original reverse drift, time grid and final deterministic step run
    verbatim. Each worker uses this only on its single inference thread.
    """
    def __init__(self, noise):
        self.randn_like = noise.randn_like

    def __getattr__(self, name):
        return getattr(torch, name)


@torch.inference_mode()
def sample(score, sde, solver, classes, seeds, device, steps=50, algorithm="euler_maruyama_sde", precision="fp32"):
    precision_config(precision)
    score = copy.copy(score)
    score.nnet = StableModelForward(score.nnet, precision)
    noise = SampleNoise(seeds)
    x_init = noise.randn_like(torch.empty(len(seeds), 3, 64, 64, device=device, dtype=torch.float32))
    y = torch.tensor(classes, dtype=torch.long, device=device)
    if algorithm == "euler_maruyama_sde":
        # Rebind only RNG injection in the undecorated official function.
        fn = sde.euler_maruyama.__wrapped__
        em = types.FunctionType(fn.__code__, dict(fn.__globals__, torch=TorchNoiseProxy(noise)),
                                fn.__name__, fn.__defaults__, fn.__closure__)
        result = em(sde.ReverseSDE(score), x_init, steps, eps=1e-3, T=1, verbose=False, y=y)
    elif algorithm == "dpm_solver":
        schedule = solver.NoiseScheduleVP(schedule="linear")
        model_fn = solver.model_wrapper(score.noise_pred, schedule, time_input_type="0",
                                        model_kwargs={"y": y})
        result = solver.DPM_Solver(model_fn, schedule).sample(
            x_init, steps=steps, eps=1e-4, adaptive_step_size=False, fast_version=True)
    else:
        raise ValueError(algorithm)
    if result.shape != x_init.shape or result.dtype != torch.float32 or not torch.isfinite(result).all():
        raise ValueError("Invalid sampler output")
    return result


def quantize(images):
    """Both discriminator sources use an 8-bit grid, then float32 [-1,1]."""
    return images.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).cpu().numpy()
