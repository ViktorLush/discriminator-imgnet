"""Label-independent, seeded, batched FP32 augmentations on CPU or CUDA."""
import torch
from torch import nn
from torch.nn import functional as F


def gaussian_blur(images, sigma, kernel_size=5):
    """One reflect-padded Gaussian per image; sigma=0 is exactly the identity."""
    sigmas = torch.as_tensor(sigma, dtype=images.dtype, device=images.device).expand(len(images))
    if bool((sigmas < 0).any()) or kernel_size % 2 != 1:
        raise ValueError("Blur requires nonnegative sigma and an odd kernel")
    radius = kernel_size // 2
    coords = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernels = torch.exp(-.5 * (coords[None] / sigmas.clamp_min(1e-6)[:, None]) ** 2)
    kernels = kernels / kernels.sum(1, keepdim=True)
    kernels = kernels[:, :, None] * kernels[:, None, :]
    channels = images.shape[1]
    weights = kernels[:, None].repeat_interleave(channels, dim=0)
    padded = F.pad(images, (radius,) * 4, mode="reflect")
    result = F.conv2d(padded.reshape(1, -1, *padded.shape[2:]), weights,
                      groups=len(images) * channels).reshape_as(images)
    return torch.where((sigmas > 0)[:, None, None, None], result, images)


class DiscriminatorAugmentation(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, images, *, generator):
        c = self.config
        if not c.enabled:
            return images
        n, device = len(images), images.device

        def mask(probability):
            return (torch.rand(n, device=device, generator=generator) < probability)[:, None, None, None]

        def uniform(bounds):
            return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(n, device=device, generator=generator)

        x = images
        if c.blur_probability:
            apply = mask(c.blur_probability)
            x = torch.where(apply, gaussian_blur(x, uniform(c.blur_sigma), c.blur_kernel_size), x)
        if c.noise_probability:
            apply, sigma = mask(c.noise_probability), uniform(c.noise_sigma)
            noise = torch.randn(x.shape, dtype=x.dtype, device=device, generator=generator)
            x = torch.where(apply, x + noise * sigma[:, None, None, None], x)
        if c.flip_probability:
            x = torch.where(mask(c.flip_probability), x.flip(-1), x)
        if c.brightness_probability:
            x = torch.where(mask(c.brightness_probability), x + uniform(c.brightness_delta)[:, None, None, None], x)
        if c.contrast_probability:
            mean = x.mean((2, 3), keepdim=True)
            x = torch.where(mask(c.contrast_probability),
                            mean + (x - mean) * uniform(c.contrast_factor)[:, None, None, None], x)
        return x.clamp(-1, 1)
