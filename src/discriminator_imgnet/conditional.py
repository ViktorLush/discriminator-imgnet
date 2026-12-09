"""Projection density-ratio discriminator; the original backbone is unchanged."""
from copy import deepcopy

import torch
from torch import nn

from .discriminator import ARCHITECTURE, Discriminator

CONDITIONAL_ARCHITECTURE = {**deepcopy(ARCHITECTURE), "conditioning": "projection",
                            "num_classes": 1000, "embedding_dim": 256}


class ConditionalDiscriminator(Discriminator):
    def __init__(self):
        super().__init__()
        self.class_embedding = nn.Embedding(1000, 256)

    def forward(self, x, class_ids):
        if class_ids.dtype != torch.long or class_ids.shape != (len(x),):
            raise ValueError("class_ids must be an int64 vector with one original ID per image")
        h = self.features(x).mean(dim=(2, 3))
        return self.head(h).squeeze(1) + (h * self.class_embedding(class_ids)).sum(dim=1)


def load_unconditional(path, device="cpu"):
    # Checkpoints contain Python/NumPy RNG state: only load trusted experiment files.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "architecture" in state and state["architecture"] != ARCHITECTURE:
        raise ValueError("Expected the original unconditional CNN checkpoint")
    model = Discriminator().to(device)
    model.load_state_dict(state.get("model", state), strict=True)
    return model.eval()


@torch.no_grad()
def warm_start(model, path, images, class_ids):
    original = load_unconditional(path, images.device)
    missing, unexpected = model.load_state_dict(original.state_dict(), strict=False)
    if missing != ["class_embedding.weight"] or unexpected:
        raise ValueError("Incompatible unconditional warm start")
    model.class_embedding.weight.zero_()
    model.eval()
    expected, actual = original(images), model(images, class_ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return {"verified": True, "images": len(images),
            "max_absolute_logit_difference": float((actual - expected).abs().max())}
