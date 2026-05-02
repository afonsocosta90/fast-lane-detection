import numpy as np
import torch
import torch.nn as nn

from .backbone import ResNet


class ParsingNet(nn.Module):
    """Inference-only Ultra-Fast-Lane-Detection network.

    The original repo's `parsingNet` includes an auxiliary segmentation head that
    is only used during training. This slim version drops it entirely.
    """

    def __init__(self, backbone="18", cls_dim=(201, 18, 4)):
        super().__init__()
        self.cls_dim = cls_dim
        total_dim = int(np.prod(cls_dim))

        self.model = ResNet(backbone)

        pool_in = 512 if backbone in ("18", "34") else 2048
        self.pool = nn.Conv2d(pool_in, 8, 1)

        self.cls = nn.Sequential(
            nn.Linear(1800, 2048),
            nn.ReLU(),
            nn.Linear(2048, total_dim),
        )

    def forward(self, x):
        _, _, fea = self.model(x)
        fea = self.pool(fea).view(-1, 1800)
        return self.cls(fea).view(-1, *self.cls_dim)


def load_pretrained(model: nn.Module, weights_path: str, map_location="cpu") -> nn.Module:
    """Load a checkpoint saved by the official training code.

    The official .pth files are dicts with a `model` key whose state dict keys
    may be prefixed with `module.` (DataParallel). We strip both.
    """
    ckpt = torch.load(weights_path, map_location=map_location, weights_only=True)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v

    # strict=False: the official checkpoint contains aux_header* tensors used
    # only during training. Our slim model doesn't define them, so they show
    # up as "unexpected" — safe to ignore.
    model.load_state_dict(cleaned, strict=False)
    return model
