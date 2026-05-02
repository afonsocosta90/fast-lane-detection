"""Device selection helper.

The original repo hard-codes `.cuda()` everywhere, which only works with NVIDIA
GPUs. On Windows + AMD, the practical choices are:

  1. **DirectML** (`pip install torch-directml`) — runs on any DirectX-12 GPU
    including AMD/Intel. This is the recommended path for AMD on Windows.
  2. **CPU** — always works, slow (~5-10 fps for ResNet-18 on a modern CPU).

ROCm (the AMD-native PyTorch backend) is Linux-only, so it is not handled here.
"""

import torch


def pick_device(prefer: str = "auto") -> torch.device:
    """Return the best available torch.device.

    Args:
        prefer: "auto" | "cuda" | "dml" | "cpu". "auto" tries DirectML, then
            CUDA, then CPU.
    """
    prefer = prefer.lower()

    if prefer in ("auto", "dml"):
        try:
            import torch_directml  # type: ignore
            return torch_directml.device()
        except ImportError:
            if prefer == "dml":
                raise RuntimeError(
                    "torch-directml is not installed. Run `pip install torch-directml`."
                )

    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")

    if prefer == "cuda":
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    return torch.device("cpu")
