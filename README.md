# Fast Lane Detection

Inference-only lane detection that runs on **AMD GPUs (Windows / DirectML)**, **NVIDIA (CUDA)**, or **CPU**. Built on the Ultra-Fast-Lane-Detection (UFLD) v1 architecture and the authors' pre-trained weights.

The [ufld/](ufld/) folder is a self-contained Python package — drop it into another project, or `pip install` this repo and `import ufld`.

## Project layout

```
fast-lane-detection/
├── ufld/             # The reusable inference package
│   ├── __init__.py   # Public API: LaneDetector, draw_lanes, pick_device, ...
│   ├── backbone.py   # ResNet feature extractor
│   ├── model.py      # ParsingNet (no aux head, no training paths)
│   ├── detector.py   # LaneDetector + decoder + draw helper
│   ├── constants.py  # Row anchors / per-dataset config
│   └── device.py     # auto / dml / cuda / cpu picker
├── scripts/
│   ├── infer_image.py   # CLI: run on an image or folder
│   └── infer_video.py   # CLI: run on a video file or webcam
├── weights/             # Pre-trained .pth checkpoints (see weights/README.md)
├── samples/             # Example clips for quick testing
├── pyproject.toml       # Makes `ufld` pip-installable
├── requirements.txt
└── README.md
```

## Setup (Windows + Python 3.11)

Your default `python` is 3.14, which is too new for `torch-directml`. Use 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch-directml      # AMD GPU on Windows (recommended)
```

For other hardware, replace the last line:

| Hardware              | Install                                                                       |
|-----------------------|-------------------------------------------------------------------------------|
| AMD GPU (Windows)     | `pip install torch-directml`                                                  |
| NVIDIA GPU            | `pip install torch --index-url https://download.pytorch.org/whl/cu121`        |
| CPU only              | `pip install torch`                                                           |

> ROCm (AMD's native PyTorch backend) is Linux-only — on Windows, DirectML is the only practical AMD path.

## Run

The `culane_18.pth` checkpoint is already in [weights/](weights/), and two sample clips are in [samples/](samples/).

**Video file:**
```powershell
python scripts/infer_video.py --weights weights/culane_18.pth --input samples/0000f77c-62c2a288.mov --output out.avi --show
```

**Webcam preview:**
```powershell
python scripts/infer_video.py --weights weights/culane_18.pth --input 0 --show
```

**Single image / folder of images:**
```powershell
python scripts/infer_image.py --weights weights/culane_18.pth --input path/to/img.jpg --output out/
```

**Force a specific backend** (auto picks DirectML > CUDA > CPU):
```powershell
--device dml    # AMD via DirectML
--device cuda   # NVIDIA
--device cpu
```

**Switch dataset / backbone** (must match the checkpoint):
```powershell
python scripts/infer_image.py --weights weights/tusimple_18.pth --dataset tusimple --input my.jpg
```

See [weights/README.md](weights/README.md) for download links to other checkpoints.

## Use as a library in another project

Install this repo in editable mode:
```powershell
pip install -e path\to\fast-lane-detection
```

Then from any project:
```python
import cv2
from ufld import LaneDetector, draw_lanes, pick_device

detector = LaneDetector(
    weights_path="weights/culane_18.pth",
    dataset="culane",
    device=pick_device("auto"),
)

frame = cv2.imread("road.jpg")
result = detector(frame)        # result.lanes -> list of [(x, y), ...]
overlay = draw_lanes(frame, result)
cv2.imwrite("out.jpg", overlay)
```

The package has no hard dependency on any harness — pass it a BGR `numpy` array, get back lane points. Suitable for ROS nodes, real-time pipelines, batch jobs, etc.

## Public API

```python
from ufld import (
    LaneDetector,        # The main class — call detector(frame_bgr) -> LaneResult
    LaneResult,          # dataclass with .lanes: list of [(x, y), ...] per lane
    ParsingNet,          # Lower-level nn.Module, if you want to build your own pipeline
    draw_lanes,          # Helper to overlay lane points on an image
    pick_device,         # "auto" | "dml" | "cuda" | "cpu" -> torch.device
    DATASETS,            # Per-dataset config dict
    CULANE_ROW_ANCHOR,
    TUSIMPLE_ROW_ANCHOR,
)
```

## Credits

Model architecture and pre-trained weights are from the original Ultra-Fast-Lane-Detection authors:

> Qin, Z., Wang, H., Li, X. *Ultra Fast Structure-aware Deep Lane Detection.* ECCV 2020.
> [github.com/cfzd/Ultra-Fast-Lane-Detection](https://github.com/cfzd/Ultra-Fast-Lane-Detection)

This repo restructures their code for inference-only use on non-CUDA hardware. Released under the upstream MIT license.
