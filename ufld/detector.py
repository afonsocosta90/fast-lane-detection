"""High-level lane detector wrapper around ParsingNet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import scipy.special
import torch
import torchvision.transforms as T

from .constants import DATASETS, NUM_LANES
from .model import ParsingNet, load_pretrained


@dataclass
class LaneResult:
    """One lane = list of (x, y) pixel points in the original image. Empty
    lanes (fewer than 2 detected anchor rows) are filtered out."""
    lanes: List[List[Tuple[int, int]]]


class LaneDetector:
    def __init__(
        self,
        weights_path: str,
        dataset: str = "culane",
        backbone: str = "18",
        device: torch.device | None = None,
    ):
        if dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {list(DATASETS)}")

        cfg = DATASETS[dataset]
        self.cfg = cfg
        self.device = device or torch.device("cpu")

        cls_dim = (cfg["griding_num"] + 1, cfg["cls_num_per_lane"], NUM_LANES)
        self.model = ParsingNet(backbone=backbone, cls_dim=cls_dim)
        load_pretrained(self.model, weights_path, map_location="cpu")
        self.model.eval().to(self.device)

        h, w = cfg["input_size"]
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self._input_h, self._input_w = h, w

        # Precompute decoding helpers.
        self._col_sample = np.linspace(0, w - 1, cfg["griding_num"])
        self._col_sample_w = self._col_sample[1] - self._col_sample[0]
        self._idx = (np.arange(cfg["griding_num"]) + 1).reshape(-1, 1, 1)

    @torch.no_grad()
    def __call__(self, frame_bgr: np.ndarray) -> LaneResult:
        """Run inference on a BGR image (as returned by cv2.imread / VideoCapture)."""
        img_h, img_w = frame_bgr.shape[:2]

        # Resize -> RGB -> normalised tensor on device.
        resized = cv2.resize(frame_bgr, (self._input_w, self._input_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        x = self.transform(rgb).unsqueeze(0).to(self.device)

        out = self.model(x)[0].detach().cpu().numpy()  # (griding+1, rows, lanes)
        return self._decode(out, img_w, img_h)

    def _decode(self, out: np.ndarray, img_w: int, img_h: int) -> LaneResult:
        cfg = self.cfg
        griding_num = cfg["griding_num"]
        row_anchor = cfg["row_anchor"]
        rows = cfg["cls_num_per_lane"]

        # Flip rows so they are ordered top->bottom in the output image.
        out = out[:, ::-1, :]

        prob = scipy.special.softmax(out[:-1, :, :], axis=0)
        loc = np.sum(prob * self._idx, axis=0)
        argmax = np.argmax(out, axis=0)
        loc[argmax == griding_num] = 0  # "no lane" cells

        lanes: List[List[Tuple[int, int]]] = []
        for lane_i in range(loc.shape[1]):
            if np.sum(loc[:, lane_i] != 0) <= 2:
                continue
            pts: List[Tuple[int, int]] = []
            for row_i in range(loc.shape[0]):
                v = loc[row_i, lane_i]
                if v <= 0:
                    continue
                x = int(v * self._col_sample_w * img_w / self._input_w) - 1
                y = int(img_h * (row_anchor[rows - 1 - row_i] / self._input_h)) - 1
                pts.append((x, y))
            lanes.append(pts)

        return LaneResult(lanes=lanes)


def draw_lanes(image: np.ndarray, result: LaneResult, radius: int = 5) -> np.ndarray:
    """Draw lane points on a copy of `image` and return it."""
    vis = image.copy()
    for lane in result.lanes:
        for (x, y) in lane:
            cv2.circle(vis, (x, y), radius, (0, 255, 0), -1)
    return vis
