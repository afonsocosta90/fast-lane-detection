"""Row anchors and per-dataset hyperparameters.

Row anchors are fixed image-y positions (in the 288-tall input) at which the
network predicts a discrete column index for each of the 4 lanes. They come
from the original Tusimple / CULane evaluation protocols.
"""

TUSIMPLE_ROW_ANCHOR = [
    64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112,
    116, 120, 124, 128, 132, 136, 140, 144, 148, 152, 156, 160, 164,
    168, 172, 176, 180, 184, 188, 192, 196, 200, 204, 208, 212, 216,
    220, 224, 228, 232, 236, 240, 244, 248, 252, 256, 260, 264, 268,
    272, 276, 280, 284,
]

CULANE_ROW_ANCHOR = [
    121, 131, 141, 150, 160, 170, 180, 189, 199, 209,
    219, 228, 238, 248, 258, 267, 277, 287,
]


# Per-dataset settings used by the released ResNet-18 checkpoints.
# `griding_num` = number of horizontal grid cells the network classifies into
# (an extra "no-lane" class is appended → cls_dim[0] = griding_num + 1).
DATASETS = {
    "culane": {
        "griding_num": 200,
        "row_anchor": CULANE_ROW_ANCHOR,
        "cls_num_per_lane": len(CULANE_ROW_ANCHOR),  # 18
        "input_size": (288, 800),
        "default_img_size": (1640, 590),
    },
    "tusimple": {
        "griding_num": 100,
        "row_anchor": TUSIMPLE_ROW_ANCHOR,
        "cls_num_per_lane": len(TUSIMPLE_ROW_ANCHOR),  # 56
        "input_size": (288, 800),
        "default_img_size": (1280, 720),
    },
}

NUM_LANES = 4
