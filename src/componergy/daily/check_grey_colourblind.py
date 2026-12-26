import sys

import numpy as np
from PIL import Image

from componergy.daily import config

GREY = np.repeat([[0.2126, 0.7152, 0.0722]], 3, axis=0)
DEUTERANOPIA = np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])
PROTANOPIA = np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]])
WIDEST = 1000


def to_linear(values):
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def to_screen(values):
    values = np.clip(values, 0, 1)
    return np.where(values <= 0.0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - 0.055)


def versions(picture):
    linear = to_linear(np.asarray(picture, dtype=float) / 255)
    return [to_screen(linear @ matrix.T) for matrix in (GREY, DEUTERANOPIA, PROTANOPIA)]


def check(path):
    picture = Image.open(path).convert("RGB")
    picture.thumbnail((WIDEST, WIDEST), Image.LANCZOS)
    target = config.F1_CHECK_DIR / f"check_{path.stem}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")
    Image.fromarray((np.hstack(versions(picture)) * 255).round().astype("uint8")).save(tmp_path, format="PNG")
    tmp_path.replace(target)
    return target


def main(names=None):
    for name in names or config.F1_FIGURE_NAMES:
        print(check(config.F1_FIGURE_PATHS[name]["png"]))


if __name__ == "__main__":
    main(sys.argv[1:])
