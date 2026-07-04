"""
image_io.py — сохранение изображений на Windows с путями в Unicode.

ЗАЧЕМ:
  cv2.imwrite() на Windows часто возвращает False для путей с кириллицей
  (например C:\\Users\\Ильнур\\...). Файл «не появляется», хотя скрипт не падает.
  Обход: cv2.imencode + запись bytes через pathlib.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def save_image(path: Path | str, image: np.ndarray) -> Path:
    """
    Сохранить BGR/grayscale изображение в PNG/JPG. Возвращает абсолютный путь.

    Raises:
        RuntimeError: если кодирование или запись не удались.
    """
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    suffix = out.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"cv2.imencode не смог закодировать изображение для {out}")

    out.write_bytes(encoded.tobytes())

    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"Файл не записан или пустой: {out}")

    return out
