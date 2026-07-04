"""
screen_capture.py — захват региона экрана с окном Roblox (только хост).

ЗАЧЕМ на хосте, а не в Docker:
  Контейнер не видит окна GUI хоста. mss читает пиксели напрямую с монитора.

Что делает модуль:
  1. Вырезает прямоугольник capture_region из config.yaml
  2. Масштабирует до observation.width × observation.height (по умолчанию 228×128, 16:9)
  3. Переводит в grayscale (если включено)
  4. Хранит ring buffer из frame_stack кадров
  5. Отдаёт observation shape (H, W, C) channel-last для CnnPolicy
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import cv2
import mss
import numpy as np
import yaml


def load_config(config_path: Optional[Path] = None) -> dict:
    """Читаем общий config.yaml из trainer/ (один источник правды)."""
    path = config_path or Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class ScreenCapture:
    """
    Захват экрана с настраиваемым регионом и frame stacking.

    Каждый новый кадр сдвигает стек: [t-3, t-2, t-1, t] → 4 канала по оси C.
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        self.cfg = config or load_config()
        obs = self.cfg["observation"]
        region = self.cfg["capture_region"]

        self.width = int(obs["width"])
        self.height = int(obs["height"])
        self.grayscale = bool(obs.get("grayscale", True))
        self.frame_stack = int(obs["frame_stack"])

        # mss использует dict с left, top, width, height
        self.monitor = {
            "left": int(region["x"]),
            "top": int(region["y"]),
            "width": int(region["width"]),
            "height": int(region["height"]),
        }

        self._sct = mss.MSS()
        # Буфер последних кадров (каждый H×W, grayscale)
        self._frames: Deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._bootstrap_with_black()

    def _bootstrap_with_black(self) -> None:
        """
        До первого реального кадра заполняем стек чёрными кадрами.
        Иначе при старте CnnPolicy получит неполный стек.
        """
        blank = np.zeros((self.height, self.width), dtype=np.uint8)
        for _ in range(self.frame_stack):
            self._frames.append(blank.copy())

    def grab_raw_frame(self) -> np.ndarray:
        """
        Один кадр BGR с экрана (без стека), уже resize под observation.
        """
        shot = self._sct.grab(self.monitor)
        # mss: BGRA → BGR
        frame = np.array(shot, dtype=np.uint8)[:, :, :3]

        if (frame.shape[1], frame.shape[0]) != (self.width, self.height):
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

        if self.grayscale:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def grab_stacked_observation(self) -> np.ndarray:
        """
        Захват + обновление стека → массив (H, W, C) uint8 channel-last.

        C = frame_stack для grayscale (каждый канал — момент времени).
        """
        frame = self.grab_raw_frame()
        self._frames.append(frame)

        if self.grayscale:
            # stack по последней оси: (H, W, stack)
            return np.stack(list(self._frames), axis=-1).astype(np.uint8)

        # Цветной режим (если grayscale=false): каждый кадр 3 канала
        stacked = np.concatenate(list(self._frames), axis=-1)
        return stacked.astype(np.uint8)

    def reset_stack(self) -> None:
        """Сброс стека при новом эпизоде (опционально вызывается из run_agent)."""
        self._frames.clear()
        self._bootstrap_with_black()

    def get_region(self) -> Dict[str, int]:
        """Текущий регион захвата — для calibrate.py и отладки."""
        return dict(self.monitor)

    def grab_full_region_bgr(self) -> np.ndarray:
        """
        Полный кадр capture_region в исходном разрешении (BGR), без resize.
        Для calibrate.py — чтобы видеть ровно ту область, что задана в config.
        """
        shot = self._sct.grab(self.monitor)
        frame = np.array(shot, dtype=np.uint8)
        if frame.size == 0:
            raise RuntimeError(
                f"Захват вернул пустой кадр. Проверьте capture_region: {self.monitor}"
            )
        return frame[:, :, :3]

    def close(self) -> None:
        self._sct.close()

    @property
    def observation_shape(self) -> Tuple[int, int, int]:
        c = self.frame_stack if self.grayscale else self.frame_stack * 3
        return (self.height, self.width, c)
