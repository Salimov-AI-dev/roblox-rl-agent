"""
reward_detector.py — вычисление награды и флагов конца эпизода по кадру экрана.

ЗАЧЕМ отдельный модуль:
  RL-сервер не видит игру; хост оценивает прогресс по пикселям (OpenCV).

Три механизма:
  1. Прогресс — доля пикселей цветовой метки (cv2.inRange в HSV)
  2. Смерть/рестарт — резкая смена кадра (MSE между кадрами)
  3. Стагнация — штраф, если прогресс не растёт N кадров подряд
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import yaml


def load_config(config_path: Optional[Path] = None) -> dict:
    path = config_path or Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class RewardResult:
    """Результат одного шага детектора."""

    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any] = field(default_factory=dict)


class RewardDetector:
    """
    Stateful-детектор: хранит предыдущий кадр и прогресс между шагами.
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        self.cfg = config or load_config()
        self.reward_cfg = self.cfg["reward"]
        self.death_cfg = self.cfg["death_detection"]

        hsv = self.reward_cfg["progress_color_hsv"]
        self._hsv_lower = np.array(
            [hsv["h_min"], hsv["s_min"], hsv["v_min"]], dtype=np.uint8
        )
        self._hsv_upper = np.array(
            [hsv["h_max"], hsv["s_max"], hsv["v_max"]], dtype=np.uint8
        )

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_progress: float = 0.0
        self._stagnation_counter: int = 0
        self._death_streak: int = 0

    def reset_episode(self) -> None:
        """Вызывается при начале нового эпизода на хосте."""
        self._prev_gray = None
        self._prev_progress = 0.0
        self._stagnation_counter = 0
        self._death_streak = 0

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        """Приводим кадр к grayscale для сравнения и маски."""
        if frame.ndim == 2:
            return frame
        if frame.ndim == 3 and frame.shape[2] == 1:
            return frame[:, :, 0]
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        raise ValueError(f"Неподдерживаемый shape кадра: {frame.shape}")

    def _progress_ratio(self, gray: np.ndarray) -> float:
        """
        Доля пикселей «метки прогресса» в кадре (0..1).
        Чем дальше по маршруту — тем больше зелёных маркеров в зоне видимости
        (если камера следует за маршрутом) ИЛИ меняется расположение маски.
        """
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self._hsv_lower, self._hsv_upper)
        total = mask.size
        if total == 0:
            return 0.0
        return float(np.count_nonzero(mask)) / float(total)

    def _frame_mse(self, a: np.ndarray, b: np.ndarray) -> float:
        """Среднеквадратичное отличие двух grayscale-кадров."""
        diff = a.astype(np.float32) - b.astype(np.float32)
        return float(np.mean(diff * diff))

    def compute(self, frame: np.ndarray) -> RewardResult:
        """
        Основной метод: принимает raw/grayscale кадр (H,W) или (H,W,C),
        возвращает reward и флаги terminated/truncated.
        """
        gray = self._to_gray(frame)
        info: Dict[str, Any] = {}

        reward = float(self.reward_cfg.get("step_penalty", -0.01))
        terminated = False
        truncated = False

        progress = self._progress_ratio(gray)
        info["progress_ratio"] = progress

        # --- Прогресс: награда за прирост доли метки ---
        progress_delta = progress - self._prev_progress
        info["progress_delta"] = progress_delta
        if progress_delta > 0:
            reward += progress_delta * float(self.reward_cfg.get("progress_reward_scale", 1.0))
            self._stagnation_counter = 0
        else:
            self._stagnation_counter += 1

        # --- Стагнация ---
        stagnation_limit = int(self.reward_cfg.get("stagnation_frames", 60))
        if self._stagnation_counter >= stagnation_limit:
            reward += float(self.reward_cfg.get("stagnation_penalty", -0.1))
            info["stagnation"] = True
            # truncated = «эпизод затянулся без прогресса», не обязательно смерть
            truncated = True
        else:
            info["stagnation"] = False

        # --- Завершение уровня ---
        if progress >= float(self.reward_cfg.get("completion_threshold", 0.85)):
            reward += float(self.reward_cfg.get("completion_bonus", 10.0))
            terminated = True
            info["level_complete"] = True

        # --- Детекция смерти по резкой смене кадра ---
        if self._prev_gray is not None:
            mse = self._frame_mse(self._prev_gray, gray)
            info["frame_mse"] = mse
            threshold = float(self.death_cfg.get("frame_diff_threshold", 45.0))
            need_consecutive = int(self.death_cfg.get("consecutive_frames", 3))

            if mse >= threshold:
                self._death_streak += 1
            else:
                self._death_streak = 0

            info["death_streak"] = self._death_streak

            if self._death_streak >= need_consecutive:
                reward += float(self.death_cfg.get("death_penalty", -5.0))
                terminated = True
                info["death_detected"] = True
                self._death_streak = 0
        else:
            info["frame_mse"] = 0.0

        self._prev_gray = gray.copy()
        self._prev_progress = progress

        return RewardResult(
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
