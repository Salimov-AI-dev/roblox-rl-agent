"""
rl_env.py — Gymnasium-среда для Stable-Baselines3, подключённая к хосту через HostBridge.

ЗАЧЕМ:
  SB3 ожидает стандартный интерфейс Env: reset() → obs, step(action) → (obs, reward, done, info).
  Реальная «среда» — окно Roblox на хосте; этот класс лишь блокируется на мосте, пока
  run_agent.py не пришлёт кадр и награду по HTTP.

Формат observation для CnnPolicy (Stable-Baselines3):
  - Каналы ПОСЛЕДНИМИ (channel-last): shape = (height, width, channels)
  - Для grayscale + frame stacking: channels = frame_stack (например 4)
  - dtype = uint8, диапазон [0, 255]
  - SB3 сам нормализует uint8-изображения делением на 255 внутри CnnPolicy

Подробнее — docs/HOW_IT_WORKS.md, раздел «Формат изображения».
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from host_bridge import HostBridge, HostTimeoutError, get_bridge


def load_config(config_path: Optional[Path] = None) -> dict:
    path = config_path or Path(__file__).parent / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_observation_space(cfg: dict) -> spaces.Box:
    """
    Строим Box под CnnPolicy: (H, W, C) channel-last, uint8.
    C = frame_stack при grayscale (каждый «канал» — один кадр во времени).
    """
    obs_cfg = cfg["observation"]
    h = int(obs_cfg["height"])
    w = int(obs_cfg["width"])
    stack = int(obs_cfg["frame_stack"])
    # Один grayscale-кадр = один канал; 4 кадра → C=4
    channels = stack if obs_cfg.get("grayscale", True) else stack * 3
    return spaces.Box(low=0, high=255, shape=(h, w, channels), dtype=np.uint8)


class RobloxParkourEnv(gym.Env):
    """
    Виртуальная среда: физика и рендер на хосте, RL-логика в Docker.

    metadata нужен SB3 для рендеринга (у нас рендер на хосте, поэтому minimal).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: Optional[dict] = None,
        bridge: Optional[HostBridge] = None,
    ) -> None:
        super().__init__()
        self.cfg = config or load_config()
        self.bridge = bridge or get_bridge(
            timeout_sec=float(self.cfg["server"].get("host_timeout_sec", 30))
        )

        self.action_space = spaces.Discrete(int(self.cfg["actions"]["count"]))
        self.observation_space = build_observation_space(self.cfg)

        # Последнее наблюдение — для render() и отладки
        self._last_obs: Optional[np.ndarray] = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Ждём POST /reset от хоста с первым кадром нового эпизода.
        """
        super().reset(seed=seed)
        obs = self.bridge.wait_for_reset_observation()
        obs = self._ensure_obs_format(obs)
        self._last_obs = obs
        return obs, {}

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Передаём action мосту → HTTP отдаёт его хосту → ждём следующий кадр.

        Блокировка с таймаутом реализована в HostBridge.provide_action_and_wait_step().
        При таймауте — HostTimeoutError (не зависаем навечно).
        """
        payload = self.bridge.provide_action_and_wait_step(int(action))
        obs = self._ensure_obs_format(payload.observation)
        self._last_obs = obs
        return (
            obs,
            float(payload.reward),
            bool(payload.terminated),
            bool(payload.truncated),
            dict(payload.info),
        )

    def _ensure_obs_format(self, obs: np.ndarray) -> np.ndarray:
        """
        Приводим массив к (H, W, C) uint8 — ожидание CnnPolicy.

        Хост может прислать (C, H, W) по ошибке; здесь исправляем channel-first → last.
        """
        expected = self.observation_space.shape
        obs = np.asarray(obs, dtype=np.uint8)

        if obs.shape == expected:
            return obs

        # channel-first (C, H, W) → (H, W, C)
        if obs.ndim == 3 and obs.shape[0] == expected[2] and obs.shape[1:] == expected[:2]:
            return np.transpose(obs, (1, 2, 0))

        if obs.shape[:2] == expected[:2] and obs.shape[2] != expected[2]:
            raise ValueError(
                f"Неверное число каналов: got {obs.shape}, expected {expected}. "
                "Проверьте frame_stack на хосте и в config.yaml."
            )

        raise ValueError(f"Observation shape {obs.shape} не совпадает с {expected}.")

    def render(self) -> None:
        """Рендер выполняется на хосте; здесь заглушка для совместимости с Gymnasium."""
        return None

    def close(self) -> None:
        return None


# Экспорт для SB3 make_vec_env при необходимости
def make_env(config_path: Optional[str] = None) -> RobloxParkourEnv:
    cfg = load_config(Path(config_path)) if config_path else load_config()
    return RobloxParkourEnv(config=cfg)
