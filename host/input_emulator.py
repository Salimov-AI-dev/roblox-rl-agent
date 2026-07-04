"""
input_emulator.py — эмуляция клавиатуры для управления персонажем в Roblox.

ЗАЧЕМ на хосте:
  Отправка реальных key events в ОС — только с машины, где запущена игра.

Action space Discrete(5):
  0 — W (вперёд)
  1 — S (назад)
  2 — A (влево)
  3 — D (вправо)
  4 — Space (прыжок)

Маппинг ключей берётся из config.yaml → actions.keys
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pynput.keyboard import Controller, Key


def load_config(config_path: Optional[Path] = None) -> dict:
    path = config_path or Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Спецклавиши pynput (не символьные)
_SPECIAL_KEYS: Dict[str, Key] = {
    "space": Key.space,
    "shift": Key.shift,
    "ctrl": Key.ctrl,
    "alt": Key.alt,
}


class InputEmulator:
    """Нажимает одну клавишу за шаг (discrete action)."""

    def __init__(self, config: Optional[dict] = None) -> None:
        self.cfg = config or load_config()
        actions_cfg = self.cfg["actions"]
        self._key_names: List[str] = list(actions_cfg["keys"])
        self._hold_ms = int(actions_cfg.get("hold_ms", 50))
        self._keyboard = Controller()

    def _resolve_key(self, name: str):
        """Строка из config → объект pynput Key или символ."""
        lower = name.lower().strip()
        if lower in _SPECIAL_KEYS:
            return _SPECIAL_KEYS[lower]
        return lower  # 'w', 'a', ...

    def execute(self, action: int) -> None:
        """
        Выполнить дискретное действие: press → короткая пауза → release.
        """
        if action < 0 or action >= len(self._key_names):
            raise ValueError(f"Недопустимый action={action}, ожидается 0..{len(self._key_names)-1}")

        key = self._resolve_key(self._key_names[action])
        self._keyboard.press(key)
        time.sleep(self._hold_ms / 1000.0)
        self._keyboard.release(key)

    def action_name(self, action: int) -> str:
        """Человекочитаемое имя для логов."""
        return self._key_names[action] if 0 <= action < len(self._key_names) else "?"
