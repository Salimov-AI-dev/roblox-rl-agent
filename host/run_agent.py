"""
run_agent.py — главный цикл хостового агента (вне Docker).

ЗАЧЕМ:
  Связывает захват экрана, детектор награды и эмулятор клавиатуры с HTTP API
  тренера в Docker. Именно этот скрипт «крутит» реальную игру.

Цикл одного шага:
  1. Захват stacked observation
  2. reward_detector → reward, done
  3. POST /step (или /reset) → получить action
  4. input_emulator → нажать клавишу
  5. Пауза step_delay_sec

Запуск:
  python host/run_agent.py --mode train
  python host/run_agent.py --mode inference
"""

from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import requests
import yaml

from input_emulator import InputEmulator
from reward_detector import RewardDetector
from screen_capture import ScreenCapture


def load_config(config_path: Optional[Path] = None) -> dict:
    path = config_path or Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def encode_observation(obs: np.ndarray) -> Dict[str, Any]:
    """
    Упаковка (H,W,C) uint8 в JSON для FastAPI.
    base64 от contiguous bytes — компактнее, чем flat list.
    """
    obs = np.ascontiguousarray(obs, dtype=np.uint8)
    b64 = base64.b64encode(obs.tobytes()).decode("ascii")
    return {
        "observation_b64": b64,
        "shape": list(obs.shape),
    }


class TrainerClient:
    """HTTP-клиент к Docker-тренеру."""

    def __init__(self, base_url: str, timeout_sec: float = 35.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout_sec

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def reset(self, obs: np.ndarray) -> int:
        body = encode_observation(obs)
        r = requests.post(f"{self.base_url}/reset", json=body, timeout=self.timeout)
        r.raise_for_status()
        return int(r.json()["action"])

    def step(
        self,
        obs: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Dict[str, Any],
    ) -> int:
        body = {
            **encode_observation(obs),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
        }
        r = requests.post(f"{self.base_url}/step", json=body, timeout=self.timeout)
        r.raise_for_status()
        return int(r.json()["action"])


def wait_for_server(client: TrainerClient, max_wait_sec: float = 120.0) -> None:
    """
    Ждём, пока train.py / inference.py поднимут API.
    """
    print("Ожидание trainer API (/health)...")
    start = time.time()
    while time.time() - start < max_wait_sec:
        if client.health():
            print("Trainer API доступен.")
            return
        time.sleep(2)
    raise TimeoutError(
        f"Trainer API не ответил за {max_wait_sec} с. "
        "Запустите: docker compose run --rm trainer python train.py"
    )


def run_episode_loop(
    capture: ScreenCapture,
    detector: RewardDetector,
    input_em: InputEmulator,
    client: TrainerClient,
    cfg: dict,
    max_steps: Optional[int] = None,
) -> None:
    """
    Бесконечный цикл эпизодов, пока пользователь не прервёт Ctrl+C.
    """
    host_cfg = cfg["host"]
    step_delay = float(host_cfg.get("step_delay_sec", 0.05))
    respawn_wait = float(host_cfg.get("respawn_wait_sec", 3.0))
    server_timeout = float(cfg["server"].get("host_timeout_sec", 30)) + 5.0
    client.timeout = server_timeout

    step_in_episode = 0

    while True:
        capture.reset_stack()
        detector.reset_episode()
        obs = capture.grab_stacked_observation()

        print("\n--- Новый эпизод: POST /reset ---")
        action = client.reset(obs)
        step_in_episode = 0

        while True:
            print(
                f"  step {step_in_episode}: action={action} ({input_em.action_name(action)})"
            )
            input_em.execute(action)
            time.sleep(step_delay)

            raw = capture.grab_raw_frame()
            reward_result = detector.compute(raw)
            obs = capture.grab_stacked_observation()

            done = reward_result.terminated or reward_result.truncated
            print(
                f"    reward={reward_result.reward:.3f} "
                f"progress={reward_result.info.get('progress_ratio', 0):.4f} "
                f"done={done}"
            )

            if done:
                # Финальный step с флагами конца эпизода
                action = client.step(
                    obs,
                    reward_result.reward,
                    reward_result.terminated,
                    reward_result.truncated,
                    reward_result.info,
                )
                print("  Эпизод завершён. Ожидание respawn...")
                time.sleep(respawn_wait)
                break

            action = client.step(
                obs,
                reward_result.reward,
                reward_result.terminated,
                reward_result.truncated,
                reward_result.info,
            )
            step_in_episode += 1

            if max_steps is not None and step_in_episode >= max_steps:
                print("  Достигнут max_steps — принудительный reset.")
                time.sleep(respawn_wait)
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Хостовый RL-агент для Roblox")
    parser.add_argument(
        "--mode",
        choices=["train", "inference"],
        default="train",
        help="train — во время обучения PPO; inference — только predict",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Путь к config.yaml (по умолчанию trainer/config.yaml)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Лимит шагов на эпизод (отладка)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config) if args.config else None
    cfg = load_config(cfg_path)
    server_url = cfg["host"]["server_url"]

    print("=" * 60)
    print(f"Roblox Host Agent — режим: {args.mode}")
    print(f"Server: {server_url}")
    print("Убедитесь, что окно Roblox видимо и capture_region настроен.")
    print("=" * 60)

    client = TrainerClient(server_url)
    wait_for_server(client)

    capture = ScreenCapture(cfg)
    detector = RewardDetector(cfg)
    input_em = InputEmulator(cfg)

    print(f"Observation shape (H,W,C): {capture.observation_shape}")

    try:
        run_episode_loop(
            capture, detector, input_em, client, cfg, max_steps=args.max_steps
        )
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
    finally:
        capture.close()


if __name__ == "__main__":
    main()
