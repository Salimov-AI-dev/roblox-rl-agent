"""
inference.py — запуск обученной политики без градиентов и без learn().

ЗАЧЕМ:
  После обучения нужно играть только inference: загружаем .zip из models/,
  регистрируем predict в HostBridge, поднимаем server.py и ждём хост.

На хосте: python host/run_agent.py --mode inference
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import uvicorn
from stable_baselines3 import PPO

from rl_env import RobloxParkourEnv, load_config
from server import app, register_inference_model, CONFIG


def run_server_in_background() -> threading.Thread:
    host = CONFIG["server"]["host"]
    port = int(CONFIG["server"]["port"])

    def _serve():
        uvicorn.run(app, host=host, port=port, log_level="info")

    thread = threading.Thread(target=_serve, name="uvicorn-inference", daemon=True)
    thread.start()
    time.sleep(1.5)
    return thread


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference обученной PPO-модели")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Путь к .zip без расширения (по умолчанию — последний final или checkpoint)",
    )
    args = parser.parse_args()

    cfg = CONFIG
    models_dir = Path(__file__).resolve().parent.parent / "models"

    if args.model:
        model_path = Path(args.model)
    else:
        final = models_dir / "ppo_roblox_parkour_final.zip"
        if final.exists():
            model_path = final
        else:
            checkpoints = sorted(models_dir.glob("ppo_checkpoint_*_steps.zip"))
            if not checkpoints:
                raise FileNotFoundError(
                    f"Модель не найдена в {models_dir}. Сначала обучите train.py."
                )
            model_path = checkpoints[-1]

    # Убираем .zip если передали с расширением — SB3 load ожидает путь без .zip
    load_path = str(model_path).removesuffix(".zip")
    print(f"Загрузка модели: {load_path}.zip")

    env = RobloxParkourEnv(config=cfg)
    model = PPO.load(load_path, env=env)

    register_inference_model(model)
    run_server_in_background()

    print("=" * 60)
    print("Inference-сервер запущен. Ожидаем хост...")
    print("На хосте: python host/run_agent.py --mode inference")
    print("Ctrl+C для остановки")
    print("=" * 60)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nInference остановлен.")


if __name__ == "__main__":
    main()
