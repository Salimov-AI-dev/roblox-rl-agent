"""
train.py — обучение PPO в Docker (CPU).

ЗАЧЕМ отдельный скрипт:
  Запускается параллельно с server.py: в одном процессе поднимаем uvicorn
  в фоновом потоке, в главном — model.learn(). SB3 вызывает RobloxParkourEnv,
  который блокируется на HostBridge, пока хост не шлёт кадры.

Логирование TensorBoard:
  - reward, ep_len — стандартные метрики SB3
  - loss (policy_loss, value_loss, entropy) — через SB3 logger

Чекпоинты каждые checkpoint_every шагов в models/.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import uvicorn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from rl_env import RobloxParkourEnv, load_config
from server import app, CONFIG


def run_server_in_background() -> threading.Thread:
    """
    API должен слушать ДО того, как хост подключится.
    uvicorn в daemon-потоке — при выходе train.py процесс завершится.
    """
    host = CONFIG["server"]["host"]
    port = int(CONFIG["server"]["port"])

    def _serve():
        uvicorn.run(app, host=host, port=port, log_level="info")

    thread = threading.Thread(target=_serve, name="uvicorn-server", daemon=True)
    thread.start()
    # Даём серверу время подняться
    time.sleep(1.5)
    return thread


def main() -> None:
    cfg = CONFIG
    train_cfg = cfg["training"]

    models_dir = Path(__file__).resolve().parent.parent / "models"
    logs_dir = Path(__file__).resolve().parent.parent / "logs" / "tensorboard"
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Roblox RL Trainer — PPO (CPU)")
    print("Поднимаем HTTP API, затем ждём хост (run_agent.py)...")
    print(f"TensorBoard: tensorboard --logdir {logs_dir}")
    print("=" * 60)

    run_server_in_background()

    env = RobloxParkourEnv(config=cfg)

    # CnnPolicy ожидает channel-last uint8 — см. rl_env.build_observation_space
    model = PPO(
        policy="CnnPolicy",
        env=env,
        learning_rate=float(train_cfg["learning_rate"]),
        n_steps=int(train_cfg["n_steps"]),
        batch_size=int(train_cfg["batch_size"]),
        n_epochs=int(train_cfg["n_epochs"]),
        gamma=float(train_cfg["gamma"]),
        verbose=1,
        seed=int(train_cfg.get("seed", 42)),
        tensorboard_log=str(logs_dir),
    )

    # Явная настройка логгера SB3 → TensorBoard (loss, reward, ep_len)
    model.set_logger(configure(str(logs_dir), ["stdout", "tensorboard"]))

    checkpoint_cb = CheckpointCallback(
        save_freq=int(train_cfg["checkpoint_every"]),
        save_path=str(models_dir),
        name_prefix="ppo_checkpoint",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    total = int(train_cfg["total_timesteps"])
    print(f"Старт обучения на {total} timesteps...")
    print("На хосте выполните: python host/run_agent.py --mode train")

    try:
        model.learn(total_timesteps=total, callback=checkpoint_cb, progress_bar=True)
    except KeyboardInterrupt:
        print("\nОбучение прервано пользователем.")

    final_path = models_dir / "ppo_roblox_parkour_final"
    model.save(str(final_path))
    print(f"Финальная модель сохранена: {final_path}.zip")


if __name__ == "__main__":
    main()
