# Roblox RL Agent — паркур через захват экрана

Проект для обучения RL-агента (PPO), который проходит паркур-уровень в Roblox.
Агент «видит» игру через скриншоты и управляет персонажем эмуляцией клавиатуры.

## ASCII-архитектура

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         ХОСТ (Windows / macOS / Linux)                   │
│  ┌──────────┐   ┌──────────────┐   ┌─────────────────┐   ┌───────────┐ │
│  │  Roblox  │◄──│ input_       │◄──│   run_agent.py  │──►│  HTTP     │ │
│  │  (окно)  │──►│ emulator.py  │   │  (главный цикл) │   │  client   │ │
│  └──────────┘   └──────────────┘   └────────┬────────┘   └─────┬─────┘ │
│        ▲                    ▲                 │                  │       │
│        │                    │                 ▼                  │       │
│        │             screen_capture.py   reward_detector.py      │       │
│        │                    │                 ▲                  │       │
│        └────────────────────┴─────────────────┘                  │       │
└──────────────────────────────────────────────────────────────────┼───────┘
                                                                   │ :8000
┌──────────────────────────────────────────────────────────────────┼───────┐
│                         DOCKER (CPU only)                        ▼       │
│  ┌─────────────┐    ┌──────────────┐    ┌────────────┐    ┌─────────────┐ │
│  │  server.py  │◄──►│ host_bridge  │◄──►│  rl_env.py │◄──►│ train.py    │ │
│  │  (FastAPI)  │    │ Event+Queue  │    │ (Gymnasium)│    │ PPO + TB    │ │
│  └─────────────┘    └──────────────┘    └────────────┘    └─────────────┘ │
│         ▲                                              models/  logs/       │
│         │ inference.py (без learn)                                          │
└─────────┴───────────────────────────────────────────────────────────────────┘
```

## Быстрый старт

```bash
# 1. Хост: venv + зависимости
cd roblox-rl-agent
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt # НЕ pip install cv2 — OpenCV это opencv-python

# 2. Настроить trainer/config.yaml (capture_region, цвета меток)

# 3. Визуальная рамка на рабочем столе (рекомендуется)
python host/region_overlay.py --show
# или выделить мышью:
python host/region_overlay.py --pick

# 4. Проверка скриншотом
python host/calibrate.py

# 4. Docker: обучение
docker compose build
docker compose run --rm trainer python train.py

# 5. Хост: агент (в другом терминале)
python host/run_agent.py --mode train

# 6. TensorBoard
tensorboard --logdir logs/tensorboard
```

Подробнее: [docs/SETUP.md](docs/SETUP.md)

## Структура файлов

| Путь | Назначение |
|------|------------|
| `trainer/config.yaml` | Единый конфиг: observation, регион экрана, награды, PPO, таймауты |
| `trainer/host_bridge.py` | Потокобезопасный мост HTTP ↔ Gymnasium (`Event` + `Queue`, timeout 30 с) |
| `trainer/server.py` | REST API: `GET /health`, `POST /reset`, `POST /step` |
| `trainer/rl_env.py` | Gymnasium-среда для Stable-Baselines3, формат obs channel-last |
| `trainer/train.py` | PPO обучение + TensorBoard + чекпоинты |
| `trainer/inference.py` | Загрузка `.zip` и inference без `learn()` |
| `host/screen_capture.py` | mss + resize + grayscale + frame stack |
| `host/input_emulator.py` | pynput: W/A/S/D/Space |
| `host/reward_detector.py` | OpenCV: прогресс, смерть, стагнация |
| `host/run_agent.py` | Главный цикл на хосте |
| `host/region_overlay.py` | **Рамка на рабочем столе** — куда поставить окно Roblox |
| `host/calibrate.py` | Скриншот региона для проверки координат |
| `docker/Dockerfile.trainer` | CPU-образ тренера |
| `docker-compose.yml` | Порт 8000, volumes `models/`, `logs/` |
| `docs/*.md` | Архитектура, установка, теория, troubleshooting |

## Документация

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — разделение хост/Docker, поток данных
- [HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) — PPO, policy network, формат изображений
- [SETUP.md](docs/SETUP.md) — пошаговая установка + подготовка уровня в Roblox
- [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — типичные проблемы

## Лицензия

Учебный проект — используйте и изменяйте свободно.
