# Установка и первый запуск

## Требования

- **Windows 10/11** (основная целевая платформа; хост работает и на macOS/Linux)
- **Python 3.10+** на хосте
- **Docker Desktop** (для тренера)
- **Roblox** + паркур-уровень с визуальными маркерами (см. ниже)

## 1. Клонирование и структура

```bash
cd roblox-rl-agent
```

## 2. Хост: виртуальное окружение

```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# Windows CMD:
.venv\Scripts\activate.bat

pip install -r requirements.txt
```

> **OpenCV:** в коде `import cv2`, но в pip пакет называется **`opencv-python`**.  
> Команда `pip install cv2` выдаст `No matching distribution found` — это нормально, такого пакета нет.

Если venv уже создан с ошибкой:
```bash
pip uninstall cv2 -y 2>nul
pip install -r requirements.txt
```

## 3. Настройка config.yaml

Откройте `trainer/config.yaml`:

```yaml
capture_region:
  x: 0        # левый верхний угол окна Roblox на экране
  y: 0
  width: 1280
  height: 720

observation:
  width: 228
  height: 128
  frame_stack: 4
```

Подберите `capture_region` под ваш монитор (см. калибровку).

## 4. Настройка области захвата (без ручного подбора координат)

### Способ A — рамка на рабочем столе (рекомендуется)

```bash
python host/region_overlay.py --show
```

- На экране **зелёная рамка** и затемнение вокруг.
- **Клавиши работают глобально** — можно переключиться в Roblox/VS Code и двигать рамку стрелками.
- **Стрелки** — сдвиг, **Shift+стрелки** — на 1 px, **+ / −** — размер.
- **F10** или **Ctrl+S** — сохранить в config, **Esc** — выход.

> Запускайте overlay из терминала, затем Alt+Tab в игру и двигайте рамку — фокус на игре не мешает.

### Способ B — выделить мышью

```bash
python host/region_overlay.py --pick
```

Зажмите ЛКМ и обведите окно Roblox → **Enter** сохранит координаты в config.

### Способ C — проверить скриншотом

```bash
python host/calibrate.py
```

## 5. Docker: сборка и обучение

```bash
docker compose build
```

Запуск обучения (API + PPO в одном процессе):

```bash
docker compose run --rm trainer python train.py
```

Дождитесь строки «Старт обучения…» и «Ожидаем хост».

## 6. Хост: запуск агента

**Второй терминал** (venv активирован):

```bash
python host/run_agent.py --mode train
```

Порядок важен: сначала `train.py`, затем `run_agent.py` (или одновременно — агент ждёт `/health` до 120 с).

## 7. TensorBoard

```bash
pip install tensorboard
tensorboard --logdir logs/tensorboard
```

Откройте http://localhost:6006

## 8. Inference (после обучения)

Терминал 1 — Docker:

```bash
docker compose run --rm trainer python inference.py
# или с явным путём:
docker compose run --rm trainer python inference.py --model /app/models/ppo_roblox_parkour_final
```

Терминал 2 — хост:

```bash
python host/run_agent.py --mode inference
```

---

## Что подготовить в Roblox перед первым запуском

Это **обязательный** этап — без него `reward_detector` не сможет оценивать прогресс.

### 1. Цветовые маркеры прогресса

- Проложите вдоль маршрута паркура **яркие однотонные** части (Part с `Neon` или `SmoothPlastic`).
- Рекомендуемый цвет: **насыщенный зелёный** ( реже встречается в небе/стенах ).
- Избегайте цветов, совпадающих с полом, небом или UI.
- В `config.yaml` → `reward.progress_color_hsv` настройте пороги под ваш цвет:
  - Сделайте скриншот маркера через `calibrate.py`.
  - В GIMP / Photoshop / любом пипеточном инструменте переведите RGB → HSV.
  - Задайте `h_min/h_max`, `s_min`, `v_min` с запасом ±5–10.

### 2. Чекпоинты и направление маршрута

- Маркеры должны **появляться в поле зрения** по мере прохождения (камера third-person).
- Альтернатива: один большой маршрут с непрерывной линией меток — тогда прогресс = доля зелёных пикселей в кадре.
- Для длинных уровней можно ставить более яркие «ворота» через каждые N метров.

### 3. Respawn / смерть

- Настройте **kill brick** или падение в void с телепортом на старт.
- После смерти игрок должен оказаться в **узнаваемом** состоянии (резкая смена кадра) — это триггер `death_detection`.
- Укажите в `host.respawn_wait_sec` время ожидания после смерти (по умолчанию 3 с), чтобы персонаж успел respawn до `/reset`.

### 4. Окно игры

- Режим **оконный** (не exclusive fullscreen) — проще задать `capture_region`.
- **Фиксированный размер** окна между сессиями.
- **Не сворачивайте** окно во время обучения.
- Отключите или минимизируйте overlay (Discord, FPS), если они попадают в регион захвата.

### 5. Управление

- Стандартный WASD + Space.
- Убедитесь, что при запуске `run_agent.py` фокус может получить Roblox (кликните в окно игры после старта).

### 6. UI и HUD

- Если HUD мешает — скройте лишнее в настройках игры.
- Красные «damage flash» экраны могут ложно срабатывать как смерть — см. TROUBLESHOOTING.md.

---

## Проверка API вручную

```bash
curl http://127.0.0.1:8000/health
```

Ожидается JSON со `status: ok` и `observation_shape`.

---

## Частая последовательность команд (шпаргалка)

```bash
# Терминал 1
docker compose run --rm trainer python train.py

# Терминал 2
.venv\Scripts\activate
python host/run_agent.py --mode train

# Терминал 3 (опционально)
tensorboard --logdir logs/tensorboard
```

---

## Изменение параметров без правки кода

| Параметр | Файл |
|----------|------|
| Размер кадра / frame stack | `observation.*` |
| Регион экрана | `capture_region.*` |
| HSV маркера | `reward.progress_color_hsv` |
| Порог смерти | `death_detection.*` |
| Таймаут хоста | `server.host_timeout_sec` |
| Чекпоинты каждые N шагов | `training.checkpoint_every` |

После изменения config перезапустите Docker и хост.
