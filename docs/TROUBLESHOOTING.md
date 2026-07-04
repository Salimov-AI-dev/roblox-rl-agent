# Troubleshooting

## Сервер не отвечает / Connection refused

**Симптомы:** `run_agent.py` зависает на «Ожидание trainer API».

**Решения:**
1. Запущен ли тренер?
   ```bash
   docker compose run --rm trainer python train.py
   ```
   (не только `docker compose up` с дефолтным `server.py` без PPO)
2. Порт 8000 свободен? `netstat -ano | findstr 8000`
3. `host.server_url` в config = `http://127.0.0.1:8000`

---

## HTTP 504 Gateway Timeout

**Симптомы:** «Хост не прислал observation за 30 с» или «RL-цикл не предоставил action».

**Причины и fixes:**

| Сообщение | Причина | Fix |
|-----------|---------|-----|
| Host не прислал observation | `run_agent.py` не запущен, упал, или Roblox свёрнут | Запустите хост, разверните окно игры |
| RL-цикл не предоставил action | `train.py` не запущен или упал с ошибкой | Проверьте логи Docker |
| reset timeout | Хост не отправил `/reset` после respawn | Увеличьте `respawn_wait_sec`, проверьте respawn в игре |

Увеличить таймаут: `server.host_timeout_sec` в config.yaml (например, 60).

---

## Агент «слепой» / чёрный экран в preview

1. Запустите `python host/calibrate.py` — на PNG должна быть игра.
2. **Файлы сохраняются в корень проекта** `roblox-rl-agent/calibration_screenshot.png`, не в `host/`.
3. Проверьте `capture_region` (часто ошибка в `x/y` на multi-monitor).
4. На Windows убедитесь, что масштаб дисплея 100% или пересчитайте координаты.
5. Exclusive fullscreen не захватывается предсказуемо — используйте windowed.

---

## DeprecationWarning: mss.mss is deprecated

Это **не ошибка**, а предупреждение. В проекте используется `mss.MSS()`. Обновите код или игнорируйте, если предупреждение из старой версии файлов.

---

## Скриншот calibrate.py не появляется

| Причина | Решение |
|---------|---------|
| Не нажали **Enter** после подсказки | Дождитесь строки «Разместите окно…» и нажмите Enter |
| Искали файл не там | Смотрите `roblox-rl-agent/calibration_screenshot.png` (корень проекта) |
| Путь с **кириллицей** в Windows | Исправлено через `host/image_io.py` (imencode + write_bytes) |
| `width`/`height` = 0 в config | Задайте положительные размеры в `capture_region` |
| Скрипт упал до сохранения | Запустите с `--no-wait` и смотрите текст ошибки в терминале |

```bash
python host/calibrate.py --no-wait
```

---

## reward всегда 0 или не меняется

1. **HSV-пороги** не совпадают с цветом маркера → подберите через скриншот.
2. Маркер **не попадает** в кадр observation 228×128 — проверьте `*_obs_preview.png`.
3. `progress_reward_scale` слишком мал — временно поставьте `5.0` для отладки.
4. В логах `run_agent.py` смотрите `progress=` — должно меняться при движении.

---

## Shape mismatch / 400 Bad Request

```
Shape (128, 128, 3) != expected (128, 228, 4)
```

- `frame_stack` на хосте и в Docker различается → один config.yaml.
- После смены `frame_stack` перезапустите оба процесса.

---

## pynput не нажимает клавиши

1. Кликните в окно Roblox после старта агента (фокус).
2. Запустите терминал **не от администратора**, если Roblox без admin (или наоборот — права должны совпадать).
3. Антивирус может блокировать эмуляцию ввода.

---

## Docker: медленная сборка / нет места

- Образ CPU-only PyTorch ~1–2 GB.
- `docker system prune` при нехватке места.

---

## TensorBoard пустой

1. Путь: `logs/tensorboard` (не `logs/`).
2. Обучение должно пройти хотя бы один rollout (`n_steps` в config = 2048 по умолчанию — нужно много шагов с хоста).
3. При inference TensorBoard не пишется.

---

## region_overlay: не работают клавиши / мышь

**Причина:** раньше overlay использовал tkinter — при клике в Roblox или VS Code фокус уходил, клавиши переставали работать.

**Сейчас:** ввод через **pynput** (глобальные хуки). Стрелки и F10 работают, даже если активна игра.

```bash
python host/region_overlay.py --show
# Alt+Tab в Roblox → стрелки двигают рамку → F10 сохранить → Esc выход
```

Если pynput не ловит клавиши:
- Запустите терминал **от имени администратора** (иногда нужно на Windows).
- Закройте другие программы с глобальными hotkey (AutoHotkey, Discord overlay).
- Антивирус может блокировать low-level hooks.

---

## Ложные срабатывания death detection

Детектор смерти в `reward_detector.py` использует **MSE между соседними grayscale-кадрами**. Если MSE ≥ `death_detection.frame_diff_threshold` несколько кадров подряд (`consecutive_frames`) — эпизод завершается с `death_penalty`.

### Что вызывает ложные срабатывания

| Источник | Почему похоже на смерть | Как отличить от настоящей смерти |
|----------|-------------------------|----------------------------------|
| **Резкий поворот камеры** | Большая часть пикселей меняется за 1–2 кадра | MSE высокий, но **нет** respawn: персонаж на том же месте, UI не сбрасывается. Прогресс (`progress_ratio`) не падает к нулю. |
| **Частицы / взрывы / дождь** | Локальные яркие вспышки | Кратковременный всплеск MSE, часто **1 кадр** — увеличьте `consecutive_frames` до 4–5. |
| **Damage flash (красный экран)** | Весь кадр меняет tint | Высокий MSE без телепорта. Отключите flash в игре или поднимите `frame_diff_threshold`. |
| **Переход через дверь / loading** | Полная смена сцены | Похоже на смерть, но progress может **вырасти** после стабилизации. |
| **Сворачивание окна** | Кадр резко меняется или чёрный | Нет POST или странный кадр — не путать со смертью; сервер может дать 504. |
| **Tab / Alt+Tab** | Другое окно в capture_region | MSE огромный; в calibrate видно не игру. |

### Настоящая смерть — типичные признаки

- **Teleport на spawn**: камера и окружение кардинально меняются **и** стабилизируются на старте.
- **Progress сбрасывается**: `progress_ratio` падает (меньше маркеров маршрута в кадре).
- **Respawn UI** (если есть): таймер, overlay «You died».
- MSE высокий **несколько кадров подряд** + после respawn кадр стабилен на новой позиции.

### Рекомендуемая настройка

```yaml
death_detection:
  frame_diff_threshold: 45.0   # поднимите до 60–80, если ложные срабатывания от камеры
  consecutive_frames: 4        # больше = меньше ложных, но медленнее реакция на смерть
  death_penalty: -5.0
```

### Отладка

1. Логируйте `frame_mse` и `death_streak` из `info` в `run_agent.py`.
2. Сохраняйте кадры при высоком MSE (временно добавьте `cv2.imwrite` в `reward_detector`).
3. Сравните кадры «ложная тревога» vs «реальный respawn».

### Альтернативы (расширение проекта)

- Детекция **конкретного цвета** экрана смерти (отдельная HSV-маска «красный fullscreen»).
- Комбинированное правило: MSE высокий **AND** progress упал более чем на X%.
- OCR текста «Respawn» (сложнее, не реализовано).

---

## KeyboardInterrupt / остановка

- `Ctrl+C` на хосте останавливает `run_agent.py`.
- `Ctrl+C` в Docker останавливает `train.py`; финальная модель сохраняется, если дошли до обработчика.

---

## `No matching distribution found for cv2`

Пакета **`cv2` в PyPI не существует**. OpenCV ставится так:

```bash
pip install opencv-python
# или из корня проекта:
pip install -r requirements.txt
```

В коде по-прежнему `import cv2` — это имя модуля внутри пакета `opencv-python`.

---

## Ошибки импорта на хосте

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

Запускайте из корня проекта или убедитесь, что `host/run_agent.py` вызывается как файл (Python добавит `host/` в path через локальные импорты).

---

## inference: модель не найдена

```
FileNotFoundError: Модель не найдена в models/
```

Сначала завершите обучение или укажите путь:

```bash
docker compose run --rm trainer python inference.py --model /app/models/ppo_checkpoint_5000_steps
```

Файлы SB3 имеют расширение `.zip`.
