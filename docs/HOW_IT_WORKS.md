# Как это работает

## Reinforcement Learning в двух словах

Агент в каждый момент времени:
1. **Наблюдает** состояние среды (`observation`) — у нас это стек кадров экрана.
2. **Выбирает действие** (`action`) — одна из 5 клавиш.
3. **Получает награду** (`reward`) — число от детектора на хосте.
4. **Переходит** в новое состояние — следующий кадр после действия.

Цель обучения — максимизировать **сумму наград** за эпизод (прохождение уровня).

## Observation, action, reward в этом проекте

| Понятие | Реализация |
|---------|------------|
| **Observation** | 4 последних grayscale-кадра **228×128** (16:9), склеенных по каналам → shape `(128, 228, 4)` |
| **Action** | `Discrete(5)`: W, S, A, D, Space |
| **Reward** | Сумма: прогресс по цветовой метке, штрафы за стагнацию/шаг, бонус за финиш, штраф за смерть |
| **Done** | `terminated` (смерть/финиш) или `truncated` (стагнация N кадров) |

Связь:
```
obs ──► policy network ──► action ──► Roblox ──► new obs
                                      │
                               reward_detector ──► reward
```

## Policy network (политика)

**Policy** — нейросеть, которая по observation выдаёт вероятности действий.

В Stable-Baselines3 используется **`CnnPolicy`**:
- Вход: изображение (stack кадров как каналы).
- Свёрточные слои (CNN) извлекают признаки «где платформа», «куда обрыв».
- Полносвязный слой → 5 logits → softmax → выбор действия.

При **inference** берётся действие с максимальной вероятностью (`deterministic=True`).

При **обучении** добавляется исследование (stochastic policy) — иногда случайные действия, чтобы находить новые стратегии.

## PPO «на пальцах»

**PPO (Proximal Policy Optimization)** — алгоритм, который улучшает policy без резких скачков весов.

Упрощённый цикл:
1. Собрать траекторию: `(obs, action, reward, ...)` на нескольких шагах.
2. Оценить, какие действия были «лучше среднего» (advantage).
3. Обновить CNN так, чтобы хорошие действия стали чуть вероятнее.
4. **Clipping** в PPO не даёт менять policy слишком сильно за один update → стабильность.

Гиперпараметры — в `trainer/config.yaml` → секция `training`.

## Формат изображения для CnnPolicy (важно)

Stable-Baselines3 `CnnPolicy` ожидает:

| Параметр | Значение в проекте |
|----------|-------------------|
| Порядок осей | **Channel-last**: `(height, width, channels)` |
| dtype | `uint8`, диапазон 0–255 |
| Каналы | `channels = frame_stack` при grayscale (4 кадра → 4 канала) |
| Нормализация | SB3 **сам** делит на 255.0 внутри политики |

**Не** используйте channel-first `(C, H, W)` для Box observation в SB3 — это формат PyTorch батчей, но Gymnasium + SB3 для CnnPolicy настроены на **channels last**.

Путь данных:
```
mss BGR → resize 228×128 (16:9) → grayscale (H,W)
       → stack 4 кадра → (128,228,4) uint8 channel-last
       → HTTP base64 → rl_env._ensure_obs_format()
       → PPO CnnPolicy
```

Если меняете `width`, `height` или `frame_stack` — меняйте **только** `config.yaml`. `rl_env.build_observation_space()` и `screen_capture.py` читают те же ключи.

Проверка shape:
```bash
curl http://127.0.0.1:8000/health
# "observation_shape": [128, 228, 4]
```

## Frame stacking — зачем

Один кадр не содержит **скорости** и **направления движения**. Стек из 4 кадров даёт CNN implicit optical flow: «персонаж смещался влево», «камера повернулась».

Аналог: classic DQN для Atari использует 4 последних кадра.

## Что происходит на inference

1. `inference.py` загружает `models/ppo_roblox_parkour_final.zip`.
2. Поднимается API; `POST /step` вызывает `model.predict(obs)`.
3. Хост выполняет action — **градиенты не считаются**, веса не меняются.
4. TensorBoard и чекпоинты не пишутся.

## Эпизод от начала до конца

1. Хост: respawn в Roblox → `POST /reset` с первым кадром.
2. Сервер: PPO/inference → `action`.
3. Хост: клавиша → новый кадр → `reward_detector` → `POST /step`.
4. Повтор до `terminated` или `truncated`.
5. Хост ждёт respawn → снова `POST /reset`.
6. SB3 при `terminated` внутри `learn()` вызывает `env.reset()` — bridge ждёт новый `/reset` от хоста.

## TensorBoard — что смотреть

| Метрика | Смысл |
|---------|--------|
| `rollout/ep_rew_mean` | Средняя награда за эпизод (↑ лучше) |
| `rollout/ep_len_mean` | Длина эпизода в шагах |
| `train/policy_loss` | Loss политики |
| `train/value_loss` | Loss value-функции (оценка «насколько хорошо состояние») |
| `train/entropy_loss` | Энтропия (исследование) |

## Ограничения подхода

- **Задержка**: скриншот → HTTP → клавиша → игра — главный bottleneck (не CPU/GPU).
- **Sim-to-real**: награда по цвету чувствительна к освещению и текстурам.
- **Один дискретный action за шаг** — нельзя одновременно W+D без расширения action space.
