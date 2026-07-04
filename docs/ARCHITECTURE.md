# Архитектура roblox-rl-agent

## Принцип разделения хост / Docker

| Компонент | Где работает | Почему |
|-----------|--------------|--------|
| Захват экрана (`screen_capture.py`) | **Хост** | Docker не видит окна GUI хоста |
| Эмуляция клавиатуры (`input_emulator.py`) | **Хост** | Нужны реальные OS key events |
| Детектор награды (`reward_detector.py`) | **Хост** | Анализирует пиксели с монитора |
| PPO, нейросеть, TensorBoard | **Docker** | Изолированная среда обучения, CPU-only |
| HTTP API (`server.py`) | **Docker** | Мост между хостом и RL-циклом |

Контейнер **не** пытается захватывать экран и **не** эмулирует ввод — это сознательное ограничение для надёжности на Windows.

## Диаграмма потока данных

```mermaid
sequenceDiagram
    participant R as Roblox
    participant H as run_agent.py (хост)
    participant API as server.py (Docker)
    participant B as HostBridge
    participant E as rl_env.py
    participant P as PPO (train.py)

    Note over P: model.learn() в главном потоке
    Note over API: uvicorn в фоновом потоке

    P->>E: reset()
    E->>B: wait_for_reset_observation()
    H->>API: POST /reset {observation}
    API->>B: deliver_reset_observation()
    B-->>E: obs
    E-->>P: obs
    P->>P: predict(action)
    P->>E: step(action)
    E->>B: provide_action_and_wait_step()
    B-->>API: action ready
    API-->>H: {action}
    H->>R: нажать клавишу
    H->>H: capture + reward_detector
    H->>API: POST /step {obs, reward, done}
    API->>B: deliver_step()
    B-->>E: StepPayload
    E-->>P: obs, reward, done
```

## Синхронизация: Event + Queue + таймаут

Файл `trainer/host_bridge.py` решает задачу «HTTP асинхронный, SB3 синхронный»:

1. **`threading.Event`** — сигнал «данные от хоста готовы» / «action от SB3 готов».
2. **`queue.Queue(maxsize=1)`** — передача `observation` и `StepPayload` между потоками.
3. **`threading.Lock`** — защита поля `_pending_action`.
4. **Таймаут** (`host_timeout_sec` в config, по умолчанию 30 с) — при отсутствии данных выбрасывается `HostTimeoutError`, HTTP возвращает **504**.

Это предотвращает вечное зависание, если:
- хостовый скрипт упал;
- окно Roblox свернуто и кадры не меняются (косвенно — нет POST);
- `train.py` не запущен, а хост уже шлёт запросы.

## Режимы работы

### Обучение (`train.py` + `run_agent.py --mode train`)

- SB3 вызывает `env.reset()` / `env.step(action)`.
- Bridge блокирует env до POST от хоста.
- PPO обновляет веса, пишет TensorBoard, сохраняет чекпоинты.

### Inference (`inference.py` + `run_agent.py --mode inference`)

- SB3 `learn()` **не** запущен.
- `POST /reset` и `POST /step` сразу вызывают `model.predict(obs)`.
- Bridge для env не используется — меньше задержек и проще отладка.

## Сеть и порты

- Docker пробрасывает `8000:8000`.
- Хост обращается к `http://127.0.0.1:8000` (`host.server_url` в config).
- Observation передаётся как base64 от raw uint8 массива shape `(H, W, C)`.

## Volumes

| Volume | Назначение |
|--------|------------|
| `./models` | Чекпоинты `.zip` (SB3) |
| `./logs` | TensorBoard |
| `./trainer/config.yaml` | Конфиг read-only в контейнере |

## Масштабирование (не реализовано)

Текущая архитектура — **один хост, один агент, один контейнер**. Для параллельных env потребовались бы несколько окон Roblox и бatching на сервере.
