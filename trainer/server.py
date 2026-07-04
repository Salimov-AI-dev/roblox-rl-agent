"""
server.py — HTTP API тренера (FastAPI), работает в Docker.

ЗАЧЕМ:
  Хост (run_agent.py) не может импортировать PyTorch/SB3 напрямую в одном процессе
  с захватом экрана — разделение по Docker. API принимает кадры и награды,
  возвращает номер действия через HostBridge.

Эндпоинты:
  GET  /health   — проверка, что сервер жив
  POST /reset    — начало эпизода: {observation: base64 PNG или массив}
  POST /step     — шаг: {observation, reward, terminated, truncated, info}

Observation передаётся как base64-encoded raw uint8 массива shape (H,W,C)
или JSON list (медленнее, но проще отладить).
"""

from __future__ import annotations

import base64
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from host_bridge import HostTimeoutError, reset_bridge
from rl_env import build_observation_space, load_config

# ---------------------------------------------------------------------------
# Загрузка конфига при старте
# ---------------------------------------------------------------------------
CONFIG = load_config()
TIMEOUT = float(CONFIG["server"].get("host_timeout_sec", 30))
BRIDGE = reset_bridge(timeout_sec=TIMEOUT)

app = FastAPI(
    title="Roblox RL Trainer API",
    description="Мост между хостовым агентом и PPO-тренером",
    version="1.0.0",
)

OBS_SHAPE = build_observation_space(CONFIG).shape  # (H, W, C)


# ---------------------------------------------------------------------------
# Модели запросов
# ---------------------------------------------------------------------------
class ObservationPayload(BaseModel):
    """
    observation_b64 — base64 от bytes numpy array (H,W,C) uint8, C-order.
    Альтернатива: observation_flat + shape для JSON без base64.
    """

    observation_b64: Optional[str] = None
    observation_flat: Optional[List[int]] = None
    shape: Optional[List[int]] = Field(default=None, description="[H, W, C]")


class ResetRequest(ObservationPayload):
    pass


class StepRequest(ObservationPayload):
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    info: Dict[str, Any] = Field(default_factory=dict)


class ActionResponse(BaseModel):
    action: int
    message: str = "ok"


# ---------------------------------------------------------------------------
# Декодирование observation
# ---------------------------------------------------------------------------
def decode_observation(payload: ObservationPayload) -> np.ndarray:
    """
    Преобразуем HTTP-тело в numpy (H, W, C) uint8 channel-last.
    """
    if payload.observation_b64:
        raw = base64.b64decode(payload.observation_b64)
        obs = np.frombuffer(raw, dtype=np.uint8)
        shape = tuple(payload.shape) if payload.shape else OBS_SHAPE
        obs = obs.reshape(shape)
    elif payload.observation_flat is not None:
        shape = tuple(payload.shape) if payload.shape else OBS_SHAPE
        obs = np.array(payload.observation_flat, dtype=np.uint8).reshape(shape)
    else:
        raise HTTPException(status_code=400, detail="Нужно observation_b64 или observation_flat")

    if obs.shape != OBS_SHAPE:
        raise HTTPException(
            status_code=400,
            detail=f"Shape {obs.shape} != ожидаемый {OBS_SHAPE}. Проверьте config.yaml.",
        )
    return obs


# ---------------------------------------------------------------------------
# Inference mode: глобальная модель (загружается inference.py)
# ---------------------------------------------------------------------------
_inference_model = None
_inference_lock = threading.Lock()


def register_inference_model(model) -> None:
    """Вызывается из inference.py после загрузки .zip чекпоинта."""
    global _inference_model
    with _inference_lock:
        _inference_model = model


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "observation_shape": list(OBS_SHAPE),
        "mode": os.environ.get("TRAINER_MODE", "train"),
    }


def _predict_action(obs: np.ndarray) -> int:
    """Inference: action напрямую из модели, без ожидания SB3 learn()-цикла."""
    with _inference_lock:
        if _inference_model is None:
            raise RuntimeError("Inference-модель не загружена.")
        action, _ = _inference_model.predict(obs, deterministic=True)
    return int(action)


@app.post("/reset", response_model=ActionResponse)
def reset_episode(req: ResetRequest) -> ActionResponse:
    """
    Хост начинает новый эпизод: присылает первый кадр после respawn.

    Режим train: разблокирует env.reset(), ждёт action от PPO step().
    Режим inference: сразу model.predict(obs) — SB3 learn() не запущен.
    """
    try:
        obs = decode_observation(req)
        if _inference_model is not None:
            return ActionResponse(action=_predict_action(obs))
        action = BRIDGE.deliver_reset_observation(obs)
        return ActionResponse(action=action)
    except HostTimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/step", response_model=ActionResponse)
def step_episode(req: StepRequest) -> ActionResponse:
    """
    Хост присылает результат шага: новый кадр + reward + флаги конца эпизода.
    """
    try:
        obs = decode_observation(req)
        if _inference_model is not None:
            return ActionResponse(action=_predict_action(obs))
        action = BRIDGE.deliver_step(
            observation=obs,
            reward=req.reward,
            terminated=req.terminated,
            truncated=req.truncated,
            info=req.info,
        )
        return ActionResponse(action=action)
    except HostTimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


def main() -> None:
    host = CONFIG["server"]["host"]
    port = int(CONFIG["server"]["port"])
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
