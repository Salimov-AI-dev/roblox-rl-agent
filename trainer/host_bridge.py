"""
host_bridge.py — потокобезопасный мост между HTTP-сервером и Gymnasium-средой.

ЗАЧЕМ этот модуль:
  Хост (run_agent.py) общается с сервером по HTTP, а Stable-Baselines3 обучает
  политику через синхронные вызовы env.reset() / env.step(). Нужен общий
  «клей», который связывает асинхронные HTTP-запросы с блокирующим RL-циклом.

Схема синхронизации:
  1. SB3 вызывает env.reset() → bridge ждёт POST /reset от хоста (Event + timeout).
  2. SB3 вызывает env.step(action) → bridge сохраняет action и ждёт POST /step от хоста.
  3. HTTP-обработчик получает кадр от хоста, кладёт в очередь, будит env.
  4. HTTP-обработчик ждёт, пока SB3 положит action (Event + timeout), и отдаёт хосту.

Если хост завис или окно Roblox свернулось — по истечении host_timeout_sec
выбрасывается HostTimeoutError с понятным текстом, а не вечная блокировка.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Any, Dict, Optional, Tuple

import numpy as np


class HostTimeoutError(TimeoutError):
    """Хост не прислал данные в отведённое время."""

    def __init__(self, message: str, endpoint: str = ""):
        self.endpoint = endpoint
        super().__init__(message)


@dataclass
class StepPayload:
    """Данные одного шага, пришедшие от хоста."""

    observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any]


class HostBridge:
    """
    Потокобезопасный мост: один экземпляр на процесс тренера.

    Используются:
      - threading.Lock — защита полей action / флагов режима;
      - threading.Event — сигнал «данные от хоста готовы» / «action готов»;
      - queue.Queue — передача obs и step-payload между потоками HTTP и RL.
    """

    def __init__(self, timeout_sec: float = 30.0) -> None:
        self.timeout_sec = timeout_sec
        self._lock = threading.Lock()

        # --- Сброс эпизода (reset) ---
        self._reset_obs_queue: Queue[np.ndarray] = Queue(maxsize=1)
        self._reset_obs_ready = threading.Event()
        self._reset_requested = threading.Event()

        # --- Шаг (step) ---
        self._step_queue: Queue[StepPayload] = Queue(maxsize=1)
        self._step_obs_ready = threading.Event()

        # Action от SB3 → HTTP-ответ хосту
        self._pending_action: Optional[int] = None
        self._action_ready = threading.Event()

        # Режим inference: action вычисляет predict_callback, а не SB3 step
        self._inference_mode = False
        self._predict_callback = None

    # ------------------------------------------------------------------ config

    def set_inference_mode(self, predict_callback) -> None:
        """
        В режиме inference SB3 не крутит learn(); action считает callback(obs).
        predict_callback: callable(obs: np.ndarray) -> int
        """
        with self._lock:
            self._inference_mode = True
            self._predict_callback = predict_callback

    def clear_inference_mode(self) -> None:
        with self._lock:
            self._inference_mode = False
            self._predict_callback = None

    # ------------------------------------------------------------------ RL side

    def wait_for_reset_observation(self) -> np.ndarray:
        """
        Вызывается из rl_env.reset().
        Сигнализирует хосту, что нужен новый кадр, и блокируется до POST /reset.
        """
        self._reset_requested.set()
        if not self._reset_obs_ready.wait(timeout=self.timeout_sec):
            raise HostTimeoutError(
                f"Хост не прислал observation для reset за {self.timeout_sec} с. "
                "Проверьте: run_agent.py запущен, окно Roblox видимо, server_url верный.",
                endpoint="reset",
            )
        self._reset_obs_ready.clear()
        try:
            return self._reset_obs_queue.get_nowait()
        except Empty as exc:
            raise HostTimeoutError("Очередь reset пуста после сигнала.", endpoint="reset") from exc

    def provide_action_and_wait_step(self, action: int) -> StepPayload:
        """
        Вызывается из rl_env.step(action).
        Отдаёт action HTTP-обработчику и ждёт следующий кадр от хоста.
        """
        with self._lock:
            self._pending_action = action
        self._action_ready.set()

        if not self._step_obs_ready.wait(timeout=self.timeout_sec):
            raise HostTimeoutError(
                f"Хост не прислал observation для step за {self.timeout_sec} с. "
                "Возможные причины: окно Roblox свёрнуто, run_agent.py завис, "
                "или игра не отвечает.",
                endpoint="step",
            )
        self._step_obs_ready.clear()
        try:
            return self._step_queue.get_nowait()
        except Empty as exc:
            raise HostTimeoutError("Очередь step пуста после сигнала.", endpoint="step") from exc

    def clear_action_event(self) -> None:
        """Сброс Event после чтения action HTTP-потоком."""
        self._action_ready.clear()

    # ------------------------------------------------------------------ HTTP side

    def deliver_reset_observation(self, observation: np.ndarray) -> int:
        """
        POST /reset: хост прислал первый кадр эпизода.
        Разблокирует env.reset(); затем ждёт action от SB3 (или inference).
        """
        self._reset_obs_queue.put(observation)
        self._reset_obs_ready.set()
        return self._wait_for_action("reset")

    def deliver_step(
        self,
        observation: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Dict[str, Any],
    ) -> int:
        """
        POST /step: хост прислал результат предыдущего действия.
        Разблокирует env.step(); затем ждёт следующий action.
        """
        payload = StepPayload(
            observation=observation,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
        self._step_queue.put(payload)
        self._step_obs_ready.set()

        # После terminated/truncated SB3 вызовет reset(), а не step(action).
        # HTTP-ответ на финальный /step не должен блокироваться ожиданием action.
        if terminated or truncated:
            with self._lock:
                self._pending_action = None
            self.clear_action_event()
            return 0

        return self._wait_for_action("step")

    def _wait_for_action(self, endpoint: str) -> int:
        """
        HTTP-поток блокируется, пока SB3 не вызовет step() и не положит action,
        либо (inference) пока predict_callback не вернёт action.
        """
        with self._lock:
            if self._inference_mode and self._predict_callback is not None:
                # В inference action уже известен из последнего obs в deliver_* —
                # но хост шлёт obs ДО action; для inference predict делаем на obs
                # из очереди после deliver. Здесь ждём явный action от callback
                # через тот же механизм _action_ready для единообразия.
                pass

        if not self._action_ready.wait(timeout=self.timeout_sec):
            raise HostTimeoutError(
                f"RL-цикл не предоставил action за {self.timeout_sec} с ({endpoint}). "
                "Убедитесь, что train.py или inference.py запущены и не упали.",
                endpoint=endpoint,
            )

        with self._lock:
            action = self._pending_action
            self._pending_action = None
        self.clear_action_event()

        if action is None:
            raise HostTimeoutError(f"Action is None после ожидания ({endpoint}).", endpoint=endpoint)
        return int(action)

    def set_action_from_inference(self, observation: np.ndarray) -> int:
        """
        Для inference: сразу считаем action по obs без ожидания SB3 step.
        Вызывается из HTTP handler после получения кадра.
        """
        with self._lock:
            if self._predict_callback is None:
                raise RuntimeError("Inference callback не установлен.")
            action = int(self._predict_callback(observation))
            self._pending_action = action
        self._action_ready.set()
        return action


# Глобальный синглтон — один мост на процесс uvicorn + train
_bridge: Optional[HostBridge] = None
_bridge_lock = threading.Lock()


def get_bridge(timeout_sec: float = 30.0) -> HostBridge:
    """Ленивая инициализация моста (читаем timeout из config при первом вызове)."""
    global _bridge
    with _bridge_lock:
        if _bridge is None:
            _bridge = HostBridge(timeout_sec=timeout_sec)
        return _bridge


def reset_bridge(timeout_sec: float = 30.0) -> HostBridge:
    """Пересоздать мост (для тестов или смены timeout)."""
    global _bridge
    with _bridge_lock:
        _bridge = HostBridge(timeout_sec=timeout_sec)
        return _bridge
