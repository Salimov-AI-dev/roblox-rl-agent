"""
region_overlay.py — визуальная подсветка области захвата на рабочем столе.

ЗАЧЕМ:
  Вручную подбирать x/y/width/height в config.yaml неудобно. Этот инструмент
  рисует на экране прямоугольник «сюда поставь окно Roblox».

ВАЖНО про фокус окон:
  Раньше клавиши/мышь шли через tkinter — при клике в Roblox или VS Code
  overlay терял фокус и ничего не работало. Теперь ввод через pynput
  (глобальные хуки ОС) — стрелки работают даже когда активна игра.

Режимы:
  --show   Рамка из config + затемнение вокруг. Стрелки / +/- / F10 / Esc.
  --pick   Полупрозрачный экран + выделение мышью (глобальный захват мыши).

Примеры:
  python host/region_overlay.py --show
  python host/region_overlay.py --pick
"""

from __future__ import annotations

import argparse
import re
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import mss
import yaml
from pynput import keyboard, mouse

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"


@dataclass
class Region:
    x: int
    y: int
    width: int
    height: int

    def clamp_to_screen(self, screen: Dict[str, int]) -> "Region":
        sx, sy = screen["left"], screen["top"]
        sw, sh = screen["width"], screen["height"]
        w = max(100, min(self.width, sw))
        h = max(100, min(self.height, sh))
        x = max(sx, min(self.x, sx + sw - w))
        y = max(sy, min(self.y, sy + sh - h))
        return Region(x, y, w, h)


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_region_from_config(path: Path) -> Region:
    cfg = load_config(path)
    r = cfg["capture_region"]
    return Region(int(r["x"]), int(r["y"]), int(r["width"]), int(r["height"]))


def save_region_to_config(path: Path, region: Region) -> None:
    text = path.read_text(encoding="utf-8")
    replacements = {"x": region.x, "y": region.y, "width": region.width, "height": region.height}
    lines = text.splitlines()
    in_capture = False
    new_lines: List[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("capture_region:"):
            in_capture = True
            new_lines.append(line)
            continue
        if in_capture:
            if line and not line.startswith(" ") and not line.startswith("#"):
                in_capture = False
            elif line.startswith("  ") and not line.startswith("   "):
                for key, val in replacements.items():
                    if re.match(rf"^\s*{key}:\s*", line):
                        comment = ""
                        if "#" in line:
                            comment = "  #" + line.split("#", 1)[1].strip()
                        indent = line[: len(line) - len(line.lstrip())]
                        new_lines.append(f"{indent}{key}: {val}{comment}")
                        break
                else:
                    new_lines.append(line)
                continue
        new_lines.append(line)

    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def get_virtual_screen() -> Dict[str, int]:
    with mss.MSS() as sct:
        return dict(sct.monitors[0])


def _schedule(root: tk.Tk, fn: Callable[[], None]) -> None:
    """Безопасный вызов tkinter из потока pynput."""
    try:
        root.after(0, fn)
    except tk.TclError:
        pass


class OverlayWindow:
    """Затемнение вокруг «дырки» + зелёная рамка + подсказка."""

    DIM_ALPHA = 0.42
    BORDER_COLOR = "#00FF66"
    BORDER_WIDTH = 3

    def __init__(self, screen: Dict[str, int], region: Region, hint: str) -> None:
        self.screen = screen
        self.region = region
        self.hint = hint
        self._windows: List[tk.Toplevel] = []
        self._root = tk.Tk()
        self._root.withdraw()
        self._running = True
        self._keep_top_job: Optional[str] = None

    def _place_dim(self, x: int, y: int, w: int, h: int) -> None:
        if w <= 0 or h <= 0:
            return
        win = tk.Toplevel(self._root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-alpha", self.DIM_ALPHA)
        win.configure(bg="black")
        win.geometry(f"{w}x{h}+{x}+{y}")
        self._windows.append(win)

    def _place_border_line(self, x: int, y: int, w: int, h: int) -> None:
        if w <= 0 or h <= 0:
            return
        win = tk.Toplevel(self._root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=self.BORDER_COLOR)
        win.geometry(f"{w}x{h}+{x}+{y}")
        self._windows.append(win)

    def _place_hint(self, text: str) -> None:
        win = tk.Toplevel(self._root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.92)
        win.configure(bg="#1a1a2e")
        label = tk.Label(
            win,
            text=text,
            fg="#00FF66",
            bg="#1a1a2e",
            font=("Segoe UI", 11),
            padx=16,
            pady=10,
            justify="left",
        )
        label.pack()
        win.update_idletasks()
        ww = win.winfo_width()
        x = self.screen["left"] + (self.screen["width"] - ww) // 2
        y = self.screen["top"] + 12
        win.geometry(f"+{x}+{y}")
        self._windows.append(win)

    def redraw(self) -> None:
        for w in self._windows:
            w.destroy()
        self._windows.clear()

        r = self.region
        s = self.screen
        sl, st, sw, sh = s["left"], s["top"], s["width"], s["height"]

        self._place_dim(sl, st, sw, r.y - st)
        self._place_dim(sl, r.y + r.height, sw, st + sh - (r.y + r.height))
        self._place_dim(sl, r.y, r.x - sl, r.height)
        self._place_dim(r.x + r.width, r.y, sl + sw - (r.x + r.width), r.height)

        bw = self.BORDER_WIDTH
        self._place_border_line(r.x, r.y, r.width, bw)
        self._place_border_line(r.x, r.y + r.height - bw, r.width, bw)
        self._place_border_line(r.x, r.y, bw, r.height)
        self._place_border_line(r.x + r.width - bw, r.y, bw, r.height)
        self._place_hint(self.hint)
        self._raise_all()

    def _raise_all(self) -> None:
        for w in self._windows:
            try:
                w.lift()
                w.attributes("-topmost", True)
            except tk.TclError:
                pass

    def _keep_on_top_loop(self) -> None:
        if not self._running:
            return
        self._raise_all()
        self._keep_top_job = self._root.after(400, self._keep_on_top_loop)

    def stop(self) -> None:
        self._running = False
        if self._keep_top_job:
            try:
                self._root.after_cancel(self._keep_top_job)
            except tk.TclError:
                pass

    def run_until_quit(self) -> None:
        self.redraw()
        self._keep_on_top_loop()
        self._root.mainloop()
        self.stop()
        self._root.destroy()


class GlobalInput:
    """Глобальные клавиши и мышь через pynput (не зависят от фокуса окна)."""

    def __init__(self) -> None:
        self.shift = False
        self._kb: Optional[keyboard.Listener] = None
        self._mouse: Optional[mouse.Listener] = None

    def start_keyboard(self, on_key: Callable[[keyboard.Key, keyboard.KeyCode | None], None]) -> None:
        def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
                self.shift = True
            on_key(key, None)

        def on_release(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
                self.shift = False

        self._kb = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._kb.start()

    def start_mouse(
        self,
        on_click: Callable[[int, int, mouse.Button, bool], None],
        on_move: Callable[[int, int], None],
    ) -> None:
        def click(x: int, y: int, button: mouse.Button, pressed: bool) -> None:
            on_click(x, y, button, pressed)

        def move(x: int, y: int) -> None:
            on_move(x, y)

        self._mouse = mouse.Listener(on_click=click, on_move=move)
        self._mouse.start()

    def stop(self) -> None:
        if self._kb:
            self._kb.stop()
        if self._mouse:
            self._mouse.stop()


def run_show_mode(
    config_path: Path,
    initial: Region,
    save_on_exit: bool,
    maintain_16_9: bool = False,
) -> None:
    screen = get_virtual_screen()
    region = initial.clamp_to_screen(screen)
    maintain_16_9 = maintain_16_9 or (initial.width * 9 == initial.height * 16)
    mods = {"shift": False, "ctrl": False}

    hint = (
        "Поставьте окно Roblox внутрь зелёной рамки.\n"
        "Клавиши работают глобально (даже когда активна игра):\n"
        "←↑↓→ сдвиг | Shift+стрелки — 1px | +/- размер | F10 или Ctrl+S — сохранить | Esc — выход"
    )
    overlay = OverlayWindow(screen, region, hint)
    stop_event = threading.Event()

    def move(dx: int = 0, dy: int = 0, dw: int = 0, dh: int = 0) -> None:
        nonlocal region
        new_w = region.width + dw
        new_h = region.height + dh
        if maintain_16_9 and dw != 0:
            new_h = round(new_w * 9 / 16)
        region = Region(region.x + dx, region.y + dy, new_w, new_h).clamp_to_screen(screen)
        overlay.region = region
        overlay.redraw()
        print(
            f"  capture_region: x={region.x}, y={region.y}, "
            f"width={region.width}, height={region.height}"
        )

    def save() -> None:
        save_region_to_config(config_path, region)
        print(f"Сохранено в {config_path}")

    def quit_app() -> None:
        if save_on_exit:
            save()
        stop_event.set()
        overlay.stop()
        _schedule(overlay._root, overlay._root.quit)

    def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if stop_event.is_set():
            return
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            mods["shift"] = True
            return
        if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
            mods["ctrl"] = True
            return

        step = 1 if mods["shift"] else 10

        if key == keyboard.Key.esc:
            _schedule(overlay._root, quit_app)
            return
        if key == keyboard.Key.f10:
            _schedule(overlay._root, save)
            return
        if isinstance(key, keyboard.KeyCode) and key.char and key.char.lower() == "s" and mods["ctrl"]:
            _schedule(overlay._root, save)
            return
        if key == keyboard.Key.left:
            _schedule(overlay._root, lambda: move(dx=-step))
        elif key == keyboard.Key.right:
            _schedule(overlay._root, lambda: move(dx=step))
        elif key == keyboard.Key.up:
            _schedule(overlay._root, lambda: move(dy=-step))
        elif key == keyboard.Key.down:
            _schedule(overlay._root, lambda: move(dy=step))
        elif isinstance(key, keyboard.KeyCode) and key.char:
            c = key.char
            if c in ("+", "="):
                _schedule(overlay._root, lambda: move(dw=step * 4))
            elif c in ("-", "_"):
                _schedule(overlay._root, lambda: move(dw=-step * 4))

    def on_release(key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            mods["shift"] = False
        elif key in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
            mods["ctrl"] = False

    print("=" * 60)
    print("Режим --show: зелёная рамка на рабочем столе")
    print("Клавиши работают глобально — можно переключиться в Roblox и двигать рамку.")
    print(f"Экран: {screen['width']}x{screen['height']}")
    print("=" * 60)

    kb = keyboard.Listener(on_press=on_press, on_release=on_release)
    kb.start()

    try:
        overlay.run_until_quit()
    finally:
        kb.stop()


def run_pick_mode(config_path: Path) -> None:
    """
    Полупрозрачный fullscreen + глобальная мышь pynput.
    Выделение работает даже если курсор над другим окном.
    """
    screen = get_virtual_screen()
    sl, st, sw, sh = screen["left"], screen["top"], screen["width"], screen["height"]

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.28)
    root.configure(bg="black")
    root.geometry(f"{sw}x{sh}+{sl}+{st}")

    canvas = tk.Canvas(root, width=sw, height=sh, bg="black", highlightthickness=0, cursor="crosshair")
    canvas.pack()

    hint = tk.Label(
        root,
        text=(
            "Тяните ЛКМ по экрану (мышь работает глобально). "
            "Enter или F10 — сохранить | Esc — отмена"
        ),
        fg="#00FF66",
        bg="#1a1a2e",
        font=("Segoe UI", 11),
        padx=12,
        pady=8,
    )
    hint.place(relx=0.5, y=16, anchor="n")

    start: Optional[Tuple[int, int]] = None
    rect_id: Optional[int] = None
    dragging = False
    final_region: Optional[Region] = None
    stop_flag = {"done": False}

    def screen_to_canvas(x: int, y: int) -> Tuple[int, int]:
        return x - sl, y - st

    def update_rect(x1: int, y1: int, x2: int, y2: int) -> None:
        nonlocal rect_id
        cx1, cy1 = screen_to_canvas(x1, y1)
        cx2, cy2 = screen_to_canvas(x2, y2)
        if rect_id is None:
            rect_id = canvas.create_rectangle(cx1, cy1, cx2, cy2, outline="#00FF66", width=3)
        else:
            canvas.coords(rect_id, cx1, cy1, cx2, cy2)

    def on_mouse_click(x: int, y: int, button: mouse.Button, pressed: bool) -> None:
        nonlocal start, dragging, final_region, rect_id
        if stop_flag["done"] or button != mouse.Button.left:
            return
        if pressed:
            start = (x, y)
            dragging = True
            sx, sy = x, y

            def begin() -> None:
                nonlocal rect_id
                if rect_id is not None:
                    canvas.delete(rect_id)
                    rect_id = None
                update_rect(sx, sy, sx, sy)

            _schedule(root, begin)
        elif start and dragging:
            dragging = False
            sx, sy = start
            ex, ey = x, y
            left = min(sx, ex)
            top = min(sy, ey)
            w = abs(ex - sx)
            h = abs(ey - sy)
            if w < 50 or h < 50:
                print("Слишком маленькая область — выделите больше.")
                start = None
                return
            final_region = Region(left, top, w, h)
            print(f"Выделено: x={left}, y={top}, width={w}, height={h}  (Enter/F10 — сохранить)")
            _schedule(root, lambda: update_rect(sx, sy, ex, ey))

    def on_mouse_move(x: int, y: int) -> None:
        if stop_flag["done"] or not dragging or start is None:
            return
        sx, sy = start
        ex, ey = x, y
        _schedule(root, lambda: update_rect(sx, sy, ex, ey))

    def save_and_quit() -> None:
        if final_region is None:
            print("Сначала выделите область мышью (ЛКМ + тянуть).")
            return
        save_region_to_config(config_path, final_region)
        print(f"Сохранено в {config_path}")
        stop_flag["done"] = True
        root.quit()

    def cancel() -> None:
        stop_flag["done"] = True
        root.quit()

    def on_key(key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key == keyboard.Key.esc:
            _schedule(root, cancel)
        elif key in (keyboard.Key.enter, keyboard.Key.f10):
            _schedule(root, save_and_quit)

    def keep_top() -> None:
        if stop_flag["done"]:
            return
        try:
            root.lift()
            root.attributes("-topmost", True)
        except tk.TclError:
            pass
        root.after(400, keep_top)

    print("=" * 60)
    print("Режим --pick: выделите область мышью")
    print("Не обязательно держать фокус на overlay — pynput ловит мышь глобально.")
    print("=" * 60)

    kb = keyboard.Listener(on_press=on_key)
    kb.start()
    ms = mouse.Listener(on_click=on_mouse_click, on_move=on_mouse_move)
    ms.start()
    keep_top()

    try:
        root.mainloop()
    finally:
        kb.stop()
        ms.stop()
        root.destroy()


def apply_aspect_16_9(region: Region) -> Region:
    h = round(region.width * 9 / 16)
    return Region(region.x, region.y, region.width, h)


def main() -> None:
    parser = argparse.ArgumentParser(description="Визуальная рамка области захвата для окна Roblox")
    parser.add_argument("--show", action="store_true", help="Показать рамку из config")
    parser.add_argument("--pick", action="store_true", help="Выделить область мышью")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--16x9", dest="aspect_16_9", action="store_true")
    parser.add_argument("--save-on-exit", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not args.show and not args.pick:
        args.show = True
    if args.pick and args.show:
        print("Укажите только --show или --pick", file=sys.stderr)
        sys.exit(1)

    if args.pick:
        run_pick_mode(config_path)
        return

    try:
        region = load_region_from_config(config_path)
    except Exception:
        region = Region(0, 0, 1280, 720)

    if args.width is not None:
        region.width = args.width
    if args.height is not None:
        region.height = args.height
    if args.aspect_16_9:
        region = apply_aspect_16_9(region)

    run_show_mode(config_path, region, args.save_on_exit, maintain_16_9=args.aspect_16_9)


if __name__ == "__main__":
    main()
