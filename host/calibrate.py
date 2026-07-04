"""
calibrate.py — проверка региона захвата экрана ДО обучения.

ЗАЧЕМ:
  Неверные x/y/width/height в config.yaml — главная причина «агент ничего не видит».
  Скрипт делает один скриншот области capture_region и сохраняет PNG.

Использование:
  python host/calibrate.py
  python host/region_overlay.py --show   # рамка на рабочем столе (удобнее)
  python host/calibrate.py --output my_region.png
  python host/calibrate.py --show   # показать окно OpenCV (если есть GUI)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from image_io import save_image
from screen_capture import ScreenCapture, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Калибровка региона захвата Roblox")
    parser.add_argument(
        "--output",
        type=str,
        default="calibration_screenshot.png",
        help="Имя файла (по умолчанию — в корне проекта roblox-rl-agent/)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Показать изображение в окне OpenCV",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Путь к config.yaml",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Не ждать Enter — сразу сделать скриншот",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg_path = Path(args.config) if args.config else None
    cfg = load_config(cfg_path)
    region = cfg["capture_region"]

    print("=" * 60)
    print("Калибровка capture_region")
    print(
        f"  x={region['x']}, y={region['y']}, "
        f"width={region['width']}, height={region['height']}"
    )
    print("=" * 60)

    if not args.no_wait:
        print("Разместите окно Roblox в этой области и нажмите Enter...")
        try:
            input()
        except EOFError:
            print("Enter недоступен (нет интерактивного терминала). Захват через 2 с...")
            import time
            time.sleep(2)
    else:
        print("Захват через 2 с (--no-wait)...")
        import time
        time.sleep(2)

    capture = ScreenCapture(cfg)
    try:
        frame = capture.grab_full_region_bgr()
        obs_preview = capture.grab_raw_frame()

        # Сохраняем в корень проекта — проще найти, чем в host/
        out_path = project_root / args.output
        preview_path = out_path.with_name(out_path.stem + "_obs_preview.png")

        saved_main = save_image(out_path, frame)
        saved_preview = save_image(preview_path, obs_preview)

        print()
        print("Скриншоты сохранены:")
        print(f"  1) Регион захвата:  {saved_main}")
        print(f"     Размер: {frame.shape[1]}x{frame.shape[0]} px")
        print(f"  2) Как видит агент: {saved_preview}")
        print(
            f"     Размер: {cfg['observation']['width']}x{cfg['observation']['height']} px"
        )

        if args.show:
            cv2.imshow("capture_region", frame)
            cv2.imshow("obs_preview", obs_preview)
            print("Нажмите любую клавишу в окне OpenCV для выхода...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    except Exception as exc:
        print(f"\nОШИБКА: {exc}", file=sys.stderr)
        raise
    finally:
        capture.close()

    print("\nЕсли на скриншоте не видно игры — поправьте capture_region в trainer/config.yaml")


if __name__ == "__main__":
    main()
