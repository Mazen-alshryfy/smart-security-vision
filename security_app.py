"""Real-time dual-model security surveillance using YOLO and OpenCV."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
import threading
import time

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows platforms
    winsound = None

LOGGER = logging.getLogger("smart_security_vision")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEAPON_MODEL = BASE_DIR / "best.pt"
DEFAULT_SHOP_MODEL = BASE_DIR / "best2.pt"
DEFAULT_EVIDENCE_DIR = BASE_DIR / "evidence"
DEFAULT_FONTS_DIR = BASE_DIR / "fonts"
WINDOW_NAME = "Smart Security Vision"

ARABIC_LABELS: dict[str, str] = {
    "ak": "كلاشنكوف AK-47",
    "ax": "فأس",
    "cleaver": "ساطور",
    "cutter": "مشرط",
    "eto": "أداة حادة",
    "knife": "سكين",
    "long sword": "سيف طويل",
    "m16": "بندقية M16",
    "revolver": "مسدس محالة",
    "rifle": "بندقية",
    "semi automatic": "مسدس",
    "short sword": "سيف قصير",
    "shotgun": "بندقية شوزن",
    "spear": "رمح",
    "shoplifting": "محاولة سرقة",
    "normal": "وضع طبيعي",
}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return number


def confidence_value(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weapon-model", type=Path, default=DEFAULT_WEAPON_MODEL)
    parser.add_argument("--shop-model", type=Path, default=DEFAULT_SHOP_MODEL)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source", help="camera index or local video path (default: 0)")
    sources.add_argument("--image", type=Path, help="analyze a single local image")
    parser.add_argument("--output", type=Path, help="annotated image destination (requires --image)")
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--imgsz", type=positive_int, default=416)
    parser.add_argument("--skip-frames", type=non_negative_int, default=2)
    parser.add_argument("--shop-conf", type=confidence_value, default=0.35)
    parser.add_argument("--shop-class-id", type=non_negative_int, default=0)
    parser.add_argument("--shop-confirm-frames", type=positive_int, default=6)
    parser.add_argument("--shop-hold-frames", type=positive_int, default=25)
    parser.add_argument("--threat-conf", type=confidence_value, default=0.50)
    parser.add_argument("--threat-confirm-frames", type=positive_int, default=12)
    parser.add_argument("--threat-hold-frames", type=positive_int, default=20)
    parser.add_argument("--alarm", action="store_true", help="enable acoustic beep on Windows")
    parser.add_argument("--save-evidence", action="store_true", help="save confirmed alert snapshots")
    parser.add_argument("--banner-title", default="Smart Security Vision | Real-Time Surveillance")
    parser.add_argument("--device", default=None, help="e.g. cpu or 0 for GPU")
    parser.add_argument("--backend", choices=("auto", "msmf", "dshow"), default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=positive_int)
    parser.add_argument("--max-read-failures", type=positive_int, default=30)
    args = parser.parse_args(argv)
    if args.output and not args.image:
        parser.error("--output requires --image")
    if args.source is None:
        args.source = "0"
    return args


def clamp_int(value: float, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def conf_to_percent(conf: float) -> str:
    return f"{int(round(conf * 100))}%"


def _extract_xyxy(box) -> tuple[float, float, float, float]:
    coords = box.xyxy[0]
    if hasattr(coords, "cpu"):
        coords = coords.cpu().numpy()
    return float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])


@dataclass
class TemporalAlertTracker:
    confirm_frames: int
    hold_frames: int
    cooldown_sec: float = 8.0
    counter: int = 0
    hold_timer: int = 0
    last_conf: float = 0.0
    last_box: tuple[int, int, int, int] | None = None
    last_label: str = ""
    last_message: str = ""
    _last_event_time: float = 0.0

    def step(
        self,
        detected: bool,
        conf: float = 0.0,
        box: tuple[int, int, int, int] | None = None,
        label: str = "",
        message: str = "",
        now: float | None = None,
    ) -> bool:
        if detected and box is not None:
            self.counter += 1
        else:
            self.counter = max(0, self.counter - 1)

        if self.counter >= self.confirm_frames and box is not None:
            self.hold_timer = self.hold_frames
            self.last_conf = conf
            self.last_box = box
            self.last_label = label
            self.last_message = message
            self.counter = 0
            current_time = time.monotonic() if now is None else now
            if current_time - self._last_event_time >= self.cooldown_sec or self._last_event_time == 0.0:
                self._last_event_time = current_time
                return True
            return False

        self.tick_hold()
        return False

    def tick_hold(self) -> None:
        self.hold_timer = max(0, self.hold_timer - 1)


def play_alarm_async(freq: int = 1200, duration_ms: int = 220) -> None:
    if winsound is None:
        return

    def _sound() -> None:
        try:
            winsound.Beep(freq, duration_ms)
        except Exception:
            pass

    threading.Thread(target=_sound, daemon=True).start()


def save_snapshot(cv2, frame_bgr, evidence_dir: Path, prefix: str) -> Path:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = evidence_dir / f"{prefix}_{ts}.jpg"
    if not cv2.imwrite(str(path), frame_bgr):
        raise RuntimeError(f"Cannot save snapshot: {path}")
    return path


def send_telegram_alert(
    text: str,
    image_path: Path | None = None,
    bot_token: str | None = None,
    chat_id: str | None = None,
    post_fn=None,
) -> bool:
    token = (os.getenv("TELEGRAM_BOT_TOKEN", "") if bot_token is None else bot_token).strip()
    target_chat = (os.getenv("TELEGRAM_CHAT_ID", "") if chat_id is None else chat_id).strip()
    if not token or not target_chat:
        return False

    if post_fn is None:
        import requests

        post_fn = requests.post

    try:
        if image_path and image_path.is_file():
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            with image_path.open("rb") as handle:
                post_fn(
                    url,
                    data={"chat_id": target_chat, "caption": text},
                    files={"photo": handle},
                    timeout=12,
                )
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            post_fn(url, data={"chat_id": target_chat, "text": text}, timeout=12)
        return True
    except Exception as exc:
        LOGGER.warning("Telegram alert failed: %s", exc)
        return False


def _load_font(font_size: int):
    from PIL import ImageFont

    candidates = [
        DEFAULT_FONTS_DIR / "Cairo-Bold.ttf",
        DEFAULT_FONTS_DIR / "SourceSans3-VariableFont_wght.ttf",
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\tahoma.ttf"),
    ]
    for path in candidates:
        try:
            if path.is_file():
                return ImageFont.truetype(str(path), font_size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_text_overlay(cv2, img, text: str, position: tuple[int, int], font_size: int = 20, color=(255, 255, 255)):
    try:
        from PIL import Image, ImageDraw
        from arabic_reshaper import reshape
        from bidi.algorithm import get_display
        import numpy as np

        display_text = get_display(reshape(text))
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        font = _load_font(font_size)
        x, y = position
        draw.text((x + 2, y + 2), display_text, font=font, fill=(0, 0, 0))
        draw.text((x, y), display_text, font=font, fill=color)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    except ImportError:
        cv2.putText(img, text.encode("ascii", "replace").decode("ascii"), position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        return img


def draw_banner(cv2, frame_bgr, text: str, where: str = "top"):
    height, width = frame_bgr.shape[:2]
    banner_h = 56
    y1 = 10 if where == "top" else max(10, height - banner_h - 50)
    y2 = min(height - 1, y1 + banner_h)
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (12, y1), (max(13, width - 12), y2), (15, 15, 15), -1)
    cv2.rectangle(overlay, (12, y1), (22, y2), (0, 0, 255), -1)
    blended = cv2.addWeighted(overlay, 0.75, frame_bgr, 0.25, 0)
    return draw_text_overlay(cv2, blended, text, (34, y1 + 12), font_size=22)


def detect_shoplifting(model_shop, frame, args, width: int, height: int):
    results = model_shop.predict(
        frame,
        conf=args.shop_conf,
        imgsz=args.imgsz,
        device=args.device,
        verbose=False,
    )
    best_conf = 0.0
    best_box = None
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id != args.shop_class_id or conf < best_conf:
                continue
            x1, y1, x2, y2 = _extract_xyxy(box)
            best_conf = conf
            best_box = (
                clamp_int(x1, 0, width - 1),
                clamp_int(y1, 0, height - 1),
                clamp_int(x2, 0, width - 1),
                clamp_int(y2, 0, height - 1),
            )
    return best_box is not None, best_conf, best_box


def detect_weapons(model_weapon, frame, args, width: int, height: int):
    results = model_weapon.predict(
        frame,
        conf=args.threat_conf,
        imgsz=args.imgsz,
        device=args.device,
        verbose=False,
    )
    best_conf = 0.0
    best_box = None
    best_label = ""
    best_message = ""
    names = getattr(model_weapon, "names", {}) or {}
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label_eng = str(names.get(cls_id, cls_id))
            if label_eng not in ARABIC_LABELS:
                continue
            required = 0.70 if label_eng == "revolver" else args.threat_conf
            if conf < required or conf < best_conf:
                continue
            x1, y1, x2, y2 = _extract_xyxy(box)
            best_conf = conf
            best_box = (
                clamp_int(x1, 0, width - 1),
                clamp_int(y1, 0, height - 1),
                clamp_int(x2, 0, width - 1),
                clamp_int(y2, 0, height - 1),
            )
            best_label = ARABIC_LABELS[label_eng]
            best_message = f"خطر: تم رصد {best_label} | ثقة: {conf_to_percent(conf)}"
    return best_box is not None, best_conf, best_box, best_label, best_message


def render_annotations(cv2, frame, shop_tracker: TemporalAlertTracker, weapon_tracker: TemporalAlertTracker, banner_title: str):
    height, width = frame.shape[:2]
    annotated = frame.copy()
    if shop_tracker.hold_timer > 0 and shop_tracker.last_box is not None:
        x1, y1, x2, y2 = shop_tracker.last_box
        pct = conf_to_percent(shop_tracker.last_conf)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
        annotated = draw_text_overlay(cv2, annotated, f"محاولة سرقة | ثقة: {pct}", (x1, max(0, y1 - 30)), font_size=18)
        annotated = draw_banner(cv2, annotated, f"تحذير: رصد محاولة سرقة | ثقة: {pct}", where="top")

    if weapon_tracker.hold_timer > 0 and weapon_tracker.last_box is not None:
        x1, y1, x2, y2 = weapon_tracker.last_box
        pct = conf_to_percent(weapon_tracker.last_conf)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
        annotated = draw_text_overlay(cv2, annotated, f"{weapon_tracker.last_label} | ثقة: {pct}", (x1, max(0, y1 - 30)), font_size=18)
        annotated = draw_banner(cv2, annotated, weapon_tracker.last_message, where="bottom")

    cv2.rectangle(annotated, (0, max(0, height - 40)), (width, height), (0, 0, 0), -1)
    return draw_text_overlay(cv2, annotated, banner_title, (20, max(0, height - 34)), font_size=18)


def open_capture(cv2, source, backend: str):
    backends = {"auto": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}
    is_camera = isinstance(source, int)
    capture = cv2.VideoCapture(source, backends[backend] if is_camera else cv2.CAP_ANY)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")
        if is_camera:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return capture
    except Exception:
        capture.release()
        raise


def run(args, cv2, model_shop, model_weapon) -> int:
    capture = None
    shop_tracker = TemporalAlertTracker(args.shop_confirm_frames, args.shop_hold_frames)
    weapon_tracker = TemporalAlertTracker(args.threat_confirm_frames, args.threat_hold_frames)
    try:
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                raise RuntimeError(f"Cannot read image: {args.image}")
            height, width = frame.shape[:2]
            shop_found, shop_conf, shop_box = detect_shoplifting(model_shop, frame, args, width, height)
            threat_found, threat_conf, threat_box, threat_label, threat_msg = detect_weapons(
                model_weapon, frame, args, width, height
            )
            if shop_found:
                shop_tracker.hold_timer = 1
                shop_tracker.last_conf = shop_conf
                shop_tracker.last_box = shop_box
            if threat_found:
                weapon_tracker.hold_timer = 1
                weapon_tracker.last_conf = threat_conf
                weapon_tracker.last_box = threat_box
                weapon_tracker.last_label = threat_label
                weapon_tracker.last_message = threat_msg
            annotated = render_annotations(cv2, frame, shop_tracker, weapon_tracker, args.banner_title)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(args.output), annotated):
                    raise RuntimeError(f"Cannot save image: {args.output}")
            if not args.headless:
                cv2.imshow(WINDOW_NAME, annotated)
                cv2.waitKey(0)
            return 0

        source = int(args.source) if str(args.source).isdecimal() else str(Path(args.source).resolve())
        is_camera = isinstance(source, int)
        if not is_camera and not Path(source).is_file():
            raise RuntimeError(f"Video file not found: {source}")

        capture = open_capture(cv2, source, args.backend)
        failures = processed = frame_id = 0
        stride = args.skip_frames + 1

        while True:
            success, frame = capture.read()
            if not success or frame is None:
                if not is_camera:
                    if processed == 0:
                        raise RuntimeError("Video contains no readable frames")
                    break
                failures += 1
                if failures >= args.max_read_failures:
                    raise RuntimeError("Camera stopped delivering frames")
                if not args.headless and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
                time.sleep(0.05)
                continue

            failures = 0
            height, width = frame.shape[:2]
            confirmed_shop = confirmed_threat = False

            if frame_id % stride == 0:
                s_ok, s_conf, s_box = detect_shoplifting(model_shop, frame, args, width, height)
                confirmed_shop = shop_tracker.step(s_ok, s_conf, s_box)
                w_ok, w_conf, w_box, w_label, w_msg = detect_weapons(model_weapon, frame, args, width, height)
                confirmed_threat = weapon_tracker.step(w_ok, w_conf, w_box, w_label, w_msg)
            else:
                shop_tracker.tick_hold()
                weapon_tracker.tick_hold()

            frame_id += 1
            processed += 1
            annotated = render_annotations(cv2, frame, shop_tracker, weapon_tracker, args.banner_title)

            if confirmed_shop:
                if args.alarm:
                    play_alarm_async()
                snap = save_snapshot(cv2, annotated, args.evidence_dir, "shoplifting") if args.save_evidence else None
                send_telegram_alert(f"إنذار مؤكد: محاولة سرقة | ثقة: {conf_to_percent(shop_tracker.last_conf)}", snap)

            if confirmed_threat:
                if args.alarm:
                    play_alarm_async()
                snap = save_snapshot(cv2, annotated, args.evidence_dir, "threat") if args.save_evidence else None
                send_telegram_alert(f"إنذار مؤكد: {weapon_tracker.last_message}", snap)

            if not args.headless:
                cv2.imshow(WINDOW_NAME, annotated)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
            if args.max_frames and processed >= args.max_frames:
                break

        LOGGER.info("Processed %d frames", processed)
        return 0
    finally:
        if capture is not None:
            capture.release()
        if not args.headless:
            cv2.destroyAllWindows()


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    for model_path in (args.weapon_model, args.shop_model):
        if not model_path.is_file():
            LOGGER.error("Model not found: %s", model_path.resolve())
            return 1
    try:
        import cv2
        from ultralytics import YOLO

        model_shop = YOLO(str(args.shop_model))
        model_weapon = YOLO(str(args.weapon_model))
        return run(args, cv2, model_shop, model_weapon)
    except ImportError as exc:
        LOGGER.error("Missing dependency (%s). Run: python -m pip install -r requirements.txt", exc)
        return 1
    except KeyboardInterrupt:
        LOGGER.info("Stopped by user")
        return 130
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
