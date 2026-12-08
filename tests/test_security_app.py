from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import security_app as app


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy=(10.0, 20.0, 110.0, 220.0)):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [xyxy]


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    def __init__(self, boxes=None, names=None, error=None):
        self._boxes = boxes or []
        self.names = names or {}
        self._error = error

    def predict(self, *args, **kwargs):
        if self._error is not None:
            raise self._error
        return [_FakeResult(self._boxes)]


class _FakeFrame:
    def __init__(self, height: int = 480, width: int = 640):
        self.shape = (height, width, 3)

    def copy(self):
        return _FakeFrame(self.shape[0], self.shape[1])


class _FakeCapture:
    def __init__(self, frames, opened: bool = True):
        self._frames = list(frames)
        self._opened = opened
        self.released = False
        self.props = {}

    def isOpened(self):
        return self._opened

    def set(self, prop, value):
        self.props[prop] = value

    def read(self):
        if not self._frames:
            return False, None
        item = self._frames.pop(0)
        return (item is not None), item

    def release(self):
        self.released = True


class _FakeCV2:
    CAP_ANY = 0
    CAP_MSMF = 1400
    CAP_DSHOW = 700
    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self, captures=None, imread_frame=None, imwrite_ok: bool = True):
        self._captures = list(captures or [])
        self._imread_frame = imread_frame
        self._imwrite_ok = imwrite_ok
        self.destroyed = False
        self.written = []

    def VideoCapture(self, source, backend):
        return self._captures.pop(0)

    def imread(self, path):
        return self._imread_frame

    def imwrite(self, path, frame):
        self.written.append(path)
        return self._imwrite_ok

    def rectangle(self, *args, **kwargs):
        return None

    def putText(self, *args, **kwargs):
        return None

    def addWeighted(self, src1, alpha, src2, beta, gamma):
        return src1

    def imshow(self, *args, **kwargs):
        return None

    def waitKey(self, delay):
        return 0

    def destroyAllWindows(self):
        self.destroyed = True


class SecurityAppTests(unittest.TestCase):
    def test_invalid_arguments(self):
        with patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                app.parse_args(["--output", "out.jpg"])
            with self.assertRaises(SystemExit):
                app.parse_args(["--shop-conf", "1.5"])
            with self.assertRaises(SystemExit):
                app.parse_args(["--imgsz", "0"])

    def test_temporal_tracker_requires_consecutive_frames(self):
        tracker = app.TemporalAlertTracker(confirm_frames=3, hold_frames=10, cooldown_sec=0.0)
        box = (1, 2, 10, 20)
        self.assertFalse(tracker.step(True, 0.8, box, now=1.0))
        self.assertFalse(tracker.step(True, 0.8, box, now=2.0))
        self.assertTrue(tracker.step(True, 0.8, box, now=3.0))
        self.assertEqual(tracker.hold_timer, 10)
        self.assertEqual(tracker.counter, 0)

    def test_temporal_tracker_decays_on_miss(self):
        tracker = app.TemporalAlertTracker(confirm_frames=2, hold_frames=5, cooldown_sec=0.0)
        box = (1, 2, 10, 20)
        self.assertFalse(tracker.step(True, 0.8, box, now=1.0))
        self.assertFalse(tracker.step(False, now=2.0))
        self.assertEqual(tracker.counter, 0)

    def test_image_mode_writes_output_and_handles_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "in.jpg"
            out = Path(tmp) / "out.jpg"
            img.write_bytes(b"jpg")
            args = app.parse_args(["--image", str(img), "--output", str(out), "--headless"])
            cv2 = _FakeCV2(imread_frame=_FakeFrame(), imwrite_ok=True)
            shop_model = _FakeModel([_FakeBox(0, 0.9)])
            weapon_model = _FakeModel([_FakeBox(5, 0.85)], names={5: "knife"})
            with patch.dict("sys.modules", {"arabic_reshaper": None, "PIL": None}):
                rc = app.run(args, cv2, shop_model, weapon_model)
            self.assertEqual(rc, 0)
            self.assertEqual(cv2.written, [str(out)])

            cv2_fail = _FakeCV2(imread_frame=_FakeFrame(), imwrite_ok=False)
            with patch.dict("sys.modules", {"arabic_reshaper": None, "PIL": None}):
                with self.assertRaises(RuntimeError):
                    app.run(args, cv2_fail, shop_model, weapon_model)

    def test_video_stops_at_max_frames_and_releases_capture_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            video.write_bytes(b"mp4")
            cap = _FakeCapture([_FakeFrame(), _FakeFrame(), _FakeFrame()])
            args = app.parse_args(["--source", str(video), "--headless", "--max-frames", "2", "--skip-frames", "0"])
            cv2 = _FakeCV2(captures=[cap])
            with patch.dict("sys.modules", {"arabic_reshaper": None, "PIL": None}):
                rc = app.run(args, cv2, _FakeModel(), _FakeModel())
            self.assertEqual(rc, 0)
            self.assertTrue(cap.released)

            failing_cap = _FakeCapture([_FakeFrame()])
            cv2_err = _FakeCV2(captures=[failing_cap])
            args_err = app.parse_args(["--source", str(video), "--headless", "--skip-frames", "0"])
            with self.assertRaises(RuntimeError):
                app.run(args_err, cv2_err, _FakeModel(error=RuntimeError("boom")), _FakeModel())
            self.assertTrue(failing_cap.released)

    def test_telegram_alert_skips_when_unconfigured_and_posts_when_configured(self):
        sent = []

        def fake_post(url, **kwargs):
            sent.append((url, kwargs["data"]))

        self.assertFalse(app.send_telegram_alert("test", bot_token="", chat_id="", post_fn=fake_post))
        self.assertTrue(app.send_telegram_alert("alert", bot_token="tok", chat_id="123", post_fn=fake_post))
        self.assertEqual(len(sent), 1)
        self.assertIn("sendMessage", sent[0][0])


if __name__ == "__main__":
    unittest.main()
