# Smart Security Vision — نظام الأمن الذكي بالرؤية الحاسوبية

Real-time dual-model computer vision surveillance system combining **14-class weapon/threat detection** (`best.pt`) and **shoplifting behavior detection** (`best2.pt`) built on Ultralytics YOLOv8 and OpenCV, featuring temporal confirmation filtering, RTL Arabic HUD rendering, optional evidence capture, and Telegram alert hooks.

---

## Features / المميزات

- **Dual-Model Inference Pipeline:** Runs both threat detection (`best.pt`: 14 weapon classes) and suspicious behavior detection (`best2.pt`: `shoplifting` / `normal`) with configurable frame striding (`--skip-frames`).
- **Temporal Confirmation & Cooldown:** Uses `TemporalAlertTracker` to require consecutive positive frames (`--threat-confirm-frames`, `--shop-confirm-frames`) before triggering alarms or snapshots, reducing single-frame false positives.
- **RTL Arabic HUD:** Renders shaped Arabic labels and dark translucent warning banners via Pillow + `arabic-reshaper` + `python-bidi` using included `fonts/Cairo-Bold.ttf`.
- **Flexible Inputs & CI-Safe Runtime:** Supports webcam (`--source 0`), local video files (`--source clip.mp4`), single image evaluation (`--image ... --output ...`), and `--headless` mode without importing GUI/model dependencies at module load time.
- **Optional Alerts via Environment Variables:** Sends snapshots or messages to Telegram only when both `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are set.

---

## Weapon Classes (`best.pt`)

`ak`, `ax`, `cleaver`, `cutter`, `eto`, `knife`, `long sword`, `m16`, `revolver`, `rifle`, `semi automatic`, `short sword`, `shotgun`, `spear`.

---

## Validation Metrics (`best2.pt` — Epoch 100)

From [`docs/shoplifting_results.csv`](docs/shoplifting_results.csv):

| Metric | Value |
| --- | --- |
| Precision (B) | `0.9426` |
| Recall (B) | `0.9859` |
| mAP50 (B) | `0.9817` |
| mAP50-95 (B) | `0.9356` |

Training and confusion matrices for both models are stored in [`docs/`](docs/):
- Weapon detection: `docs/weapon_results.png`, `docs/weapon_confusion_matrix.png`
- Shoplifting detection: `docs/shoplifting_results.png`, `docs/shoplifting_f1_curve.png`, `docs/shoplifting_pr_curve.png`, `docs/shoplifting_confusion_matrix.png`

---

## Installation & Usage / التثبيت والتشغيل

Requires Python 3.11 or 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe security_app.py --source 0
```

Analyze a local image or video headlessly:

```powershell
.\.venv\Scripts\python.exe security_app.py --image sample.jpg --output outputs/result.jpg --headless
.\.venv\Scripts\python.exe security_app.py --source clip.mp4 --headless --max-frames 120
```

Enable optional Telegram notifications:

```powershell
$env:TELEGRAM_BOT_TOKEN = "<your-bot-token>"
$env:TELEGRAM_CHAT_ID = "<your-chat-id>"
.\.venv\Scripts\python.exe security_app.py --source 0 --save-evidence --alarm
```

---

## Tests / الاختبارات

```powershell
python -m unittest discover -s tests -v
python -m compileall -q security_app.py tests
```

---

## Dataset Attribution

Dataset configurations included in `docs/` reference public Roboflow datasets (`CC BY 4.0`):
- [Weapon Detection (v5)](https://universe.roboflow.com/rhackathon/weapon-detection-aoxpz/dataset/5) (`nc: 14`)
- [Shoplifting Detection (v1)](https://universe.roboflow.com/university-of-boumerdes/shoplifting-yefyu/dataset/1) (`nc: 2`)

Ultralytics YOLO licensing details are available in the [Ultralytics documentation](https://docs.ultralytics.com/#yolo-licenses-how-is-ultralytics-yolo-licensed).
