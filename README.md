# PatientSafetyAI

Privacy-conscious hospital patient safety and **fall-risk monitoring** prototype.

This is an **academic / research** system for fall detection and early warning
using human pose keypoints and temporal models. It is **not** a clinically
validated medical device and must not be described as guaranteed medical-grade
fall prevention or diagnosis.

## Problem statement

Hospital falls are a major patient-safety concern. Continuous raw-video storage
raises privacy issues. PatientSafetyAI prefers:

```text
Camera / video
    → YOLO Pose (person + keypoints)
    → skeleton / keypoint analysis
    → temporal risk estimation
    → alerts + dashboard
```

over pipelines that archive identifiable raw video by default.

## Planned end-to-end architecture

```mermaid
flowchart TD
    A[Camera / Video] --> B[YOLO Pose]
    B --> C[All detected people + COCO-17 keypoints]
    C --> D[Track each person]
    D --> E[Per-person features and 20-frame buffer]
    E --> F[Temporal model LSTM / GRU]
    F --> G[Per-person fall probability and risk state]
    G --> H[Events / alerts]
    H --> I[FastAPI]
    I --> J[React dashboard]
```

## Current progress

- UP-Fall sequences use a subject-wise train / validation / test split.
- The monitor processes up to the configured maximum number of people, with
  separate sequence, risk, and event state per tracking ID.
- YOLO tracking uses ByteTrack when available and an IoU fallback otherwise.
- FastAPI and the React dashboard expose per-person status and inference
  telemetry; the dashboard draws keypoints, not raw video.
- A controlled 99-feature baseline vs. 34-feature COCO-17 XY experiment was
  evaluated on SUBJECT5 after selecting thresholds on SUBJECT4.
- The live configuration remains on the existing 99-feature model. The XY
  candidate trades lower fall recall for fewer false alarms and is not yet a
  default deployment choice.

## Repository layout

```text
PatientSafetyAI/
├── config/config.yaml
├── datasets/
├── processed/
├── models/
├── src/
│   ├── pose/
│   ├── features/       # COCO-17, UP-Fall 99, buffer, train-stat normalize
│   ├── temporal/       # LSTM inference
│   ├── risk/
│   ├── alerts/
│   ├── tracking/
│   ├── zones/
│   ├── pipeline/       # FrameMonitor
│   └── utils/
├── backend/            # FastAPI
├── frontend/           # React (Vite)
├── scripts/
├── tests/
├── demo.py             # full pipeline demo
├── demo_pose.py        # pose-only demo
└── requirements.txt
```

Legacy inspection / preprocessing scripts at the repo root are **preserved**
(`inspect_*.py`, `clean_dataset.py`, `prepare_sequences.py`, `split_dataset.py`,
`normalize_data.py`, `train_lstm.py`, `evaluate_model.py`).

> **Note:** Some older scripts still contain absolute `D:\PatientSafetyAI\...`
> paths from earlier development. New code uses project-relative paths via
> `config/config.yaml` and `src/utils/paths.py`.

## Dataset (UP-Fall)

Uses the [UP-Fall Detection Dataset](https://sites.google.com/up.edu.mx/har-up/)
skeleton/keypoint CSVs.

**Representation used by the current LSTM:**

- 33 joints × `(X, Y, Z)` = **99 features per frame**
- Sequences: **20 frames**, step size 5 during preparation
- Subject-wise split:
  - Train: SUBJECT1–3 → 1037 sequences
  - Validation: SUBJECT4 → 85 sequences
  - Test: SUBJECT5 → 272 sequences
- Labels (binary, within A1–A5 fall recordings):
  - `0` ≈ fall-phase frames (minority)
  - `1` ≈ non-fall frames

Normalization uses **training statistics only** (`normalization_mean.npy`,
`normalization_std.npy`). Never recompute stats on the test set.

## Fall-model evaluation (kept for comparison)

Files (local; may be gitignored):

- `models/upfall_lstm_best.keras`
- `models/upfall_lstm_final.keras`

The previously evaluated model at the default 0.5 threshold scored on SUBJECT5:

- Accuracy: **57.35%**
- Fall precision: **8.65%**
- Fall recall: **30.00%**
- Fall F1: **13.43%**
- Confusion matrix (rows actual fall / non-fall; columns predicted fall / non-fall):
  `[[9, 21], [95, 147]]`

The controlled retraining experiment uses SUBJECT1–3 for training,
SUBJECT4 for checkpoint / threshold selection, and SUBJECT5 once for final
evaluation (30 fall and 242 non-fall windows). Thresholds were selected on
validation data only. However, earlier project work evaluated the prior
baseline and swept thresholds on SUBJECT5. It is not a pristine project-wide
holdout; treat this comparison as exploratory. Class 0 is the fall class:

- **99-feature baseline** (threshold 0.56; 44,097 parameters): accuracy
  **51.47%**, fall precision **12.50%**, fall recall **56.67%**, fall F1
  **20.48%**, false-positive rate **49.17%**.
- **COCO-17 XY candidate** (threshold 0.51; 27,457 parameters): accuracy
  **70.22%**, fall precision **15.07%**, fall recall **36.67%**, fall F1
  **21.36%**, false-positive rate **25.62%**.

The candidate improves accuracy, fall precision, fall F1, and false-alarm rate,
but misses more falls than the retrained baseline. The dataset is small and
subject-specific; neither result establishes clinical reliability. Full
metrics, classification reports, confusion matrices, and the comparison CSV
are in `results/fall_experiment_20261115T134158Z/`.

### Critical feature-format warning

| Source | Format |
| --- | --- |
| UP-Fall LSTM | 33 joints × XYZ → shape `(20, 99)` |
| YOLO Pose | COCO-17 × (x, y, conf) |

These are **not interchangeable**. Live video uses an **explicit approximate**
mapping in `src/features/yolo_to_upfall.py` (derived Kinect-style 33 joints,
**Z = 0**, unused joints copied or zeroed). Training-set mean/std are then
applied. Live LSTM scores are **domain-shifted** and must not be compared
directly to the SUBJECT5 Kinect test metrics.

The COCO-17 XY candidate removes synthetic depth channels and repeated joint
features, but its UP-Fall-to-COCO joint projection is still approximate. It
does not establish performance on live camera data or eliminate sensor and
coordinate-domain shift.

## Risk score (prototype)

Configurable weights in `config/config.yaml`:

```text
risk =
    w_lstm    * lstm_fall_probability     (1 - P(class=1); class 0 = fall)
  + w_posture * clip(torso_angle / 90°)
  + w_vertical* clip(downward hip velocity / v_ref)
  + w_height  * (1 - clip(body_height / h_ref))
  + w_aspect  * clip((bbox_width/height - 0.6) / 1.2)
  + w_zone    * zone_prior
```

If the LSTM is missing, remaining weights are renormalized. A **FALL_DETECTED**
event is emitted only if `risk >= fall_threshold` for `min_consecutive_frames`.
PRE-FALL / MEDIUM is a **heuristic state**, not a trained third class.

## YOLO Pose + full pipeline

```text
Video / webcam / image
    → YOLO11n-Pose (CPU) + multi-person tracking
    → per-person COCO-17 keypoints and 20-frame buffer (stride 5)
    → LSTM P(fall) + pose signals + independent risk state
    → per-person events and dashboard cards
    → events (in memory)
```

### Install

```bash
pip install -r requirements.txt
```

Weights: `models/yolo11n-pose.pt` and `models/upfall_lstm_best.keras`.
For Windows PowerShell setup and the complete three-terminal run sequence,
see [`run_commands.txt`](run_commands.txt).

### Demo

```bash
# Pose-only
python demo_pose.py --image datasets/samples/bus.jpg --no-display

# End-to-end risk HUD
python demo.py --source datasets/samples/bus_clip.mp4 --no-display --max-frames 25
python demo.py --source 0
```

### API + dashboard

Start the backend, frontend, and optional webcam/video publisher in separate
terminals using [`run_commands.txt`](run_commands.txt). The backend requires
`PATIENTSAFETYAI_SECRET_KEY` to be set before startup.

Endpoints: `POST /auth/signup`, `POST /auth/login`, `GET /auth/me`,
`GET /health`, `POST /predict/frame`, `POST /predict/video`,
`GET /risk`, `GET /monitor/state`, `GET /events`, `GET /events/latest`,
`GET /events/acknowledgements`, `POST /events/{event_id}/acknowledge`,
`GET /patients`, `GET /rooms`, `POST /rooms`, `GET/PUT /settings`,
`POST /camera/start`, `POST /camera/stop`, `GET /camera/status`, and
`WS /ws/monitor`. Dashboard, settings, event, room, and camera-control routes
require a bearer token from login; `/health`, auth routes, and the pose-frame
ingest route remain available for startup, account access, and the local demo.

Alert lifecycle endpoints use the existing staff bearer token and WebSocket:
`GET /api/alerts` (active), `GET /api/alerts/history`,
`GET /api/alerts/{alert_id}`, and `POST /api/alerts/{alert_id}/acknowledge`
`/resolve`, or `/escalate`. Existing fall/risk transitions are persisted in SQLite after
the event manager emits them. `ALERT_DEDUP_SECONDS` controls the per-person
and event-type cooldown (default 30 seconds). Browser alert sound is opt-in
and plays once for each newly received medium-risk, high-risk, or confirmed-fall
alert.

### Escalation, system health, and presentation mode

Confirmed active `FALL_CONFIRMED` and `HIGH_RISK` alerts can be escalated using
the existing configured email, SMS, and push recipient lists. The defaults are
Level 2 at 30 seconds after alert creation, then Level 3 60 seconds after Level
2. Both timers and their execution state are stored in SQLite, so a backend
restart does not discard scheduled work. Acknowledging or resolving an alert
cancels its pending escalation. Existing channel enablement and event-routing
rules still apply; escalation does not create another alert or send at frame
frequency.

Administrators can change notification routing, recipients, escalation delays,
and camera/AI health timeouts under **Settings → Notifications and escalation**.
Provider credentials (SMTP passwords, MSG91 keys, and VAPID private keys) remain
backend environment variables and are never editable in the browser. The
System Status page reads the authenticated `GET /api/system/health` endpoint,
which reports database, camera, AI, WebSocket, notification queue, and safe
delivery metrics. Camera frame stalls and stalled inference produce persisted
system alerts; recovery closes the camera-offline alert.

`DEMO_MODE=true` blocks real external notifications, including administrator
test email/SMS/push, unless `DEMO_ALLOW_EXTERNAL_NOTIFICATIONS=true` is also
explicitly set. This is intended for classroom presentations. Test-alert
controls are Admin-only, mark alerts as test records, do not enqueue external
notifications, and are excluded from production-alert health reporting.
Automatic escalation can be controlled with `ESCALATION_ENABLED`,
`ESCALATION_LEVEL_2_SECONDS`, and `ESCALATION_LEVEL_3_SECONDS`; timeout defaults
are controlled by `CAMERA_FRAME_TIMEOUT_SECONDS` and
`AI_INFERENCE_TIMEOUT_SECONDS`. Admin settings can override these values at
runtime.

For a classroom run, set these in the backend PowerShell terminal before
starting Uvicorn:

```powershell
$env:DEMO_MODE = "true"
$env:DEMO_ALLOW_EXTERNAL_NOTIFICATIONS = "false"
$env:ESCALATION_ENABLED = "true"
$env:ESCALATION_LEVEL_2_SECONDS = "30"
$env:ESCALATION_LEVEL_3_SECONDS = "60"
```

Keep demo mode enabled while using the Admin test-alert buttons. To permit
real provider delivery, deliberately set `DEMO_MODE=false` after checking the
configured recipient lists and provider credentials.

Additional endpoints:

- `GET/PUT /api/notification-settings` (Admin)
- `GET /api/system/health` (authenticated staff)
- `POST /api/admin/test-alerts/{event_type}` (Admin; supported values are `MEDIUM_RISK`, `HIGH_RISK`, `FALL_CONFIRMED`, `RECOVERY`, and `CAMERA_OFFLINE`)
- `POST /api/admin/test-escalation` (Admin)

### Email, SMS, and browser push notifications

Newly persisted alerts are placed on a background notification queue. Provider
requests do not run inside YOLO, tracking, LSTM, or the inference request path.
Email uses SMTP, SMS uses the MSG91 Flow API, and phone/browser push uses
standard VAPID Web Push (including Android Chrome/PWA). This does not require
or provide a native Android app or Firebase credentials. All channels are
disabled by default; WebSocket alerts and local browser sound keep working
without provider configuration. Failed channel deliveries are logged and do
not prevent other channels from being attempted.

Configure these values in the backend process environment; this repository
does not load `.env` files:

- SMTP: `EMAIL_ENABLED`, `SMTP_HOST`, `SMTP_PORT` (587 by default),
  `SMTP_USERNAME`, `SMTP_PASSWORD`, `ALERT_EMAIL_FROM`,
  comma-separated `ALERT_EMAIL_RECIPIENTS`.
- MSG91: `SMS_ENABLED`, `SMS_PROVIDER=msg91`, `MSG91_AUTH_KEY`,
  `MSG91_TEMPLATE_ID`, `MSG91_SENDER_ID`, and comma-separated
  `ALERT_SMS_RECIPIENTS` (include country code). The approved MSG91 Flow
  template must use `var1` event, `var2` person, `var3` zone/room, and
  `var4` risk percentage.
- Browser/Android Chrome Web Push: `PUSH_ENABLED`, `VAPID_PUBLIC_KEY`,
  `VAPID_PRIVATE_KEY` (path to a private PEM file or encoded private key),
  and `VAPID_SUBJECT` (a `mailto:` contact). The public key is returned only
  to authenticated dashboard clients; private/provider credentials stay on
  the backend.
- Routing defaults: `EMAIL_ON_MEDIUM_RISK=false`,
  `EMAIL_ON_HIGH_RISK=true`, `EMAIL_ON_FALL=true`;
  `SMS_ON_MEDIUM_RISK=false`, `SMS_ON_HIGH_RISK=true`, `SMS_ON_FALL=true`;
  `PUSH_ON_MEDIUM_RISK=false`, `PUSH_ON_HIGH_RISK=true`,
  `PUSH_ON_FALL=true`, `PUSH_ON_RECOVERY=false`.

Staff can register or disable their own browser devices in **Alerts**. Web
Push requires a supported browser and a secure origin (localhost is allowed
for development); install the dashboard as a PWA on Android Chrome if desired.
New device tokens are never returned by the API. Notification history and the
email/SMS/push test routes require a staff account with the `Admin` role.
Public signup continues to create Nurse accounts; an administrator role must
be provisioned by a trusted operator.

Endpoints: `GET /api/notifications/devices`,
`POST /api/notifications/devices/register`,
`DELETE /api/notifications/devices/{device_id}`,
`GET /api/notifications/push/public-key`,
`GET /api/notifications/history` (Admin),
`POST /api/notifications/test/email`, `/sms`, and `/push` (Admin).
Test messages are explicitly labeled and never originate from inference.

### Gmail Email Notifications

The existing SMTP email provider supports Gmail. It uses STARTTLS on port 587
(or implicit TLS on port 465). Email is sent by the existing background
notification worker, not by the AI inference loop.

1. Enable 2-Step Verification on the sender Gmail account.
2. Create a Google App Password for this application.
3. Use that App Password as `SMTP_PASSWORD`; never use the normal Gmail account
   password.
4. Configure the variables below in the same PowerShell session that starts
   the backend. Replace `YOUR_GMAIL_APP_PASSWORD` locally; never put the actual
   value in source files or documentation.
5. Start the backend.
6. Sign in as a staff account with the `Admin` role and call
   `POST /api/notifications/test/email` using the existing bearer-token
   authentication. The test message contains no patient data.
7. Check the recipient Gmail inbox (and Spam) for
   `[PatientSafetyAI] Test Email Notification`.

```powershell
$env:EMAIL_ENABLED = "true"
$env:SMTP_HOST = "smtp.gmail.com"
$env:SMTP_PORT = "587"
$env:SMTP_USERNAME = "codecollab18@gmail.com"
$env:SMTP_PASSWORD = "YOUR_GMAIL_APP_PASSWORD"
$env:ALERT_EMAIL_FROM = "codecollab18@gmail.com"
$env:ALERT_EMAIL_RECIPIENTS = "codecollab18@gmail.com"
$env:EMAIL_ON_FALL = "true"
```

`SMTP_PORT` defaults to 587 if omitted. The backend does not load `.env` files.
If email is enabled with missing settings, startup logs the missing variable
names only; it does not print the password or stop AI detection. SMTP
authentication, connection, TLS, timeout, sender, and recipient errors are
logged and returned as sanitized messages without provider response details.
Confirmed fall alerts use the same configured email service and existing
deduplication; alerts are not sent once per frame.

### Tests

```bash
python -m pytest tests -q
python -m compileall -q backend tests
git diff --check
```

The API tests set a local-only signing key in their test fixture. For Windows
setup, use the matching command in `run_commands.txt`.

Versioned LSTM evaluation and validation-only threshold selection:

```bash
python scripts/evaluate_baseline.py
python scripts/tune_decision_threshold.py   # SUBJECT4 validation only
python scripts/train_fall_experiment.py
python scripts/evaluate_fall_experiment.py --experiment results/fall_experiment_<timestamp>
```

## Privacy architecture

Preferred path stores **keypoints / events / risk metadata**, not raw video.

- Default: do not save raw video
- Optional `--save-keypoints`: pose JSONL only
- Optional `--save-vis`: annotated video (identifiable — use only when needed)

Wording: **privacy-conscious** architecture that **minimizes** storage of
identifiable video — not “100% privacy”.

## Configuration

See `config/config.yaml` for YOLO, sequence length/stride, risk thresholds
and weights, zone rectangles, model path, API host/port.

## Evaluation protocol

- Subject-wise holdout (SUBJECT5 never in training)
- Checkpoint and threshold selection use SUBJECT4 only
- Preprocessing statistics from **train only**
- Final experiment test metrics evaluated once on SUBJECT5
- Report accuracy, precision, recall, F1, confusion matrix, class counts, FPR/FNR

## Limitations

- Binary labels only (no trained PRE-FALL class)
- Baseline LSTM is weak on class 0 and **not** production-ready
- YOLO→UP-Fall mapping is approximate (no depth, joint mismatch, domain shift)
- Room zones are uncalibrated rectangles
- Dashboard draws **normalized keypoints**, not a camera JPEG (opt-in snapshots remain off)
- Not clinically validated

## Next steps

1. Train a temporal model on YOLO-native features (avoid Kinect domain shift)
2. Apply a chosen SUBJECT5 operating point in `config.yaml` `model.decision_threshold` after reviewing FPR
3. Calibrate rooms/zones; optional MongoDB persistence
4. Optional privacy-flagged JPEG snapshots (off by default)

## Technologies

- Python, NumPy, Pandas, scikit-learn, TensorFlow/Keras
- Ultralytics YOLO Pose, OpenCV
- FastAPI, React (Vite)
