<div align="center">

# 🖐️ Palm Control

### Touchless Windows control — the cursor follows the centre of your palm, not your fingertip.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%20%7C%2011-0078D6?logo=windows&logoColor=white)](https://www.microsoft.com/windows)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-0097A7)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![PySide6](https://img.shields.io/badge/UI-PySide6-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
![Tests](https://img.shields.io/badge/tests-72%20passing-2EA44F)
![Local](https://img.shields.io/badge/100%25%20local-no%20cloud%20%C2%B7%20no%20paid%20APIs-6C8CFF)

</div>

---

## 📌 Brief One-Line Summary

**Palm Control** is a real-time Windows hand-gesture controller that moves the mouse cursor using the centre of the palm and maps **18 hand gestures** to mouse, media, volume, scrolling, zoom, window-management and screenshot actions through a modern dark desktop dashboard.

---

## 📖 Overview

Palm Control turns an ordinary webcam into a touchless input device. Hold up an index finger and your hand becomes a mouse; pinch to left-click; spread two fingers for a screenshot; hold up three fingers to scroll; pinch with both hands to zoom. No wearable, no cloud account, no paid API and no custom training data are required — everything runs locally on your PC.

What makes this project different is **how the cursor is positioned**:

- Cursor coordinates come exclusively from the **centre of the palm**, computed as a weighted centroid of the wrist and four knuckle landmarks.
- The index finger only **activates** the cursor — it never decides where the cursor goes. A wobbling fingertip no longer drags the pointer around.
- Gesture recognition and cursor tracking are **independent pipelines** that read the same landmarks, so tuning cursor smoothing or sensitivity never changes what a gesture means, and vice versa.

The application ships with a PySide6 desktop dashboard featuring a live annotated camera preview, a gesture enable/remap editor, tracking controls, an activity log, persistent JSON settings and a background engine that keeps the interface responsive at all times.

| At a glance | |
| --- | --- |
| **Gesture vocabulary** | 18 gestures (open palm, fist, index point, pinch, right click, three/four/five fingers, thumbs up/down/left/right, peace, OK, rock, swipe left/right, two-hand pinch) |
| **Cursor input** | Palm-centre centroid of landmarks `0, 5, 9, 13, 17` |
| **Hands supported** | Left, right, or either hand; two hands simultaneously for zoom |
| **Inference speed** | ~30 FPS at 640 × 480 on a standard CPU |
| **Interface** | PySide6 dark dashboard (Dashboard · Gestures · Tracking · Activity) |
| **Privacy** | 100 % offline after the one-time model download; no frames recorded or uploaded |

---

## ❗ Problem Statement

Using a mouse and keyboard is not always practical — in presentations, while cooking, watching media from across the room, or for users who benefit from touchless interaction. Camera-based controllers promise a solution, but typical implementations suffer from several practical problems:

1. **Fingertip jitter** — tracking the index fingertip means every small finger movement shakes the cursor, making clicks and drags frustrating.
2. **Coupled tracking and recognition** — when the same hand pose both moves the pointer and triggers actions, accidental clicks and cursor teleports are common.
3. **Pose ambiguity** — several natural gestures look almost identical (peace sign vs. two fingers for right-click, open palm vs. five splayed fingers, pinch vs. OK sign).
4. **Unstable timing** — actions either fire repeatedly while a hand is held or misfire on transient poses during movement.
5. **Fragile failure handling** — missing cameras, busy devices or missing models crash the app or leave the camera locked.
6. **Poor feedback and privacy concerns** — closed-source tools or cloud-based recognisers give no visibility into what is detected and send camera data off-device.

**Palm Control addresses each of these:** a palm-anchored cursor pipeline, an independent geometric recogniser, configurable spread thresholds for ambiguous poses, hold-duration debounce with cooldown, a two-hand mode that suppresses single-hand actions, graceful error handling, and a fully local, open and inspectable implementation with a live visual dashboard.

---

## 🗂️ Dataset

Palm Control is **not trained on a custom dataset**. It uses a pretrained hand-landmark model and performs classification with deterministic geometry, so no labelled images need to be collected.

| Item | Details |
| --- | --- |
| **Model** | Google MediaPipe **Hand Landmarker** (`float16`, `hand_landmarker.task`, ~7.8 MB) |
| **Task** | Hand landmark detection — up to 2 hands per frame |
| **Input** | RGB webcam frame (default 640 × 480) |
| **Output per hand** | 21 3D landmarks `(x, y, z)` in normalized coordinates + handedness label + confidence |
| **Running mode** | `VIDEO` (temporal tracking with timestamps) |
| **Training data** | Not required — model is pretrained and publicly hosted by Google; no user data is collected |
| **Test / evaluation data** | **Synthetic landmark generator** (`tests/synth.py`) producing scale- and position-invariant hand poses for all gesture families, plus **live webcam** frames from the real pipeline tests |
| **Storage & privacy** | Nothing is recorded or uploaded; screenshots are saved locally only when you trigger the screenshot gesture |

The model file is bundled in `models/hand_landmarker.task`. If removed, the app downloads it automatically on first start (or explicitly via `python hand_tracker.py --download`). No account or API key is needed.

---

## 🛠️ Tools and Technologies

| Layer | Technology | Role in the project |
| --- | --- | --- |
| **Language** | Python 3.11 | Core application (3.10–3.12 compatible; MediaPipe wheels not yet available for 3.14/3.15) |
| **Hand tracking** | MediaPipe Tasks API (`HandLandmarker`) | 21-point hand landmarks and handedness for up to two hands |
| **Computer vision** | OpenCV (`opencv-python`) | DirectShow webcam capture, colour conversion, frame handling |
| **Numerical computing** | NumPy | Landmark geometry, One Euro filter, screen mapping |
| **Input automation** | PyAutoGUI | Cursor movement, clicks, scrolling, media keys, volume keys, hotkeys, zoom |
| **GUI** | PySide6 (Qt 6) | Dark desktop dashboard, custom-painted widgets, live video preview, timers |
| **Screenshots** | Pillow (`ImageGrab`) | Saving timestamped PNG screenshots |
| **Testing** | `unittest` (standard library) | 72 unit and integration tests with synthetic hands, scripted cameras and recording backends |
| **Threading** | `threading`, `queue` | Camera grab thread, engine worker, action worker; non-blocking UI |
| **Configuration** | JSON (`settings.json`) | Persistent, atomically written, deep-merged user settings |
| **Platform** | Windows 10/11 | Win/Alt/F11 shortcuts and DirectShow camera backend |

No paid services, cloud APIs, GPU requirements or external accounts are used.

---

## 🧠 Methods

### 1. System architecture

```
                    ┌──────────────────────────────────────────────────────────┐
                    │                     PySide6 Dashboard                    │
                    │   Dashboard · Gestures · Tracking · Activity · 30 Hz poll │
                    └───────────────────────────▲──────────────────────────────┘
                                                │ immutable snapshots
┌──────────────┐   frames    ┌──────────────────┴───────────────────┐
│ Camera thread│────────────▶│        Engine worker thread          │
│ (OpenCV)     │  newest     │  1. mirror frame                     │
│ drops stale  │  frame only │  2. MediaPipe Hand Landmarker (VIDEO)│
└──────────────┘             │  3. palm cursor tracker   ─┐          │
                             │  4. gesture recogniser     │ same     │
                             │  5. swipe / zoom detectors │ landmarks│
                             │  6. hold + cooldown state  │          │
                             │     machine                ▼          │
                             │  ActionWorker (queue) ─▶ PyAutoGUI   │
                             └──────────────────────────────────────┘
```

- **Camera thread** continuously grabs frames and always hands the **newest** one to the engine, dropping stale frames so latency never builds up.
- **Engine thread** handles mirroring, inference, recognition, tracking and state; it publishes an immutable `EngineSnapshot` (preview frame, overlays, gesture, cursor state, FPS, error message).
- **Action worker** executes OS actions on a separate thread so slow calls (e.g. screenshots) never stall camera processing.
- **Qt UI thread** only reads snapshots on a 33 ms timer and paints — it never blocks on the camera or on input calls.

### 2. Palm-centre cursor pipeline

Cursor positioning is derived **only** from the palm, using landmarks `(0, 5, 9, 13, 17)`:

```
palm_centre = 0.30·wrist + 0.15·index_MCP + 0.20·middle_MCP + 0.18·ring_MCP + 0.17·pinky_MCP
```

Per frame, when a cursor activation gesture is held:

1. **One Euro filter** (Casiez et al., 2012) smooths the normalized palm coordinates. The *Smoothing* slider sets the filter's minimum cutoff and speed coefficient — heavy jitter reduction at rest, automatic responsiveness during fast movement.
2. **Region mapping** maps a configurable central camera rectangle (default: 12 % left/right, 14 % top, 12 % bottom margins) onto the full screen, so screen edges are reachable without leaving the camera frame.
3. **Sensitivity gain** scales travel around the screen centre (1.0 = edge-to-edge; higher values need less hand movement), then the position is clamped to the screen.
4. **Jump limiter** caps single-step travel to `jump_limit_px` (default 220 px per 1/30 s, scaled by actual frame time), preventing misdetections from teleporting the cursor.
5. **Fresh acquisition** resets filter history on activation, release, controlling-hand switch, or after the hand has been lost for more than 0.4 s, so the first cursor position is always where the palm actually is.

Left and right hands maintain independent filter state. The cursor is active only while holding **Index Finger**, **Thumb + Index Pinch**, or **Index + Middle together**; releasing the pose leaves the cursor where it was. Two choices exist for the controlling hand: *Either* (default), *Right*, or *Left*.

### 3. Geometric gesture recognition

Recognition is a deterministic, explainable classifier built on **scale- and position-invariant geometry** (no second ML model). For each hand:

- Landmarks are converted to **aspect-corrected** coordinates; the palm centre and **palm radius** (mean centre-to-knuckle distance) are computed.
- Each finger is *extended* when its **fingertip reach from the palm centre** exceeds a palm-radius ratio (1.9 for fingers, 1.55 for the thumb) **and** its joint angles are open (PIP ≥ 135°, DIP ≥ 125°; thumb IP ≥ 110°).
- The **pinch ratio** = thumb-tip-to-index-tip distance ÷ palm radius (≤ 0.55 means touching).
- **Finger spread** = angle between the index/middle or index/pinky direction vectors.

The classifier then applies a priority cascade:

1. **Pinch family** — pinch ratio low → *OK Sign* if the other three fingers are extended, *Pinch* if at most one is extended.
2. **Rock** — index + pinky extended, middle + ring curled.
3. **Thumb-only family** — only the thumb extended → *Thumbs Up / Down / Left / Right* from the thumb's MCP-to-tip direction.
4. **Four fingers + thumb** — *Five Fingers* if index-to-pinky spread ≥ 28°, otherwise *Open Palm*.
5. **Four fingers, thumb folded** — *Four Fingers*.
6. **Three fingers** (index + middle + ring) — *Three Fingers*.
7. **Two fingers** (index + middle) — *Peace* if index-to-middle spread ≥ 12°, otherwise *Right Click* pose.
8. **One finger** (index) — *Index Finger*.
9. **No fingers extended** — *Closed Fist*.

The five recognition thresholds (`pinch_ratio`, `finger_reach`, `thumb_reach`, `five_spread_deg`, `peace_spread_deg`) are configurable through `settings.json`. A confidence-independent, frame-to-frame pose history drives **swipe detection** and **two-hand zoom** on the shared landmarks.

### 4. Swipe detection

While the pose is an open hand (*Open Palm* or *Five Fingers*), the palm centre is streamed into a sliding-window detector. A swipe fires when the palm travels at least **16 % of the frame width** in the dominant horizontal direction within a **220 ms** window with limited vertical drift (≤ 16 %), subject to a **700 ms** cooldown:

- **Swipe right** → next action (`Alt + →`)
- **Swipe left** → previous action (`Alt + ←`)

When a swipe fires, the open-palm/five-fingers action is **suppressed until the pose changes**, so a swipe never also triggers play/pause or show-desktop.

### 5. Two-hand pinch zoom

When both detected hands are classified as *Pinch*, the engine enters **two-hand zoom mode**:

- The zoom metric is the distance between the two pinch points (midpoints of thumb and index tips).
- The distance is smoothed and accumulated; every `zoom_step` (default 0.018) emits a zoom increment — moving hands apart zooms in, together zooms out.
- Each step is executed as `Ctrl` held + mouse-wheel scroll + `Ctrl` released, throttled to one step per 70 ms.
- In this mode the single-hand state machine receives `"none"` and cursor movement is disabled, so the zoom gesture never fires stray left clicks.

### 6. Timing, debounce and action execution

- **Hold duration** (default 120 ms) — a pose must be stable before it triggers, filtering out transient shapes while moving between gestures.
- **Cooldown** (default 450 ms) — minimum gap before the same gesture can fire again after release and re-formation.
- **One-shot actions** fire once per held pose. **Continuous actions** repeat while held: scroll every 110 ms, volume every 180 ms, zoom every 70 ms.
- **Action mapping** — every gesture can be enabled/disabled and remapped to any of 23 actions (click, right click, double click, scroll, zoom, media keys, mute, volume, Enter, F11, Win+D, Win+←/→, Alt+←/→, screenshot, cursor mode, disabled).
- **Persistence** — settings are stored in `settings.json`, deep-merged with defaults on load, validated (unknown actions fall back to defaults), and written atomically so a corrupt file never breaks startup.

### 7. Gesture vocabulary

| Gesture | Pose | Default action |
| --- | --- | --- |
| Open Palm | Four fingers extended together + thumb out | Play / pause media |
| Closed Fist | All five digits curled | Stop / pause media |
| Index Finger | Only index extended | Activate palm-centre cursor |
| Thumb + Index Pinch | Thumb and index tips touching, others curled | Left click |
| Index + Middle (together) | Index + middle extended close together | Right click |
| Three Fingers | Index, middle, ring extended | Scroll up (continuous) |
| Four Fingers | Four fingers extended, thumb folded | Scroll down (continuous) |
| Thumbs Up | Only thumb extended, pointing up | Volume up (continuous) |
| Thumbs Down | Only thumb extended, pointing down | Volume down (continuous) |
| Peace Sign | Index + middle extended in a V (≥ 12°) | Screenshot |
| Swipe Left | Open hand swept left quickly | Previous action (`Alt + ←`) |
| Swipe Right | Open hand swept right quickly | Next action (`Alt + →`) |
| OK Sign | Thumb–index ring, other three fingers extended | Enter |
| Rock Sign | Index + pinky extended, middle + ring curled | Toggle full screen (`F11`) |
| Five Fingers | All five digits extended and splayed (≥ 28°) | Show desktop (`Win + D`) |
| Two-Hand Pinch | Pinch with both hands, move apart / together | Zoom in / out (`Ctrl` + scroll) |
| Thumb Left | Only thumb extended, pointing left | Snap window left (`Win + ←`) |
| Thumb Right | Only thumb extended, pointing right | Snap window right (`Win + →`) |

---

## 💡 Key Insights

1. **The palm is a far better cursor anchor than the fingertip.** Fingers articulate constantly while the palm stays comparatively still. Anchoring coordinates to the wrist-and-knuckle centroid removes most of the jitter at its source, before any filtering is even applied.
2. **Geometry beats a second machine-learning model here.** Reach and angle features normalised by palm radius are invariant to hand size, distance and position in frame. The classifier needs zero training data, produces explainable decisions and costs almost no CPU — leaving the full frame budget to MediaPipe.
3. **Some poses are inherently ambiguous, so disambiguate explicitly.** Peace vs. right click is decided by index–middle spread (12°), and open palm vs. five fingers by index–pinky spread (28°). Making these thresholds configurable turns a fuzzy intuition into a tunable, documented rule.
4. **Separate *where* from *when*.** Cursor movement is gated on holding an activation gesture (index, pinch, or two-finger pose). This single design decision prevents accidental pointer drift during every other gesture and makes clicks land exactly where the user aims.
5. **Adaptive smoothing outperforms fixed smoothing.** A fixed low-pass filter forces a trade-off between shaky-at-rest and sluggish-in-motion. The One Euro filter stays heavy at low speeds and opens up automatically during fast movement.
6. **Fresh acquisition and a jump limiter protect against state drag.** Carrying old filter history across a release, a hand switch or a brief loss of tracking makes the cursor lag toward stale positions. Resetting on fresh acquisition and capping per-step travel makes re-engagement feel instant and safe.
7. **Composite gestures need suppression rules.** A swipe starts from an open hand, which is also the play/pause gesture. Suppressing the open-hand action until the pose changes is what makes both gestures coexist cleanly. The same idea gates single-hand actions during two-hand zoom.
8. **Recognition correctness must not depend on tracking tuning.** Because the recogniser and cursor tracker consume the same landmarks independently, users can adjust smoothing, sensitivity or margins without retraining their muscle memory for gestures.
9. **Threading plus immutable snapshots keeps the UI responsive.** Camera capture, inference, action execution and painting live on separate threads and communicate through the newest frame and read-only snapshots — the window stays fluid even when an action (like grabbing a screenshot) is slow.
10. **Graceful failure is a feature.** A busy camera, an unplugged webcam, a missing model file or a failing action each produce a clear on-screen state and release their resources instead of crashing or leaving the camera locked.

---

## 🖥️ Dashboard / Model / Output

### Dashboard

The PySide6 desktop interface has four pages, reachable from the left sidebar. It uses a custom dark theme with custom-painted widgets and shows the controller status at all times.

**Dashboard** — live annotated preview (skeleton, palm centre, cursor target, LIVE/FPS and camera chips, current gesture pill), active gesture, cursor mode and position, processing/camera FPS, hands detected, quick sensitivity/smoothing sliders, and a recent-activity feed.

![Palm Control Dashboard](docs/dashboard.png)

**Gestures** — hold-duration and cooldown sliders, plus the full gesture library where each of the 18 gestures can be toggled and remapped to any action, with a one-click reset to defaults.

![Palm Control Gestures page](docs/gestures.png)

**Tracking** — camera device, resolution and frame rate (applied live, restarting the camera automatically if running), mirror preview, cursor enable, controlling hand, sensitivity, smoothing, maximum cursor travel, screen-mapping margins, swipe-detection tuning and preview-overlay options.

![Palm Control Tracking page](docs/tracking.png)

**Activity** — session log of every executed or failed action with gesture, action name, status and timing, plus executed/failed counters and a clear-history button.

![Palm Control Activity page](docs/activity.png)

### Model

| Aspect | Detail |
| --- | --- |
| Architecture | MediaPipe Hand Landmarker (Tasks API, VIDEO running mode) |
| Model file | `models/hand_landmarker.task` (~7.8 MB, float16) |
| Detections | Up to 2 hands, 21 landmarks each, handedness + confidence |
| Confidence thresholds | 0.6 for detection, presence and tracking (configurable in `settings.json`) |
| Device | CPU (no GPU required) |

### Outputs produced

| Output | Where |
| --- | --- |
| Cursor movement | Desktop pointer, mapped from palm centre |
| Mouse actions | Left click, right click, double click, vertical scroll |
| Keyboard / system actions | Media play-pause/stop/next/prev, volume up/down/mute, Enter, `F11`, `Win + D`, `Win + ←/→`, `Alt + ←/→` |
| Zoom | `Ctrl` + mouse wheel steps |
| Screenshots | `Screenshot_YYYYMMDD_HHMMSS.png` in `%USERPROFILE%\Pictures\PalmControl` (or a custom folder in `settings.json`) |
| Live preview | Annotated camera frame at ~30 FPS with gesture and palm overlays |
| Activity log | Executed / failed actions visible in the Activity page |

---

## 🚀 How to Run This Project?

### Prerequisites

- Windows 10 or 11 (64-bit) with a webcam
- **Python 3.11** recommended (3.10–3.12 supported; MediaPipe wheels are not yet available for 3.14/3.15)

### 1. Get the code

```bash
git clone https://github.com/<your-username>/palm-control.git
cd palm-control
```

### 2. Create an environment and install dependencies

**PowerShell / CMD**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Git Bash**

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

Dependencies: `mediapipe`, `opencv-python`, `numpy`, `PyAutoGUI`, `PySide6`, `Pillow`.

### 3. Check the model

`models/hand_landmarker.task` is included in the repository. If it is missing, it downloads automatically when the controller first starts, or run:

```bash
python hand_tracker.py --download
```

### 4. Launch

```bash
python main.py
```

or double-click **`run.bat`** on Windows (it prefers `py -3.11` and falls back to `python`).

### 5. Use it

1. Press **Start Controller** (top-right). The preview shows **LIVE** once frames are flowing.
2. Hold up ☝ **Index Finger** and move your hand — the cursor follows your **palm**.
3. While holding the cursor pose, **pinch** (thumb + index) to left-click, or extend **index + middle together** to right-click.
4. Try the remaining gestures from the table above; watch the **Activity** page to see actions fire.
5. Press **Stop Controller** (or close the window) to release the camera and stop all threads.

> The cursor only moves while you hold Index Finger, Thumb + Index Pinch, or Index + Middle. Release the pose and the cursor stays where it is.

### 6. Run the tests

```bash
python -m unittest discover -s tests -v
```

- 72 tests cover settings, palm-centre math, the One Euro filter, screen mapping, jump limiting, gesture classification, swipe/zoom detection, the hold/cooldown state machine, action dispatch, scripted-engine integration and the real webcam + MediaPipe pipeline.
- The tests use synthetic hands and recording mouse/keyboard backends, so they do not move your real cursor or press real keys. Real-camera tests are skipped automatically if no webcam is available. MediaPipe may print harmless INFO/WARNING lines about the CPU delegate to stderr.

### Project structure

```
palm-control/
├── main.py                  Entry point (QApplication, theme, main window)
├── dashboard.py             Sidebar + Dashboard / Gestures / Tracking / Activity pages
├── widgets.py               Toggle switch, stat cards, sliders, video preview, activity feed
├── theme.py                 Dark palette and Qt stylesheet
├── engine.py                Worker thread, snapshot, hold/cooldown state machine, overlays
├── camera.py                Threaded webcam capture with stale-frame dropping
├── hand_tracker.py          MediaPipe HandLandmarker wrapper + model downloader
├── palm_tracker.py          Palm centre, One Euro filter, screen mapping, jump limiter
├── gesture_recognition.py   Geometric classifier, swipe detector, zoom tracker
├── gesture_actions.py       Action dispatch + action worker
├── mouse_controller.py      PyAutoGUI mouse wrapper
├── keyboard_controller.py   PyAutoGUI keyboard wrapper
├── settings.py              Gesture/action catalogs, defaults, JSON settings store
├── models/
│   └── hand_landmarker.task MediaPipe hand-landmark model
├── docs/                    Dashboard screenshots used in this README
├── tests/
│   ├── synth.py             Synthetic hand-landmark generator
│   ├── test_core.py         Unit tests
│   └── test_engine.py       Engine integration + real pipeline tests
├── requirements.txt
├── run.bat
└── README.md
```

### Configuration

Settings persist in `settings.json` next to `main.py` (created on first change). Key options:

| Area | Options |
| --- | --- |
| Camera | `camera.index`, `width`, `height`, `fps`, `mirror` |
| Tracking | `enabled`, `hand` (`either` / `right` / `left`), `sensitivity`, `smoothing`, `jump_limit_px`, `lost_timeout_s`, `region` margins |
| Gestures | `hold_ms`, `cooldown_ms`, per-gesture `enabled` and `mapping`, recognition `thresholds`, `swipe` window/distance/cooldown |
| Actions | `scroll_clicks`, `zoom_step`, `screenshot_dir` |
| Recognition | `num_hands`, `min_detection_confidence`, `min_presence_confidence`, `min_tracking_confidence` |

### Troubleshooting

| Symptom | Fix |
| --- | --- |
| “Camera unavailable” | Close other apps using the camera, enable camera access in Windows privacy settings, or pick another **Camera device** index on the Tracking page. |
| Low FPS | Lower capture resolution/FPS on the Tracking page or improve lighting. |
| Cursor too fast/slow | Adjust **Sensitivity**, **Smoothing** or the screen-mapping margins on the Tracking page. |
| Gesture flickers or is missed | Keep the whole hand in frame, separate or fold fingers clearly, avoid strong backlight, and hold the pose for ~120 ms. |
| Media keys / Win shortcuts ignored | Some players do not respond to global media keys; if the target app runs as administrator, run Palm Control as administrator too. |
| Model download blocked | Manually download the [hand landmarker model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) and save it as `models/hand_landmarker.task`. |

---

## 📊 Results & Conclusion

### Results

| Metric / Check | Result |
| --- | --- |
| Automated test suite | **72 / 72 tests passing** (~17 s) |
| Real webcam + MediaPipe pipeline | Starts successfully (validated within a 15 s timeout) and runs at **~30 FPS** at 640 × 480 on CPU (observed 29–31 FPS) |
| Gesture classification | Every synthetic pose maps to the expected gesture; representative poses remain correctly classified across hand scales and frame positions |
| Ambiguity handling | Peace ↔ right click and open palm ↔ five fingers switch correctly when spread thresholds change |
| Palm cursor accuracy | With the palm stationary and the index finger swinging every frame, every cursor move equals the palm-centre mapping — zero fingertip influence |
| Cursor stability | Under 1 % screen-width palm jitter, mean per-frame cursor step stays below 14 px and max below 60 px, while jump limiter caps single-step travel |
| Click / gesture timing | Hold duration, one-shot behaviour and cooldown verified; pinch left-clicks respect ≥ 250 ms cooldown in the engine test |
| Two-hand zoom | Bidirectional zoom steps (in and out) with balanced `Ctrl` down/up pairs; zero stray single-hand clicks |
| Swipe handling | Swipe right fires next-action once and keeps the open-palm play/pause action suppressed while the pose is held |
| Disabled gesture & remapping | Disabled gesture produces no action; remapped gesture fires the custom action |
| Failure handling | Camera errors and missing-model errors surface in the UI message state; camera is released when tracking fails or Stop is pressed |
| Lifecycle | Stop returns promptly, threads exit, resources are released; Start → Stop → Start creates a fresh camera/tracker pair |
| UI responsiveness | Dashboard remains interactive while engine and camera run; live preview, FPS, hand and gesture readouts update continuously |

### Conclusion

Palm Control shows that a reliable touchless desktop controller does not require heavy models or cloud services. By anchoring the cursor to the palm's stable centroid, smoothing it with an adaptive One Euro filter and bounding jumps, the cursor becomes steady at rest and responsive in motion. By separating cursor activation from positioning and using an explainable geometric classifier with explicit disambiguation rules, 18 everyday gestures can coexist on one webcam without stepping on each other. The result is a polished, fully local Windows application with a live visual dashboard, configurable gesture mapping, clean shutdown behaviour and a 72-test automated suite.

**Future scope:** multi-monitor mapping, per-application gesture profiles, custom user-recorded gesture templates, additional two-hand gestures (rotate/pan), an optional tray icon with start/stop hotkey, and a packaged Windows installer.

---

## 👤 Author and Contact

| | |
| --- | --- |
| **Author** | |
| **GitHub** | |
| **LinkedIn** | |
| **Email** | |

If you find this project useful, consider giving it a ⭐ — and feel free to open an issue or reach out with feedback.
