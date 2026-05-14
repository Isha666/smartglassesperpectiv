"""
main.py — Perspectiv Assistive Navigation System
=================================================
Runs YOLO object detection on a live webcam feed and speaks
danger alerts using pyttsx3 (offline TTS).

Requirements:
    pip install ultralytics opencv-python pyttsx3 pandas numpy

Usage:
    python main.py

Controls:
    Q         — quit
    W         — set intent: WALKING (default)
    C         — set intent: CROSSING (vehicles x1.5)
    I         — set intent: INDOOR   (obstacles amplified)
    S         — set intent: SEARCHING
"""

import threading
import time
import cv2
import pyttsx3
import pandas as pd
from ultralytics import YOLO
from danger_score import DangerScorer, UserIntent, ALERT_THRESHOLD

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
WEBCAM_INDEX        = 0          # change if your webcam isn't device 0
FRAME_WIDTH         = 640        # resize each frame to this width
SIGN_MODEL_PATH     = "best.pt"  # your custom sign detector
GENERAL_MODEL_PATH  = "yolov8n.pt"  # downloads automatically on first run
ALERT_COOLDOWN_SEC  = 3.0        # min seconds between repeat alerts for same label
CONF_THRESHOLD      = 0.45       # minimum YOLO confidence to act on

# ─────────────────────────────────────────────
#  TTS  (runs in background thread so it never
#        blocks the camera loop)
# ─────────────────────────────────────────────
class Speaker:
    def __init__(self):
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", 160)   # words per minute
        self._lock   = threading.Lock()
        self._busy   = False

    def speak(self, text: str):
        """Non-blocking speak — drops the phrase if already talking."""
        if self._busy:
            return
        def _run():
            with self._lock:
                self._busy = True
                self._engine.say(text)
                self._engine.runAndWait()
                self._busy = False
        threading.Thread(target=_run, daemon=True).start()


# ─────────────────────────────────────────────
#  YOLO → DataFrame helper
# ─────────────────────────────────────────────
def results_to_df(results, conf_threshold: float) -> pd.DataFrame:
    """Convert ultralytics Results object to the DataFrame format DangerScorer expects."""
    rows = []
    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue
        cls_id = int(box.cls[0])
        name   = results[0].names[cls_id]
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        rows.append({
            "name":  name,
            "class": cls_id,
            "xmin":  x1, "ymin": y1,
            "xmax":  x2, "ymax": y2,
            "confidence": conf,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
#  DRAW overlay on frame
# ─────────────────────────────────────────────
def draw_overlay(frame, scored: list, intent: UserIntent):
    """Draw bounding-box-style text overlay for top detections."""
    h, w = frame.shape[:2]

    # Intent label top-left
    cv2.putText(frame, f"Intent: {intent.value.upper()}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    # Top 5 scored objects
    for i, obj in enumerate(scored[:5]):
        score = obj["danger_score"]
        label = obj["label"]
        msg   = obj["alert_message"]
        color = (0, 0, 255) if score >= ALERT_THRESHOLD else (0, 200, 0)
        text  = f"{label}: {score:.2f}  {msg}"
        cv2.putText(frame, text, (10, 65 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame


# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────
def main():
    print("Loading models…")
    model_signs   = YOLO(SIGN_MODEL_PATH)
    model_general = YOLO(GENERAL_MODEL_PATH)
    print("Models loaded.")

    scorer  = DangerScorer()
    speaker = Speaker()
    cap     = cv2.VideoCapture(WEBCAM_INDEX)

    if not cap.isOpened():
        print(f"ERROR: Could not open webcam (index {WEBCAM_INDEX}).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(FRAME_WIDTH * 9 / 16))

    last_alert_time: dict[str, float] = {}   # label → timestamp of last alert

    print("\nPerspectiv running. Press Q to quit.")
    print("Keys: W=walking  C=crossing  I=indoor  S=searching\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame_w = frame.shape[1]

        # ── Run YOLO ──────────────────────────
        res_signs   = model_signs(frame,   verbose=False)
        res_general = model_general(frame, verbose=False)

        df_signs   = results_to_df(res_signs,   CONF_THRESHOLD)
        df_general = results_to_df(res_general, CONF_THRESHOLD)

        # ── Score detections ──────────────────
        scored = scorer.score_frame(df_signs, df_general, frame_width=frame_w)

        # ── Speak top alert (with cooldown) ───
        if scored:
            top = scored[0]
            if top["danger_score"] >= ALERT_THRESHOLD:
                label = top["label"]
                now   = time.time()
                last  = last_alert_time.get(label, 0)
                if now - last >= ALERT_COOLDOWN_SEC:
                    speaker.speak(top["alert_message"])
                    last_alert_time[label] = now
                    print(f"🔴 ALERT: {top['alert_message']}  (score={top['danger_score']})")

        # ── Draw overlay & show ───────────────
        frame = draw_overlay(frame, scored, scorer.intent)
        cv2.imshow("Perspectiv", frame)

        # ── Key controls ──────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('w'):
            scorer.set_intent(UserIntent.WALKING)
            print("Intent → WALKING")
        elif key == ord('c'):
            scorer.set_intent(UserIntent.CROSSING)
            print("Intent → CROSSING")
        elif key == ord('i'):
            scorer.set_intent(UserIntent.INDOOR)
            print("Intent → INDOOR")
        elif key == ord('s'):
            scorer.set_intent(UserIntent.SEARCHING)
            print("Intent → SEARCHING")

    cap.release()
    cv2.destroyAllWindows()
    print("Perspectiv stopped.")


if __name__ == "__main__":
    main()
