"""
danger_score.py  —  Dynamic Attention Filter
=============================================
Drop-in module for the Perspectiv assistive navigation system.

HOW IT WORKS
------------
Every detected object gets a DangerScore (0.0 – 1.0) computed from:

  1. BASE_RISK        – inherent danger of the object class
  2. PROXIMITY        – how large the bounding box is (bigger = closer)
  3. APPROACH_SPEED   – how fast the object's width is growing frame-to-frame
  4. POSITION         – objects dead-center are more threatening than off to the side
  5. INTENT_CONTEXT   – user's declared intent shifts priorities
                        (e.g. "crossing" mode makes vehicles far more dangerous)
  6. SIGN_URGENCY     – stop/warning signs get a hard bonus

Final score = weighted sum, clamped to [0, 1].
Objects above ALERT_THRESHOLD get announced; others are silently tracked.

USAGE (inside your main loop)
------------------------------
    from danger_score import DangerScorer, UserIntent

    scorer = DangerScorer()
    scorer.set_intent(UserIntent.CROSSING)   # update via voice command

    # inside while loop:
    scored = scorer.score_frame(df_signs, df_general, frame_width=320)
    top = scored[0] if scored else None      # highest danger object

    if top and top['danger_score'] >= scorer.ALERT_THRESHOLD:
        speak(top['alert_message'])
        # set tone based on top['danger_score'] and top['mode']
"""

import time
import numpy as np
from enum import Enum


# ─────────────────────────────────────────────
#  USER INTENT  (set by voice command)
# ─────────────────────────────────────────────
class UserIntent(Enum):
    WALKING   = "walking"    # default — general outdoor navigation
    CROSSING  = "crossing"   # about to cross a road — vehicles = critical
    INDOOR    = "indoor"     # indoor search — obstacles and people matter most
    SEARCHING = "searching"  # looking for a specific object — low motion risk


# ─────────────────────────────────────────────
#  BASE RISK TABLE
#  How dangerous is this class by default?
#  Range 0.0 (harmless) → 1.0 (always critical)
# ─────────────────────────────────────────────
BASE_RISK = {
    # General YOLO classes
    "person":       0.55,
    "bicycle":      0.60,
    "car":          0.85,
    "motorbike":    0.80,
    "bus":          0.90,
    "truck":        0.90,
    "dog":          0.45,
    "chair":        0.30,
    "dining table": 0.25,
    "potted plant": 0.20,
    "bottle":       0.10,

    # Road signs  — urgency handled separately but give base risk too
    "stop":             0.95,
    "no entry":         0.95,
    "speed limit":      0.60,
    "traffic light":    0.75,
    "warning":          0.80,
    "pedestrian":       0.70,
    "roundabout":       0.65,
    "yield":            0.70,
    "school zone":      0.75,
}

# Signs that carry a hard urgency bonus regardless of size
URGENT_SIGNS = {"stop", "no entry", "warning", "no entry sign"}

# YOLO class IDs for vehicles and people
VEHICLE_IDS = {1, 2, 3, 5, 7}   # bicycle, car, motorbike, bus, truck
PERSON_ID   = {0}

# Intent → per-category multipliers
INTENT_MULTIPLIERS = {
    UserIntent.WALKING:  {"vehicle": 1.0, "person": 1.0, "sign": 1.0, "obstacle": 1.0},
    UserIntent.CROSSING: {"vehicle": 1.5, "person": 0.8, "sign": 1.3, "obstacle": 0.7},
    UserIntent.INDOOR:   {"vehicle": 0.3, "person": 1.1, "sign": 0.5, "obstacle": 1.4},
    UserIntent.SEARCHING:{"vehicle": 0.6, "person": 0.7, "sign": 0.6, "obstacle": 1.0},
}

# Score must exceed this to trigger an alert
ALERT_THRESHOLD = 0.55

# Weights for each factor (must sum to 1.0)
WEIGHTS = {
    "base_risk":      0.30,
    "proximity":      0.25,
    "approach_speed": 0.20,
    "position":       0.10,
    "intent":         0.15,   # this scales the whole score, see below
}


# ─────────────────────────────────────────────
#  DANGER SCORER
# ─────────────────────────────────────────────
class DangerScorer:
    ALERT_THRESHOLD = ALERT_THRESHOLD

    def __init__(self):
        self.intent         = UserIntent.WALKING
        self._history       = {}   # label → deque of recent widths for speed calc
        self._history_times = {}   # label → last timestamp
        self._max_history   = 6    # frames to keep per object

    # ── public API ────────────────────────────

    def set_intent(self, intent: UserIntent):
        self.intent = intent

    def score_frame(self, df_signs, df_general, frame_width: int = 320) -> list[dict]:
        """
        Score all detected objects and return a list sorted by danger_score DESC.

        Parameters
        ----------
        df_signs   : pandas DataFrame from model_signs (xyxy format)
        df_general : pandas DataFrame from model_general (xyxy format)
        frame_width: pixel width of the camera frame

        Returns
        -------
        List of dicts, highest danger first.  Each dict has:
            label, mode, danger_score, components, alert_message
        """
        results = []

        # --- signs ---
        if not df_signs.empty:
            df = df_signs.copy()
            df['w'] = df['xmax'] - df['xmin']
            for _, row in df.iterrows():
                entry = self._score_object(row, 'SIGN', frame_width)
                results.append(entry)

        # --- vehicles ---
        if not df_general.empty:
            vehicles = df_general[df_general['class'].isin(VEHICLE_IDS)].copy()
            for _, row in vehicles.iterrows():
                row['w'] = row['xmax'] - row['xmin']
                entry = self._score_object(row, 'VEHICLE', frame_width)
                results.append(entry)

            # --- people / obstacles ---
            others = df_general[~df_general['class'].isin(VEHICLE_IDS)].copy()
            for _, row in others.iterrows():
                row['w'] = row['xmax'] - row['xmin']
                mode = 'PERSON' if int(row['class']) in PERSON_ID else 'OBSTACLE'
                entry = self._score_object(row, mode, frame_width)
                results.append(entry)

        # Sort by danger score, highest first
        results.sort(key=lambda x: x['danger_score'], reverse=True)
        return results

    # ── internal scoring ──────────────────────

    def _score_object(self, row, mode: str, frame_width: int) -> dict:
        label    = str(row['name']).lower()
        width    = float(row['w'])
        x_center = float((row['xmin'] + row['xmax']) / 2)

        # 1. Base risk
        base = BASE_RISK.get(label, 0.35)

        # 2. Proximity  (bbox width as % of frame → 0..1)
        proximity = np.clip(width / frame_width, 0.0, 1.0)

        # 3. Approach speed  (change in width over recent frames)
        approach = self._compute_approach_speed(label, width)

        # 4. Lateral position penalty
        #    Objects near center of frame are directly ahead → more dangerous
        deviation = abs(x_center - frame_width / 2) / (frame_width / 2)  # 0=center,1=edge
        position  = 1.0 - deviation   # 1.0 if dead ahead, 0.0 if at edge

        # 5. Intent multiplier for this object category
        category   = self._get_category(mode, label)
        multiplier = INTENT_MULTIPLIERS[self.intent].get(category, 1.0)

        # 6. Sign urgency hard bonus
        sign_bonus = 0.25 if (mode == 'SIGN' and label in URGENT_SIGNS) else 0.0

        # Weighted combination
        raw_score = (
            WEIGHTS["base_risk"]      * base      +
            WEIGHTS["proximity"]      * proximity +
            WEIGHTS["approach_speed"] * approach  +
            WEIGHTS["position"]       * position
        )

        # Apply intent multiplier then add sign bonus
        final_score = np.clip(raw_score * multiplier + sign_bonus, 0.0, 1.0)

        # Build human-readable alert message
        alert_msg = self._build_alert(label, mode, final_score, approach)

        return {
            "label":         label,
            "mode":          mode,
            "danger_score":  round(final_score, 3),
            "alert_message": alert_msg,
            "components": {
                "base_risk":      round(base, 2),
                "proximity":      round(proximity, 2),
                "approach_speed": round(approach, 2),
                "position":       round(position, 2),
                "multiplier":     round(multiplier, 2),
                "sign_bonus":     round(sign_bonus, 2),
            }
        }

    def _compute_approach_speed(self, label: str, current_width: float) -> float:
        """
        Returns a 0..1 score representing how fast the object is growing.
        Uses a rolling window of recent widths.
        """
        now = time.time()

        if label not in self._history:
            self._history[label]       = []
            self._history_times[label] = []

        self._history[label].append(current_width)
        self._history_times[label].append(now)

        # Keep only recent N frames
        if len(self._history[label]) > self._max_history:
            self._history[label].pop(0)
            self._history_times[label].pop(0)

        widths = self._history[label]
        times  = self._history_times[label]

        if len(widths) < 2:
            return 0.0

        # Linear regression slope: pixels/second of growth
        dt = times[-1] - times[0]
        if dt < 0.01:
            return 0.0

        dw = widths[-1] - widths[0]
        growth_rate = dw / dt   # px/sec

        # Normalise: 0 px/s = 0.0,  100 px/s growth = 1.0
        speed_score = np.clip(growth_rate / 100.0, 0.0, 1.0)
        return speed_score

    def _get_category(self, mode: str, label: str) -> str:
        if mode == 'SIGN':                          return 'sign'
        if mode == 'VEHICLE':                       return 'vehicle'
        if mode == 'PERSON':                        return 'person'
        return 'obstacle'

    def _build_alert(self, label: str, mode: str, score: float, approach: float) -> str:
        """Generate a short, useful voice alert string."""
        if mode == 'SIGN':
            if label in URGENT_SIGNS:
                return f"Warning! {label} sign ahead"
            return f"{label} sign"

        urgency = ""
        if score >= 0.85:
            urgency = "Danger! "
        elif score >= 0.70:
            urgency = "Caution! "

        if approach > 0.5:
            motion = " approaching fast"
        elif approach > 0.2:
            motion = " approaching"
        else:
            motion = ""

        return f"{urgency}{label}{motion}"


# ─────────────────────────────────────────────
#  QUICK STANDALONE TEST
#  Run:  python danger_score.py
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd

    scorer = DangerScorer()

    # Simulate some detections
    df_signs = pd.DataFrame([
        {"name": "stop", "xmin": 100, "xmax": 180, "ymin": 50, "ymax": 130,
         "confidence": 0.91, "class": 0, "w": 80},
    ])

    df_general = pd.DataFrame([
        {"name": "car",    "xmin": 120, "xmax": 240, "ymin": 80, "ymax": 200,
         "confidence": 0.88, "class": 2, "w": 120},
        {"name": "person", "xmin": 10,  "xmax": 50,  "ymin": 60, "ymax": 200,
         "confidence": 0.75, "class": 0, "w": 40},
    ])

    print("=" * 55)
    print("INTENT: WALKING")
    print("=" * 55)
    results = scorer.score_frame(df_signs, df_general, frame_width=320)
    for r in results:
        flag = "🔴 ALERT" if r['danger_score'] >= ALERT_THRESHOLD else "🟢 safe "
        print(f"{flag}  [{r['mode']:8s}] {r['label']:15s}  score={r['danger_score']:.3f}  → \"{r['alert_message']}\"")
        print(f"         components: {r['components']}")
    print()

    print("=" * 55)
    print("INTENT: CROSSING  (vehicles get 1.5× boost)")
    print("=" * 55)
    scorer.set_intent(UserIntent.CROSSING)
    results = scorer.score_frame(df_signs, df_general, frame_width=320)
    for r in results:
        flag = "🔴 ALERT" if r['danger_score'] >= ALERT_THRESHOLD else "🟢 safe "
        print(f"{flag}  [{r['mode']:8s}] {r['label']:15s}  score={r['danger_score']:.3f}  → \"{r['alert_message']}\"")
    print()

    print("=" * 55)
    print("INTENT: INDOOR  (vehicles suppressed, obstacles amplified)")
    print("=" * 55)
    scorer.set_intent(UserIntent.INDOOR)
    results = scorer.score_frame(df_signs, df_general, frame_width=320)
    for r in results:
        flag = "🔴 ALERT" if r['danger_score'] >= ALERT_THRESHOLD else "🟢 safe "
        print(f"{flag}  [{r['mode']:8s}] {r['label']:15s}  score={r['danger_score']:.3f}  → \"{r['alert_message']}\"")
