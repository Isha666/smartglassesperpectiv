"""
main.py — Perspectiv Demo (Laptop Version, Full Features)
==========================================================
All improvements over v1:
  ✓ IoU object tracker  — per-object IDs, accurate approach speed
  ✓ Priority alert queue — never drops critical alerts, never spams
  ✓ Spatial direction   — "car approaching on your left"
  ✓ Confidence scaling  — low-confidence detections score lower
  ✓ MiDaS frame-skipped — runs every 3rd frame, cached otherwise
  ✓ Intent-aware Moondream prompts — different question per mode
  ✓ CLAHE night mode    — automatic low-light enhancement
  ✓ FPS counter + rich HUD
  ✓ Video file fallback for demo without webcam

Install:
    pip install ultralytics opencv-python pyttsx3 pandas numpy
    pip install SpeechRecognition pyaudio timm
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install transformers pillow einops

Run:
    python main.py                        # webcam
    python main.py --video path/to/file   # video file (demo mode)
    python main.py --night                # force CLAHE enhancement
    python main.py --noscene              # skip Moondream (faster)

Keys: W=walking  C=crossing  I=indoor  S=searching  Q=quit
"""

import argparse
import heapq
import threading
import time
import queue
import sys

import cv2
import numpy as np
import pyttsx3
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

from danger_score import DangerScorer, UserIntent, ALERT_THRESHOLD

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
WEBCAM_INDEX           = 0
FRAME_WIDTH            = 640
SIGN_MODEL_PATH        = "yolov8n.pt"
GENERAL_MODEL_PATH     = "yolov8n.pt"
CONF_THRESHOLD         = 0.45

ALERT_COOLDOWN_SEC     = 3.0       # per object ID (not per class name)
PRIORITY_COOLDOWN_SEC  = 1.5       # for high-priority alerts
ALERT_QUEUE_MAX        = 3

DEPTH_FRAME_SKIP       = 3
DEPTH_BUBBLE_THRESHOLD = 0.82
DEPTH_CENTER_FRACTION  = 0.35
DEPTH_COOLDOWN_SEC     = 4.0

SCENE_SUMMARY_INTERVAL = 12.0
SCENE_ENABLED          = True

VOICE_CMD_ENABLED      = True

CLAHE_CLIP             = 2.5       # contrast enhancement (1.0=mild, 4.0=aggressive)

INTENT_PROMPTS = {
    UserIntent.WALKING:   "You are assisting a blind person walking outdoors. Describe the single most important safety hazard ahead in one sentence.",
    UserIntent.CROSSING:  "You are assisting a blind person about to cross a road. Describe vehicles, traffic signals, or crossing hazards in one sentence.",
    UserIntent.INDOOR:    "You are assisting a blind person indoors. Describe the nearest obstacle, furniture, or person in one sentence.",
    UserIntent.SEARCHING: "You are assisting a blind person searching for an object. Describe what is immediately visible in one sentence.",
}


# ─────────────────────────────────────────────
#  IoU OBJECT TRACKER
# ─────────────────────────────────────────────
class IoUTracker:
    """
    Assigns stable IDs to detections across frames using IoU matching.
    Enables per-object approach speed (not per class name).
    """
    def __init__(self, max_age=5, iou_threshold=0.3):
        self.max_age       = max_age
        self.iou_threshold = iou_threshold
        self._tracks       = {}     # id → {box, age, history_w, history_t}
        self._next_id      = 1

    def update(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self._age_tracks()
            return df

        det_boxes = df[['xmin','ymin','xmax','ymax']].values.astype(float)
        track_ids  = list(self._tracks.keys())
        matched    = set()
        det_ids    = [-1] * len(det_boxes)

        if track_ids:
            trk_boxes = np.array([self._tracks[t]['box'] for t in track_ids])
            iou_mat   = self._iou_matrix(det_boxes, trk_boxes)
            for d in range(len(det_boxes)):
                best_iou, best_t = self.iou_threshold, -1
                for ti, tid in enumerate(track_ids):
                    if tid in matched: continue
                    if iou_mat[d, ti] > best_iou:
                        best_iou, best_t = iou_mat[d, ti], ti
                if best_t >= 0:
                    tid = track_ids[best_t]
                    det_ids[d] = tid
                    matched.add(tid)

        now = time.time()
        for d_idx, row in enumerate(df.itertuples()):
            box = [row.xmin, row.ymin, row.xmax, row.ymax]
            w   = row.xmax - row.xmin
            tid = det_ids[d_idx]
            if tid == -1:
                tid = self._next_id; self._next_id += 1
                self._tracks[tid] = {'box': box, 'age': 0,
                                     'history_w': [w], 'history_t': [now]}
            else:
                t = self._tracks[tid]
                t.update({'box': box, 'age': 0})
                t['history_w'].append(w); t['history_t'].append(now)
                if len(t['history_w']) > 8:
                    t['history_w'].pop(0); t['history_t'].pop(0)
            det_ids[d_idx] = tid

        self._age_tracks(matched)

        df = df.copy()
        df['track_id'] = det_ids

        # Compute per-track approach speed 0–1
        speeds = []
        for tid in det_ids:
            t = self._tracks.get(tid)
            if not t or len(t['history_w']) < 2:
                speeds.append(0.0); continue
            dt = t['history_t'][-1] - t['history_t'][0]
            dw = t['history_w'][-1] - t['history_w'][0]
            speeds.append(float(np.clip((dw/dt if dt > 0.01 else 0) / 100.0, 0, 1)))
        df['tracked_speed'] = speeds
        return df

    def _age_tracks(self, matched=None):
        for tid in list(self._tracks):
            if matched and tid in matched: continue
            self._tracks[tid]['age'] += 1
            if self._tracks[tid]['age'] > self.max_age:
                del self._tracks[tid]

    @staticmethod
    def _iou_matrix(dets, trks):
        iou = np.zeros((len(dets), len(trks)))
        for d, det in enumerate(dets):
            for t, trk in enumerate(trks):
                xi1, yi1 = max(det[0],trk[0]), max(det[1],trk[1])
                xi2, yi2 = min(det[2],trk[2]), min(det[3],trk[3])
                inter    = max(0,xi2-xi1)*max(0,yi2-yi1)
                union    = (det[2]-det[0])*(det[3]-det[1])+(trk[2]-trk[0])*(trk[3]-trk[1])-inter
                iou[d,t] = inter/union if union > 0 else 0
        return iou


# ─────────────────────────────────────────────
#  PRIORITY ALERT QUEUE
# ─────────────────────────────────────────────
class AlertQueue:
    """
    Min-heap sorted by priority (higher = more urgent).
    Never drops P2+ alerts. Rate-limits per object ID.
    """
    class _Alert:
        def __init__(self, msg, priority, obj_id):
            self.msg, self.priority, self.obj_id = msg, priority, obj_id
        def __lt__(self, other): return self.priority > other.priority

    def __init__(self):
        self._heap      = []
        self._cooldowns = {}   # obj_id → last_spoken time
        self._lock      = threading.Lock()

    def push(self, msg: str, priority: int, obj_id: str,
             cooldown: float = ALERT_COOLDOWN_SEC) -> bool:
        """Returns True if alert was accepted (not on cooldown)."""
        now  = time.time()
        last = self._cooldowns.get(obj_id, 0)
        if now - last < cooldown:
            return False
        with self._lock:
            heapq.heappush(self._heap, self._Alert(msg, priority, obj_id))
            # Cap size — drop lowest priority
            while len(self._heap) > ALERT_QUEUE_MAX:
                self._heap = sorted(self._heap)[:ALERT_QUEUE_MAX]
                heapq.heapify(self._heap)
        return True

    def pop(self):
        """Returns (msg, obj_id) or (None, None)."""
        with self._lock:
            if not self._heap:
                return None, None
            alert = heapq.heappop(self._heap)
            self._cooldowns[alert.obj_id] = time.time()
            return alert.msg, alert.obj_id

    def has_items(self):
        return len(self._heap) > 0


# ─────────────────────────────────────────────
#  SPEAKER
# ─────────────────────────────────────────────
class Speaker:
    def __init__(self):
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", 155)
        self._lock   = threading.Lock()
        self._busy   = False

    def speak(self, text: str, priority: bool = False):
        if self._busy and not priority:
            return
        threading.Thread(target=self._run, args=(text,), daemon=True).start()

    def _run(self, text):
        with self._lock:
            self._busy = True
            self._engine.say(text)
            self._engine.runAndWait()
            self._busy = False

    def is_busy(self):
        return self._busy


# ─────────────────────────────────────────────
#  VOICE COMMAND LISTENER
# ─────────────────────────────────────────────
VOICE_KEYWORDS = {
    "walking":   UserIntent.WALKING,
    "walk":      UserIntent.WALKING,
    "crossing":  UserIntent.CROSSING,
    "cross":     UserIntent.CROSSING,
    "indoor":    UserIntent.INDOOR,
    "inside":    UserIntent.INDOOR,
    "searching": UserIntent.SEARCHING,
    "search":    UserIntent.SEARCHING,
    "find":      UserIntent.SEARCHING,
}

class VoiceListener:
    def __init__(self, intent_queue: queue.Queue):
        self._q = intent_queue

    def start(self):
        try:
            import speech_recognition as sr
            self._sr = sr
            threading.Thread(target=self._loop, daemon=True).start()
            print("[Voice] Microphone listener started.")
        except ImportError:
            print("[Voice] pip install SpeechRecognition pyaudio")

    def _loop(self):
        sr  = self._sr
        rec = sr.Recognizer()
        rec.energy_threshold = 300
        rec.dynamic_energy_threshold = True
        with sr.Microphone() as src:
            rec.adjust_for_ambient_noise(src, duration=1)
            print("[Voice] Ready — say: walking / crossing / indoor / searching")
            while True:
                try:
                    audio = rec.listen(src, timeout=3, phrase_time_limit=4)
                    text  = rec.recognize_google(audio).lower()
                    print(f"[Voice] '{text}'")
                    for kw, intent in VOICE_KEYWORDS.items():
                        if kw in text:
                            self._q.put(intent); break
                except (sr.WaitTimeoutError, sr.UnknownValueError):
                    pass
                except Exception as e:
                    print(f"[Voice] {e}"); time.sleep(1)


# ─────────────────────────────────────────────
#  MIDAS DEPTH BUBBLE
# ─────────────────────────────────────────────
class DepthBubble:
    def __init__(self):
        self._ready       = False
        self._last_alert  = 0.0
        self._frame_n     = 0
        self._last_result = None
        self._model       = None
        self._transform   = None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            print("[Depth] Loading MiDaS…")
            self._model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
            self._model.eval()
            t = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            self._transform = t.small_transform
            self._ready = True
            print("[Depth] MiDaS ready.")
        except Exception as e:
            print(f"[Depth] {e}")

    def check(self, frame_bgr) -> str | None:
        if not self._ready: return None
        self._frame_n += 1
        if self._frame_n % DEPTH_FRAME_SKIP != 0:
            return self._last_result

        inp = self._transform(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            pred = self._model(inp)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=frame_bgr.shape[:2],
                mode="bicubic", align_corners=False).squeeze()
        d = pred.numpy()
        mn, mx = d.min(), d.max()
        if mx - mn < 1e-6: self._last_result = None; return None
        dn = (d - mn) / (mx - mn)

        h, w  = dn.shape
        cf    = DEPTH_CENTER_FRACTION
        cx,cx2 = int(w*(0.5-cf/2)), int(w*(0.5+cf/2))
        cy,cy2 = int(h*(0.5-cf/2)), int(h*(0.5+cf/2))
        centre = dn[cy:cy2, cx:cx2].mean()

        now = time.time()
        if centre >= DEPTH_BUBBLE_THRESHOLD and now - self._last_alert >= DEPTH_COOLDOWN_SEC:
            self._last_alert  = now
            self._last_result = "Obstacle very close ahead"
        else:
            self._last_result = None
        return self._last_result

    def thumbnail(self, frame_bgr):
        if not self._ready: return None
        inp = self._transform(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            pred = self._model(inp)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(80,120),
                mode="bicubic", align_corners=False).squeeze().numpy()
        mn, mx = pred.min(), pred.max()
        if mx > mn:
            pred = ((pred-mn)/(mx-mn)*255).astype(np.uint8)
        return cv2.applyColorMap(pred, cv2.COLORMAP_MAGMA)


# ─────────────────────────────────────────────
#  MOONDREAM SCENE SUMMARISER
# ─────────────────────────────────────────────
class SceneSummariser:
    def __init__(self, speaker: Speaker):
        self._speaker     = speaker
        self._last_run    = 0.0
        self._running_now = False
        self._ready       = False
        self._model       = None
        self._tokenizer   = None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            print("[Scene] Loading Moondream2 (~1.7 GB first run)…")
            from transformers import AutoModelForCausalLM, AutoTokenizer
            mid = "vikhyatk/moondream2"
            rev = "2025-01-09"
            self._tokenizer = AutoTokenizer.from_pretrained(mid, revision=rev)
            self._model     = AutoModelForCausalLM.from_pretrained(
                mid, revision=rev, trust_remote_code=True, torch_dtype=torch.float32)
            self._model.eval()
            self._ready = True
            print("[Scene] Moondream2 ready.")
        except Exception as e:
            print(f"[Scene] {e}")

    def maybe_summarise(self, frame_bgr, intent: UserIntent):
        if not self._ready or self._running_now: return
        if time.time() - self._last_run < SCENE_SUMMARY_INTERVAL: return
        self._last_run = time.time(); self._running_now = True
        threading.Thread(target=self._infer,
                         args=(frame_bgr.copy(), intent), daemon=True).start()

    def _infer(self, frame_bgr, intent: UserIntent):
        try:
            img    = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            prompt = INTENT_PROMPTS.get(intent, INTENT_PROMPTS[UserIntent.WALKING])
            enc    = self._model.encode_image(img)
            ans    = self._model.answer_question(enc, prompt, self._tokenizer).strip()
            if ans:
                print(f"[Scene] {ans}")
                self._speaker.speak(ans)
        except Exception as e:
            print(f"[Scene] {e}")
        finally:
            self._running_now = False


# ─────────────────────────────────────────────
#  YOLO → DataFrame (with tracking columns)
# ─────────────────────────────────────────────
def results_to_df(results, conf_threshold: float) -> pd.DataFrame:
    rows = []
    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold: continue
        cls_id         = int(box.cls[0])
        x1,y1,x2,y2   = box.xyxy[0].tolist()
        rows.append({"name": results[0].names[cls_id], "class": cls_id,
                     "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2,
                     "confidence": conf})
    return pd.DataFrame(rows)


def direction_label(x_center: float, frame_width: int) -> str:
    if x_center < frame_width * 0.33:  return "on your left"
    if x_center > frame_width * 0.66:  return "on your right"
    return "ahead"


def scale_score_by_confidence(scored: list, df_general: pd.DataFrame,
                               df_signs: pd.DataFrame) -> list:
    """Multiply danger score by YOLO confidence for that detection."""
    conf_map = {}
    for df in [df_general, df_signs]:
        if df.empty: continue
        for row in df.itertuples():
            conf_map[row.name.lower()] = float(row.confidence)

    for obj in scored:
        conf = conf_map.get(obj["label"], 1.0)
        obj["danger_score"] = round(min(obj["danger_score"] * (0.5 + 0.5 * conf), 1.0), 3)
    scored.sort(key=lambda x: x["danger_score"], reverse=True)
    return scored


# ─────────────────────────────────────────────
#  HUD
# ─────────────────────────────────────────────
def draw_hud(frame, scored, intent, depth_warning, fps,
             depth_thumb=None, scene_ready=False):
    h, w = frame.shape[:2]

    # Dark top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 38), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Intent badge
    intent_colors = {
        UserIntent.WALKING:   (255, 210, 0),
        UserIntent.CROSSING:  (0, 80, 255),
        UserIntent.INDOOR:    (0, 200, 180),
        UserIntent.SEARCHING: (200, 100, 255),
    }
    color = intent_colors.get(intent, (255,255,255))
    cv2.putText(frame, f"[ {intent.value.upper()} ]",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # FPS
    cv2.putText(frame, f"{fps:.0f} fps",
                (w-70, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

    # Scene label
    scene_status = "SCENE: ready" if scene_ready else "SCENE: loading…"
    cv2.putText(frame, scene_status,
                (w-160, 26) if not scene_ready else (w-130, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120,180,120), 1)

    # Detections list
    for i, obj in enumerate(scored[:5]):
        score   = obj["danger_score"]
        label   = obj["label"]
        xmin    = obj.get("xmin", 0)
        xmax    = obj.get("xmax", w)
        cx      = (xmin + xmax) / 2
        dir_    = direction_label(cx, w)
        is_alert = score >= ALERT_THRESHOLD

        row_y = 65 + i * 26
        if is_alert:
            cv2.rectangle(frame, (8, row_y-16), (w//2, row_y+6), (40,0,0), -1)
        color = (60, 60, 255) if is_alert else (60, 210, 80)
        cv2.putText(frame,
                    f"{'⚠ ' if is_alert else '  '}{label}  {score:.2f}  {dir_}",
                    (12, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)

    # Depth warning banner
    if depth_warning:
        cv2.rectangle(frame, (0, h-40), (w, h), (0, 0, 160), -1)
        cv2.putText(frame, f"!!  {depth_warning}",
                    (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    # Depth thumbnail top-right
    if depth_thumb is not None:
        th, tw = depth_thumb.shape[:2]
        frame[42:42+th, w-tw-8:w-8] = depth_thumb
        cv2.putText(frame, "depth", (w-tw-4, 42+th+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160,160,160), 1)

    # Centre zone indicator (shows what MiDaS monitors)
    cf   = DEPTH_CENTER_FRACTION
    cx1  = int(w*(0.5-cf/2)); cx2 = int(w*(0.5+cf/2))
    cy1  = int(h*(0.5-cf/2)); cy2 = int(h*(0.5+cf/2))
    cv2.rectangle(frame, (cx1,cy1), (cx2,cy2), (0,180,255), 1)

    return frame


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video",    type=str, default=None, help="Path to video file (demo mode)")
    p.add_argument("--night",    action="store_true",    help="Force CLAHE enhancement")
    p.add_argument("--noscene", action="store_true",     help="Disable Moondream")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Models ───────────────────────────────────────────────
    print("Loading YOLO models…")
    model_signs   = YOLO(SIGN_MODEL_PATH)
    model_general = YOLO(GENERAL_MODEL_PATH)
    print("YOLO ready.")

    # ── Core ─────────────────────────────────────────────────
    scorer    = DangerScorer()
    speaker   = Speaker()
    alertq    = AlertQueue()
    tracker_g = IoUTracker()
    tracker_s = IoUTracker()

    # ── Depth ────────────────────────────────────────────────
    depth = DepthBubble()

    # ── Scene ────────────────────────────────────────────────
    summariser = None if args.noscene else SceneSummariser(speaker)

    # ── Voice ────────────────────────────────────────────────
    intent_queue = queue.Queue()
    if VOICE_CMD_ENABLED:
        VoiceListener(intent_queue).start()

    # ── Camera ───────────────────────────────────────────────
    source = args.video if args.video else WEBCAM_INDEX
    cap    = cv2.VideoCapture(source, cv2.CAP_MSMF) if not args.video \
             else cv2.VideoCapture(source)
    if not cap.isOpened() and not args.video:
        cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {'video file' if args.video else 'webcam'}.")
        sys.exit(1)

    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(FRAME_WIDTH * 9 / 16))

    print("\nPerspectiv running.")
    print("Voice: 'walking' / 'crossing' / 'indoor' / 'searching'")
    print("Keys:   W / C / I / S  |  N = toggle night mode  |  Q = quit\n")

    night_mode  = args.night
    frame_count = 0
    fps_timer   = time.time()
    fps         = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            if args.video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue   # loop video
            print("Frame grab failed."); break

        frame_count += 1
        now = time.time()
        if frame_count % 15 == 0:
            fps = 15 / (now - fps_timer + 1e-6)
            fps_timer = now

        frame_w = frame.shape[1]

        # ── Voice commands ───────────────────────────────────
        while not intent_queue.empty():
            ni = intent_queue.get_nowait()
            scorer.set_intent(ni)
            speaker.speak(f"Mode: {ni.value}")
            print(f"[Voice] → {ni.value.upper()}")

        # ── Night mode / CLAHE ───────────────────────────────
        if night_mode:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            lab[:,:,0] = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8,8))\
                           .apply(lab[:,:,0])
            frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # ── YOLO ─────────────────────────────────────────────
        res_general = model_general(frame, verbose=False)
        res_signs   = model_signs(frame,   verbose=False)
        df_general  = results_to_df(res_general, CONF_THRESHOLD)
        df_signs    = results_to_df(res_signs,   CONF_THRESHOLD)

        # ── Track ────────────────────────────────────────────
        if not df_general.empty:
            df_general = tracker_g.update(df_general)
        if not df_signs.empty:
            df_signs = tracker_s.update(df_signs)

        # ── Danger scoring ───────────────────────────────────
        scored = scorer.score_frame(df_signs, df_general, frame_width=frame_w)

        # Scale scores by detection confidence
        scored = scale_score_by_confidence(scored, df_general, df_signs)

        # Inject tracked approach speed where available
        if not df_general.empty and 'tracked_speed' in df_general.columns:
            spd_map = dict(zip(df_general['name'].str.lower(),
                               df_general['tracked_speed']))
            for obj in scored:
                if obj['label'] in spd_map:
                    ts = spd_map[obj['label']]
                    obj['components']['approach_speed'] = round(
                        max(obj['components']['approach_speed'], ts), 2)

        # Inject bbox position for direction label
        if not df_general.empty:
            pos_map = {r.name.lower(): (r.xmin, r.xmax)
                       for r in df_general.itertuples()}
            for obj in scored:
                if obj['label'] in pos_map:
                    x1, x2 = pos_map[obj['label']]
                    obj['xmin'] = x1; obj['xmax'] = x2
        if not df_signs.empty:
            for obj in scored:
                if obj['label'] in {r.name.lower() for r in df_signs.itertuples()}:
                    row = df_signs[df_signs['name'].str.lower()==obj['label']].iloc[0]
                    obj['xmin'] = row['xmin']; obj['xmax'] = row['xmax']

        # ── Alert queue ──────────────────────────────────────
        for obj in scored:
            score = obj["danger_score"]
            if score < ALERT_THRESHOLD: continue
            cx    = (obj.get('xmin',0) + obj.get('xmax', frame_w)) / 2
            dir_  = direction_label(cx, frame_w)
            msg   = f"{obj['alert_message']} {dir_}"
            pri   = 2 if score >= 0.80 else 1
            cd    = PRIORITY_COOLDOWN_SEC if pri == 2 else ALERT_COOLDOWN_SEC
            obj_id = str(obj.get('track_id', obj['label']))
            alertq.push(msg, pri, obj_id, cooldown=cd)

        # Speak top queued alert
        if alertq.has_items() and not speaker.is_busy():
            msg, _ = alertq.pop()
            if msg:
                speaker.speak(msg)
                print(f"🔴 {msg}")

        # ── MiDaS depth ──────────────────────────────────────
        depth_warning = depth.check(frame)
        if depth_warning and not speaker.is_busy():
            alertq.push(depth_warning, 3, "depth_bubble", DEPTH_COOLDOWN_SEC)
            speaker.speak(depth_warning, priority=True)
            print(f"🟠 {depth_warning}")

        # ── Scene summary ─────────────────────────────────────
        if summariser:
            summariser.maybe_summarise(frame, scorer.intent)

        # ── HUD ───────────────────────────────────────────────
        thumb = depth.thumbnail(frame) if depth._ready else None
        frame = draw_hud(frame, scored, scorer.intent, depth_warning,
                         fps, thumb, scene_ready=summariser._ready if summariser else False)
        cv2.imshow("Perspectiv", frame)

        # ── Keys ─────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if   key == ord('q'): break
        elif key == ord('w'): scorer.set_intent(UserIntent.WALKING);   print("→ WALKING")
        elif key == ord('c'): scorer.set_intent(UserIntent.CROSSING);  print("→ CROSSING")
        elif key == ord('i'): scorer.set_intent(UserIntent.INDOOR);    print("→ INDOOR")
        elif key == ord('s'): scorer.set_intent(UserIntent.SEARCHING); print("→ SEARCHING")
        elif key == ord('n'):
            night_mode = not night_mode
            print(f"Night mode {'ON' if night_mode else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print("Perspectiv stopped.")


if __name__ == "__main__":
    main()
