"""Road hazard prototype: dashcam video in, annotated video + CSV of alerts out.

  pip install inference-sdk opencv-python
  export ROBOFLOW_API_KEY=your_key        (Windows: set ROBOFLOW_API_KEY=your_key)
  python road_hazard.py drive.mp4

Each analysed frame is one Roboflow API call (uses credits); --fps sets how many
per second of video. Prototype for recorded video only, NOT a safety system.
"""
import argparse, csv, os
from collections import deque
import cv2
import numpy as np

MODEL_ID = "coco/40"  # RF-DETR pretrained on COCO
CONFIDENCE = 0.4
VULNERABLE = {"person", "bicycle", "motorcycle", "dog"}
VEHICLES = {"car", "bus", "truck"}
OTHER = {"traffic light", "stop sign"}
# Driving path as fractions of the frame. Adjust to your camera.
PATH = np.array([[.42, .55], [.58, .55], [.90, 1.0], [.10, 1.0]], np.float32)
TOO_CLOSE_WIDTH = 0.30   # vehicle wider than 30% of the frame
GROWTH = 1.3             # vehicle ahead 30% wider than about 1 second ago
MIN_GROWTH_WIDTH = 0.08  # ignore growth of tiny, distant boxes
CONFIRM = 2              # analysed frames in a row before alerting


def is_own_hood(p, w, h):
    return (p["class"] in VEHICLES and p["width"] > .8 * w
            and p["y"] + p["height"] / 2 > .97 * h)


def in_path(p, w, h):
    foot = (float(p["x"] / w), float(min((p["y"] + p["height"] / 2) / h, .999)))
    return cv2.pointPolygonTest(PATH, foot, False) >= 0


def find_hazards(preds, w, h, t=0.0, history=None):
    """Return (kept predictions, [(prediction, reason)]). history: deque of (t, width)."""
    keep = [p for p in preds if p["class"] in VULNERABLE | VEHICLES | OTHER
            and not is_own_hood(p, w, h)]
    hazards, ahead = [], None
    for p in keep:
        if not in_path(p, w, h):
            continue
        if p["class"] in VULNERABLE:
            hazards.append((p, f"{p['class']} in path"))
        elif p["class"] in VEHICLES:
            if ahead is None or p["width"] > ahead["width"]:
                ahead = p
            if p["width"] / w > TOO_CLOSE_WIDTH:
                hazards.append((p, f"{p['class']} too close"))
    if history is not None:
        while history and t - history[0][0] > 1.25:
            history.popleft()
        if ahead is None:
            history.clear()
        else:
            cur = ahead["width"] / w
            if (history and t - history[0][0] >= .75 and cur > MIN_GROWTH_WIDTH
                    and cur / history[0][1] > GROWTH
                    and not any(p is ahead for p, _ in hazards)):
                hazards.append((ahead, f"closing fast on {ahead['class']}"))
            history.append((t, cur))
    return keep, hazards


def draw(frame, keep, hazards, alert):
    h, w = frame.shape[:2]
    s = max(w / 1280, .5)
    cv2.polylines(frame, [(PATH * [w, h]).astype(np.int32)], True, (0, 220, 255), max(1, int(2 * s)))
    reasons = {id(p): r for p, r in hazards}
    for p in keep:
        r = reasons.get(id(p))
        color = (0, 0, 255) if r else (80, 200, 80)
        x1, y1 = int(p["x"] - p["width"] / 2), int(p["y"] - p["height"] / 2)
        x2, y2 = int(p["x"] + p["width"] / 2), int(p["y"] + p["height"] / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(1, int(2 * s)))
        cv2.putText(frame, r or p["class"], (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .6 * s, color, max(1, int(2 * s)))
    if alert:
        cv2.rectangle(frame, (0, 0), (w, int(50 * s)), (0, 0, 255), -1)
        cv2.putText(frame, "DANGER: " + ", ".join(sorted({r for _, r in hazards})),
                    (int(12 * s), int(35 * s)), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), max(1, int(2 * s)))
    return frame


def make_client():
    from inference_sdk import InferenceHTTPClient, InferenceConfiguration
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY first.")
    client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=key)
    client.configure(InferenceConfiguration(confidence_threshold=CONFIDENCE))
    return client


def run(video, out, fps, client):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    src = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4))
    step = max(1, round(src / fps))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), src, (w, h))
    history, streak, n, alerts, calls = deque(), 0, 0, 0, 0
    keep, hazards, was = [], [], False
    with open(os.path.splitext(out)[0] + ".csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["time_s", "reason"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n % step == 0:
                preds = client.infer(frame, model_id=MODEL_ID)["predictions"]
                calls += 1
                keep, hazards = find_hazards(preds, w, h, n / src, history)
                streak = streak + 1 if hazards else 0
                alert = streak >= CONFIRM
                if alert and not was:
                    alerts += 1
                    log.writerow([f"{n / src:.1f}", "; ".join(sorted({r for _, r in hazards}))])
                was = alert
            writer.write(draw(frame, keep, hazards, was))
            n += 1
    cap.release(); writer.release()
    print(f"{n} frames, {calls} API calls, {alerts} alerts -> {out}")
    return alerts


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--out", default="hazards.mp4")
    a.add_argument("--fps", type=float, default=5, help="frames analysed per second")
    a = a.parse_args()
    run(a.video, a.out, a.fps, make_client())
