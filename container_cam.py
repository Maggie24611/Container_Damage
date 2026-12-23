#!/usr/bin/env python3
"""Container spotter: OpenCV + onnxruntime + one ONNX file, no PyTorch needed.

Scores each frame with CLIP (ViT-B-32, laion2b weights), a model that rates how
well an image matches a text description. The frame and four overlapping
3/4-size crops are compared against "a photo of a shipping container" and a
list of everyday decoys (person, office, phone, car...). If a container prompt
wins for a few frames in a row, the full frame is saved.

Files next to this script:
  container_clip.onnx  CLIP image encoder, int8 (exported once with open_clip, 89 MB)
  container_text.npy   embeddings of the PROMPTS below, in the same order

    python container_cam.py               # laptop camera
    python container_cam.py --source 1    # other camera, video file or rtsp:// url
    python container_cam.py --no-display  # headless server
    python container_cam.py --test a.jpg b.jpg   # print container score per image

Keys in the window: q = quit, s = save current frame.
"""
import argparse
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
PROMPTS = [  # first N_POS are container prompts; changing these means re-exporting container_text.npy
    "a photo of a shipping container", "a photo of cargo containers",
    "a photo of a red metal shipping container",
    "a photo of a person", "a photo of an office", "a photo of a person holding a phone",
    "a photo of a phone", "a photo of a room", "a photo of a car", "a photo of a truck",
    "a photo of a building", "a photo of text", "a photo of a cardboard box",
    "a photo of a shirt", "a photo of a helicopter", "a photo of a train",
]
N_POS = 3
THRESH = 0.3       # container probability needed; negatives tested at ~0.00, real containers 0.4-1.0
CONFIRM = 2        # consecutive hit checks before saving (kills one-off flukes)
COOLDOWN = 5.0     # seconds between saves
INTERVAL = 0.2     # pause between checks (a check itself takes ~0.2-0.7 s on a laptop CPU);
                   # ponytail: raise to 1-2 s if the server CPU is needed for other work

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

# onnxruntime, not cv2.dnn: ~5x faster on this int8 transformer
net = ort.InferenceSession(str(HERE / "container_clip.onnx"), providers=["CPUExecutionProvider"])
text = np.load(HERE / "container_text.npy")
assert text.shape[0] == len(PROMPTS), "container_text.npy does not match PROMPTS"


def prep(img):
    """CLIP preprocessing: shortest side -> 224 (bicubic), centre crop, normalise."""
    h, w = img.shape[:2]
    s = 224 / min(h, w)
    img = cv2.resize(img, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    y, x = (h - 224) // 2, (w - 224) // 2
    img = cv2.cvtColor(img[y:y + 224, x:x + 224], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return ((img - MEAN) / STD).transpose(2, 0, 1)


def container_score(frame):
    """Best container probability over the full frame and four 3/4 crops (0..1)."""
    h, w = frame.shape[:2]
    ch, cw = h * 3 // 4, w * 3 // 4
    crops = [frame] + [frame[y:y + ch, x:x + cw] for y in (0, h - ch) for x in (0, w - cw)]
    emb = net.run(None, {"image": np.stack([prep(c) for c in crops])})[0]
    logits = 100 * emb @ text.T                 # (5, prompts); encoder output is unit-norm
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return float(p[:, :N_POS].sum(axis=1).max())


def open_source(src):
    if src.isdigit():
        # DirectShow opens laptop cameras much faster than the default backend on Windows
        return cv2.VideoCapture(int(src), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    return cv2.VideoCapture(src)


def save(frame, out_dir):
    path = out_dir / (f"container_{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3] + ".jpg")
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[SAVED] {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Save frames that contain a shipping container.")
    ap.add_argument("--source", default="0", help="camera index, video file or stream url")
    ap.add_argument("--out", default=str(HERE / "detections"))
    ap.add_argument("--no-display", action="store_true", help="run without a window")
    ap.add_argument("--test", nargs="+", metavar="IMG", help="print container score per image and exit")
    args = ap.parse_args()

    if args.test:
        for p in args.test:
            sc = container_score(cv2.imread(p))
            print(f"{sc:.2f}  {'CONTAINER' if sc >= THRESH else '-':9}  {p}")
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = open_source(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {args.source!r}")
    print(f"Watching {args.source!r}, saving to {out_dir}  (q = quit, s = save)")

    # The model runs in a background thread on the newest frame, so the camera keeps
    # being read (no stale buffered frames) and the window stays smooth.
    shared = {"frame": None, "score": 0.0, "running": True}

    def checker():
        streak, last_save = 0, 0.0
        while shared["running"]:
            frame = shared["frame"]
            if frame is None:
                time.sleep(0.05)
                continue
            shared["score"] = sc = container_score(frame)
            streak = streak + 1 if sc >= THRESH else 0
            if streak >= CONFIRM and time.monotonic() - last_save > COOLDOWN:
                save(frame, out_dir)
                last_save = time.monotonic()
            time.sleep(INTERVAL)

    worker = threading.Thread(target=checker, daemon=True)
    worker.start()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Stream ended or camera lost.")
            break
        shared["frame"] = frame

        if not args.no_display:
            view = frame.copy()
            score = shared["score"]
            hit = score >= THRESH
            cv2.putText(view, f"container {score:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0) if hit else (0, 0, 255), 2)
            cv2.imshow("Container Cam", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                save(frame, out_dir)

    shared["running"] = False
    worker.join(timeout=5)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
