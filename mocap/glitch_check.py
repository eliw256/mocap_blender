"""Gemma looks at a short filmstrip of the avatar and says whether it sees a glitch.

Tested on 9 planted glitches vs. the same windows clean (dance clip): with thinking on it
caught 5/9 (all 3 whole-body flips, 1/3 arm pops, 1/3 leg kicks) with 3/9 false alarms;
without thinking it called everything a glitch. So thinking is always on here, and the
result is only ever used *paired* (candidate vs. baseline at the same frames) and as a
second opinion, never as a score to optimise.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request

import cv2
import numpy as np

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("MOCAP_REVIEW_MODEL", "gemma4:e4b")
OFFSETS = list(range(-4, 5))      # 9 consecutive frames

PROMPT = """These {n} pictures, numbered left to right, are consecutive frames (1/30 s apart) of an animated
cartoon character. Real motion between neighbouring frames is small and smooth.
Look for an animation GLITCH: a pose that appears suddenly for one to three frames and does not fit
the frames before and after it, for example a limb that jumps to a different position, the body
suddenly turning to face another way, a leg that kicks out and snaps back, or a hand passing through the head.
Answer whether there is a glitch, which frame numbers show it, and which body part."""
SCHEMA = {"type": "object", "properties": {
    "glitch": {"type": "boolean"},
    "frames": {"type": "array", "items": {"type": "integer"}},
    "body_part": {"type": "string", "enum": ["none", "arm", "leg", "whole body", "head"]},
    "description": {"type": "string"}}, "required": ["glitch", "frames", "body_part", "description"]}


def available():
    try:
        tags = json.load(urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=5))
        return any(m["name"] == MODEL for m in tags.get("models", []))
    except Exception:
        return False


def _avatar_mask(fr):
    g = fr.astype(np.int16)
    return np.abs(g - np.median(g, axis=1, keepdims=True)).max(2) > 14


def filmstrip(video, center, h=260):
    """One fixed crop around the avatar for the whole window, so motion is visible."""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for o in OFFSETS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.clip(center + o, 0, n - 1)))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    m = np.zeros(frames[0].shape[:2], bool)
    for fr in frames:
        m |= _avatar_mask(fr)
    ys, xs = np.nonzero(m)
    H, W = m.shape
    if len(xs) < 50:
        y0, y1, x0, x1 = 0, H, 0, W
    else:
        pad = int(0.08 * (ys.max() - ys.min()))
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
    tiles = []
    for k, fr in enumerate(frames):
        c = fr[y0:y1, x0:x1]
        c = cv2.resize(c, (max(1, round(c.shape[1] * h / c.shape[0])), h))
        cv2.putText(c, str(k + 1), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(cv2.copyMakeBorder(c, 0, 0, 0, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return np.hstack(tiles)


def ask(video, center):
    ok, jpg = cv2.imencode(".jpg", filmstrip(video, center), [cv2.IMWRITE_JPEG_QUALITY, 90])
    body = {"model": MODEL, "stream": False, "think": True, "format": SCHEMA,
            "options": {"temperature": 0, "num_predict": 4000},
            "messages": [{"role": "user", "content": PROMPT.format(n=len(OFFSETS)),
                          "images": [base64.b64encode(jpg.tobytes()).decode()]}]}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=300))
        return json.loads(r["message"]["content"])
    except Exception as e:      # an unreachable or confused model abstains
        return {"glitch": False, "frames": [], "body_part": "none", "description": f"(error: {e})"}


def worst_windows(per_frame, n, min_gap=15):
    """The n worst frames by the judge's per-frame appeal penalty, spread apart."""
    picks = []
    for i in np.argsort(per_frame)[::-1]:
        if per_frame[i] <= 0 or len(picks) >= n:
            break
        if all(abs(int(i) - p) > min_gap for p in picks):
            picks.append(int(i))
    return picks
