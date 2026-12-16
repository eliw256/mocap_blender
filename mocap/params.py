"""Solver knobs the overnight tuner may change.

Defaults are exactly the values that were hard-coded in solve.py, so an empty override
reproduces the hand-tuned solver bit for bit. Each entry: default, (low, high) search
range, and what it does. Ranges are deliberately bounded to sensible values: the tuner
explores around the hand-tuned solver, it doesn't reinvent it.

Use an override file with `python -m mocap solve X.track.npz --params P.json` or the
MOCAP_PARAMS environment variable (path to a JSON object of {name: value}).
"""
from __future__ import annotations

import json
import os

SPEC = {
    # body
    "body.hampel_k":     (3.0, (2.0, 5.0), "spike rejection threshold on body joints (lower = more spikes removed)"),
    "body.smooth_hz":    (6.0, (3.0, 10.0), "body joint smoothing cutoff"),
    "body.conf_hz":      (2.0, (0.8, 4.0), "how fast tracked/guessed blend weights may change"),
    "body.hold_s":       (1.5, (0.5, 3.0), "how long an unseen limb holds its last pose before relaxing"),
    "body.sam_trust":    (0.8, (0.5, 1.0), "confidence given to SAM 3D Body for limbs MediaPipe can't see"),
    # hands
    "hands.sharp_hz":    (5.0, (2.5, 8.0), "hand rotation smoothing when well tracked"),
    "hands.soft_hz":     (1.5, (0.7, 3.0), "hand rotation smoothing when guessed"),
    "hands.shape_hz":    (5.0, (2.5, 8.0), "finger curl smoothing"),
    # head and face
    "head.sharp_hz":     (6.0, (3.0, 10.0), "head rotation smoothing when face is seen"),
    "head.soft_hz":      (1.5, (0.7, 3.0), "head rotation smoothing when face is hidden"),
    "face.hz":           (8.0, (4.0, 12.0), "facial expression smoothing"),
    "gaze.hz":           (4.0, (2.0, 8.0), "eye gaze smoothing"),
    # world motion
    "root.x_hz":         (2.5, (1.0, 5.0), "sideways travel smoothing"),
    "root.depth_hz":     (0.7, (0.3, 1.5), "toward/away-from-camera travel smoothing"),
    "root.z_hz":         (3.0, (1.5, 6.0), "vertical (jump) smoothing"),
    "root.vert_hz":      (3.0, (1.5, 6.0), "vertical offset smoothing"),
    "contacts.hz":       (4.0, (2.0, 8.0), "foot contact (lock) smoothing"),
    # live only (mocap/incremental.py)
    "live.flip_switch":  (3.0, (1.0, 6.0), "cost of switching an arm segment's depth sign, relative to offline "
                                           "(zero lag never sees a one-frame flip come back)"),
    "live.flip_switch_legs": (1.0, (1.0, 6.0), "the same for leg segments"),
}
DEFAULTS = {k: v[0] for k, v in SPEC.items()}

# What the overnight tuner searches by default: only knobs whose effect the judge can see
# on BOTH sides (appeal metrics and a fidelity guardrail). Face and gaze smoothing don't
# change any appeal metric, and the head has no fidelity check yet, so tuning them would
# only produce random values.
TUNABLE = [k for k in SPEC if not k.startswith(("face.", "gaze.", "head."))]

_active = dict(DEFAULTS)


def load(source=None):
    """Set the active parameters: defaults, overridden by a dict or JSON path
    (or $MOCAP_PARAMS when source is None). Unknown names are an error, so a typo in
    an override file can't silently fall back to a default."""
    global _active
    over = {}
    if source is None:
        source = os.environ.get("MOCAP_PARAMS") or {}
    if isinstance(source, str):
        with open(source) as fh:
            over = json.load(fh)
    else:
        over = dict(source)
    bad = set(over) - set(SPEC)
    if bad:
        raise KeyError(f"unknown solver parameter(s): {sorted(bad)}")
    _active = {**DEFAULTS, **{k: float(v) for k, v in over.items()}}
    return dict(_active)


def get(name):
    return _active[name]


def active():
    return dict(_active)
