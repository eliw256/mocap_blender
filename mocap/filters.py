"""Small signal-processing toolkit shared by the solver.

The key decision here: because this is *offline* mocap (we have the whole clip),
we can smooth with zero-phase filters (scipy `filtfilt`). A real-time filter
such as the One-Euro filter can only look at the past, so it always trades
jitter for lag. `filtfilt` runs a low-pass filter forwards and then backwards,
which cancels the delay: motion is smoothed without arriving late. Real-time
VTuber tracking can't do this, which is why offline mocap looks calmer.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def fill_gaps(x: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Linearly interpolate NaN (or ~valid) samples along axis 0. Edges hold the
    nearest valid value. Works on any trailing shape."""
    x = np.array(x, np.float64, copy=True)
    n = len(x)
    flat = x.reshape(n, -1)
    if valid is None:
        valid = ~np.isnan(flat).any(1)
    else:
        valid = valid & ~np.isnan(flat).any(1)
    if valid.sum() == 0:
        return np.nan_to_num(x)
    if valid.all():
        return x
    # np.interp per column, done once for all columns (they share the gaps): each missing
    # frame between valid frames a < i < b gets f[a] + (f[b] - f[a]) / (b - a) * (i - a),
    # edges hold the nearest valid value - the same arithmetic np.interp uses.
    t = np.arange(n)
    vi = np.nonzero(valid)[0]
    nxt = np.searchsorted(vi, t)                       # first valid index >= t
    a = vi[np.clip(nxt - 1, 0, len(vi) - 1)]
    b = vi[np.clip(nxt, 0, len(vi) - 1)]
    miss = ~valid
    left, right = miss & (t < vi[0]), miss & (t > vi[-1])
    mid = miss & ~left & ~right
    if mid.any():
        fa, fb = flat[a[mid]], flat[b[mid]]
        slope = (fb - fa) / (b[mid] - a[mid])[:, None].astype(np.float64)
        flat[mid] = slope * (t[mid] - a[mid])[:, None].astype(np.float64) + fa
    flat[left] = flat[vi[0]]
    flat[right] = flat[vi[-1]]
    return flat.reshape(x.shape)


def lowpass(x: np.ndarray, cutoff_hz: float, fps: float, order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth low-pass along axis 0."""
    n = len(x)
    nyq = fps / 2
    if n < 4 * (order + 1) or cutoff_hz >= nyq * 0.95:
        return np.asarray(x, np.float64)
    b, a = butter(order, cutoff_hz / nyq)
    padlen = min(3 * max(len(a), len(b)), n - 1)
    return filtfilt(b, a, x, axis=0, padlen=padlen)


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def gap_distance(valid: np.ndarray) -> np.ndarray:
    """For every frame, the number of frames to the nearest valid frame."""
    n = len(valid)
    d = np.full(n, np.inf)
    last = -np.inf
    for i in range(n):
        if valid[i]:
            last = i
        d[i] = i - last
    last = np.inf
    for i in range(n - 1, -1, -1):
        if valid[i]:
            last = i
        d[i] = min(d[i], last - i)
    return d


def normalize(v, axis=-1):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-9)


# ------------------------------------------------------------------ rotations
def frame_from_axes(y, x_hint):
    """Right-handed rotation matrices whose Y axis is `y` and whose X axis is
    `x_hint` made perpendicular. Shapes (..., 3) -> (..., 3, 3), columns = axes."""
    y = normalize(y)
    x = normalize(x_hint - (x_hint * y).sum(-1, keepdims=True) * y)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation matrices -> (..., 4) quaternions (w, x, y, z)."""
    m = np.asarray(m, np.float64)
    shp = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    for i, r in enumerate(m):
        t = np.trace(r)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            q[i] = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    return q.reshape(shp + (4,))


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = normalize(np.asarray(q, np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_conj(q):
    return q * np.array([1, -1, -1, -1])


def make_continuous(q: np.ndarray) -> np.ndarray:
    """q and -q are the same rotation. Flip signs so consecutive quaternions are on
    the same hemisphere; otherwise filtering or interpolating them can swing the long
    way around (the classic 'flipping limb' mocap bug)."""
    q = np.array(q, np.float64, copy=True)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def smooth_quats(q: np.ndarray, cutoff_hz: float, fps: float) -> np.ndarray:
    return normalize(lowpass(make_continuous(q), cutoff_hz, fps))


def slerp(a, b, t):
    """Per-sample slerp between quaternion arrays a, b (N,4) with weights t (N,)."""
    a = normalize(a)
    b = normalize(b)
    d = (a * b).sum(-1)
    b = np.where(d[:, None] < 0, -b, b)
    d = np.abs(d)
    t = np.asarray(t)[:, None]
    lin = d > 0.9995
    th = np.arccos(np.clip(d, -1, 1))[:, None]
    s = np.sin(th)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / s
    out = np.where(lin[:, None], (1 - t) * a + t * b, out)
    return normalize(out)


def average_quat(qs: np.ndarray) -> np.ndarray:
    """Mean rotation of a set of quaternions (Markley's eigenvector method)."""
    m = (qs[:, :, None] * qs[:, None, :]).sum(0)
    w, v = np.linalg.eigh(m)
    return v[:, -1]


def frames(n30: float, fps: float) -> int:
    """A window of n30 frames at 30 fps, as a frame count at `fps` (at least 1). Windows in
    this code base were tuned at 30 fps; this keeps their DURATION at any frame rate."""
    return max(1, int(round(n30 * fps / 30.0)))


def hampel(x: np.ndarray, half_window: int = 3, k: float = 3.0) -> np.ndarray:
    """Spike remover. Any sample further than k robust standard deviations from the
    median of its neighbourhood is replaced by that median. A low-pass filter would
    smear a one-frame glitch over several frames; this deletes it first."""
    x = np.array(x, np.float64, copy=True)
    n = len(x)
    if n < 2 * half_window + 1:
        return x
    pad = np.concatenate([np.repeat(x[:1], half_window, 0), x, np.repeat(x[-1:], half_window, 0)])
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half_window + 1, axis=0)  # (n, ..., w)
    med = np.median(win, axis=-1)
    mad = 1.4826 * np.median(np.abs(win - med[..., None]), axis=-1)
    bad = np.abs(x - med) > k * np.maximum(mad, 1e-6)
    x[bad] = med[bad]
    return x


def gauss_smooth(x: np.ndarray, cutoff_hz: float, fps: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing with a -3 dB point near cutoff_hz. Unlike a
    Butterworth it never overshoots (no 'ringing' bounce after a sharp stop)."""
    sigma = fps / (2 * np.pi * cutoff_hz) * 1.18
    if sigma < 0.3:
        return np.asarray(x, np.float64)
    r = int(np.ceil(3 * sigma))
    t = np.arange(-r, r + 1)
    ker = np.exp(-0.5 * (t / sigma) ** 2)
    ker /= ker.sum()
    x = np.asarray(x, np.float64)
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    flat = pad.reshape(len(pad), -1)
    out = np.stack([np.convolve(flat[:, j], ker, "valid") for j in range(flat.shape[1])], 1)
    return out.reshape(x.shape)


def quat_angle(a, b):
    """Angle (radians) between quaternion arrays."""
    d = np.abs((normalize(a) * normalize(b)).sum(-1))
    return 2 * np.arccos(np.clip(d, 0, 1))
