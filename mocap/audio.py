"""Lip sync: VRChat visemes from what we can SEE and, when present, what we can HEAR.

Visemes are the 15 mouth shapes VRChat avatars are built around
(sil, PP, FF, TH, DD, kk, CH, SS, nn, RR, aa, E, ih, oh, ou).

Visual channel (always available when the face is visible)
  The ARKit mouth blendshapes from the face tracker already encode the mouth's
  shape: jawOpen -> 'aa', mouthFunnel -> 'oh', mouthPucker -> 'ou', stretched or
  smiling lips -> 'E'/'ih', pressed lips -> 'PP', and so on. Timing is exact
  because it comes from the same frames.

Audio channel (only when the clip has speech)
  Classical phonetics, no ML model: vowels are identified by their first two
  formants (resonances of the vocal tract, estimated with LPC), normalised per
  speaker (Lobanov z-scores) so a high and a low voice map the same way. Hiss
  in the 4-8 kHz band gives 'SS', mid-band noise 'CH', weak broadband noise 'FF'.

Fusion: is the soundtrack actually this person talking?
  Stock clips often have music. We check a sliding-window correlation between
  the audio's voice-band loudness and how open the mouth is on screen. Where they
  agree, audio sharpens the shape; where they don't (music, off-screen voices),
  the visual channel wins. This keeps a soundtrack from making the avatar
  'sing along' to background music.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .filters import lowpass, smoothstep
from .video import read_audio

VISEMES = ["sil", "pp", "ff", "th", "dd", "kk", "ch", "ss", "nn", "rr", "aa", "e", "ih", "oh", "ou"]
VI = {k: i for i, k in enumerate(VISEMES)}
SR = 16000


def visual_visemes(face: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from .track import ARKIT
    i = {k: j for j, k in enumerate(ARKIT)}
    g = lambda k: face[:, i[k]]
    jaw = g("jawOpen")
    funnel, pucker = g("mouthFunnel"), g("mouthPucker")
    smile = (g("mouthSmileLeft") + g("mouthSmileRight")) / 2
    stretch = (g("mouthStretchLeft") + g("mouthStretchRight")) / 2
    press = (g("mouthPressLeft") + g("mouthPressRight")) / 2 + g("mouthClose")
    roll_lo = g("mouthRollLower")
    upper_up = (g("mouthUpperUpLeft") + g("mouthUpperUpRight")) / 2
    lower_dn = (g("mouthLowerDownLeft") + g("mouthLowerDownRight")) / 2

    open_ = smoothstep(0.03, 0.35, jaw + 0.5 * lower_dn + 0.3 * funnel)
    v = np.zeros((len(face), len(VISEMES)))
    wide = np.clip(smile + stretch, 0, 1)
    v[:, VI["aa"]] = jaw * (1 - funnel) * (1 - 0.5 * wide)
    v[:, VI["oh"]] = funnel * smoothstep(0.04, 0.25, jaw)
    # A pout with a closed jaw is an expression, not speech: only call it 'ou' once
    # the jaw is moving. (The ARKit mouthPucker shape still shows the pout.)
    v[:, VI["ou"]] = pucker * smoothstep(0.03, 0.15, jaw) * (1 - 0.5 * smoothstep(0.1, 0.3, jaw))
    v[:, VI["e"]] = wide * smoothstep(0.05, 0.25, jaw)
    v[:, VI["ih"]] = wide * (1 - smoothstep(0.08, 0.25, jaw)) * 0.5 * open_
    v[:, VI["pp"]] = smoothstep(0.15, 0.5, press) * (1 - open_)
    v[:, VI["ff"]] = smoothstep(0.1, 0.4, roll_lo * 0.6 + upper_up * 0.4) * (1 - open_) * 0.7
    v[:, VI["dd"]] = upper_up * 0.4 * open_
    mouth = v[:, 1:].sum(1, keepdims=True)
    v[:, 1:] /= np.maximum(mouth, 1)          # keep the sum <= 1
    v[:, VI["sil"]] = 1 - np.clip(v[:, 1:].sum(1), 0, 1)
    return v, open_


def _lpc_formants(frame: np.ndarray, order: int = 12) -> tuple[float, float]:
    x = lfilter([1, -0.97], [1], frame) * np.hamming(len(frame))
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    if r[0] <= 1e-9:
        return np.nan, np.nan
    # Levinson-Durbin recursion for the LPC polynomial
    a = np.zeros(order + 1)
    a[0] = 1
    e = r[0]
    for i in range(1, order + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / e
        a[1:i + 1] = a[1:i + 1] + k * np.r_[a[i - 1:0:-1], 1]
        e *= 1 - k * k
        if e <= 0:
            return np.nan, np.nan
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0]
    freqs = np.angle(roots) * SR / (2 * np.pi)
    bw = -SR / np.pi * np.log(np.abs(roots))
    f = np.sort(freqs[(freqs > 200) & (freqs < 3800) & (bw < 450)])
    if len(f) < 2:
        return np.nan, np.nan
    return f[0], f[1]


def audio_features(audio: np.ndarray, fps: float, n: int):
    """Per-video-frame: voice-band energy, formants F1/F2, fricative energies."""
    hop = SR / fps
    win = int(0.03 * SR)
    feats = np.full((n, 7), np.nan)  # voice energy, F1, F2, hiss(4-8k), mid(2-4k), low(<1k), total energy
    freqs = np.fft.rfftfreq(win, 1 / SR)
    band = lambda lo, hi: (freqs >= lo) & (freqs < hi)
    b_voice, b_hiss, b_mid, b_low = band(250, 3500), band(4000, 8000), band(2000, 4000), band(80, 1000)
    for i in range(n):
        c = int(i * hop + hop / 2)
        seg = audio[max(0, c - win // 2): c + win // 2]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        spec = np.abs(np.fft.rfft(seg * np.hanning(win))) ** 2
        tot = spec.sum() + 1e-12
        feats[i, 0] = np.log10(spec[b_voice].sum() + 1e-10)
        feats[i, 3] = spec[b_hiss].sum() / tot
        feats[i, 4] = spec[b_mid].sum() / tot
        feats[i, 5] = spec[b_low].sum() / tot
        feats[i, 6] = np.log10(tot)
        feats[i, 1], feats[i, 2] = _lpc_formants(seg)
    return feats


def audio_visemes(feats: np.ndarray, fps: float):
    n = len(feats)
    e = feats[:, 0]
    floor, peak = np.percentile(e, 10), np.percentile(e, 97)
    env = smoothstep(floor + 0.15 * (peak - floor), floor + 0.7 * (peak - floor), e)
    voiced = (env > 0.3) & (feats[:, 5] > 0.35) & ~np.isnan(feats[:, 1])
    v = np.zeros((n, len(VISEMES)))
    if voiced.sum() > 10:
        F1, F2 = feats[:, 1], feats[:, 2]
        z1 = (F1 - np.nanmean(F1[voiced])) / (np.nanstd(F1[voiced]) + 1e-6)
        z2 = (F2 - np.nanmean(F2[voiced])) / (np.nanstd(F2[voiced]) + 1e-6)
        # Lobanov-normalised vowel centres (approximate, speaker independent)
        targets = {"aa": (1.4, -0.2), "e": (0.2, 1.0), "ih": (-0.9, 1.3), "oh": (0.4, -1.1), "ou": (-1.0, -1.3)}
        lik = np.stack([np.exp(-((z1 - a) ** 2 + (z2 - b) ** 2) / (2 * 0.8 ** 2)) for a, b in targets.values()], 1)
        lik = np.nan_to_num(lik) / np.maximum(np.nan_to_num(lik).sum(1, keepdims=True), 1e-6)
        for k, name in enumerate(targets):
            v[:, VI[name]] = lik[:, k] * voiced * env
    hiss, mid = feats[:, 3], feats[:, 4]
    # fricatives carry little voice-band energy, so judge loudness on the full band
    et = feats[:, 6]
    lo_t, hi_t = np.percentile(et, 10), np.percentile(et, 97)
    env_all = smoothstep(lo_t + 0.15 * (hi_t - lo_t), lo_t + 0.6 * (hi_t - lo_t), et)
    noisy = (env_all > 0.25) & (feats[:, 5] < 0.35) & (hiss + mid > 0.3)
    v[:, VI["ss"]] = smoothstep(0.25, 0.5, hiss) * noisy * 0.8
    v[:, VI["ch"]] = smoothstep(0.3, 0.55, mid) * noisy * (1 - smoothstep(0.25, 0.5, hiss)) * 0.8
    v[:, VI["ff"]] = noisy * (1 - smoothstep(0.2, 0.4, np.maximum(hiss, mid))) * 0.5
    for k in ("ss", "ch", "ff"):
        v[:, VI[k]] *= np.maximum(env_all, 0.3)
    # plosive 'p/b': a closure right before a sharp energy rise
    rise = np.r_[0, np.diff(e)]
    v[:, VI["pp"]] = np.roll(smoothstep(0.4, 0.9, rise), -1) * (env < 0.4)
    v = lowpass(v, 10.0, fps)
    v = np.clip(v, 0, 1)
    s = v[:, 1:].sum(1, keepdims=True)
    v[:, 1:] /= np.maximum(s, 1)
    v[:, 0] = 1 - v[:, 1:].sum(1)
    return v, env


def sliding_corr(a, b, win):
    n = len(a)
    out = np.zeros(n)
    for i in range(n):
        s = slice(max(0, i - win), min(n, i + win))
        x, y = a[s], b[s]
        if x.std() < 1e-6 or y.std() < 1e-6:
            continue
        out[i] = np.corrcoef(x, y)[0, 1]
    return out


def visemes_for_take(video_path: str, face: np.ndarray, fps: float, n: int, log=print):
    vis, open_ = visual_visemes(face)
    audio = read_audio(video_path, SR) if video_path else None   # "" = no file (live stream)
    if audio is None or len(audio) < SR * 0.5 or np.abs(audio).max() < 1e-4:
        return np.clip(lowpass(vis, 10.0, fps), 0, 1), "visual only (no audio, or silent track)"
    feats = audio_features(audio, fps, n)
    av, env = audio_visemes(feats, fps)
    corr = sliding_corr(env, open_, int(fps * 1.5))
    glob = np.corrcoef(env, open_)[0, 1] if env.std() > 1e-6 and open_.std() > 1e-6 else 0
    a = smoothstep(0.15, 0.5, lowpass(corr, 1.0, fps))
    a = np.clip(a * 0.7, 0, 0.7)        # audio refines shapes; vision keeps the timing
    amp = np.maximum(open_, 0)[:, None]
    fused = (1 - a[:, None]) * vis + a[:, None] * np.concatenate([1 - av[:, 1:].sum(1, keepdims=True) * amp,
                                                                av[:, 1:] * amp], 1)
    info = (f"visual+audio (speech/mouth sync r={glob:.2f}, audio used on "
            f"{(a > 0.2).mean():.0%} of frames)")
    return np.clip(fused, 0, 1), info
