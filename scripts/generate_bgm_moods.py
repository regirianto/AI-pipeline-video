#!/usr/bin/env python3
"""Generate 3 original, 100% zero-copyright ambient documentary BGM mood tracks.

Outputs (44.1kHz stereo, 320kbps MP3, ~96s seamless crossfade loops):
  - assets/bgm_tension.mp3     (dark D-minor/Phrygian sub-bass + suspense pulse + bowed cello pad)
  - assets/bgm_wonder.mp3      (luminous A-Lydian warm space pad + gentle glass-harp harmonics)
  - assets/bgm_melancholy.mp3  (solemn C-minor/Eb-major warm cello & soft felt-piano overtone swells)
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

SR = 44100
DUR = 96.0
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def _lowpass(sig: np.ndarray, cutoff_hz: float, order: int = 3) -> np.ndarray:
    b, a = butter(order, cutoff_hz / (0.5 * SR), btype="low")
    return filtfilt(b, a, sig)


def _highpass(sig: np.ndarray, cutoff_hz: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, cutoff_hz / (0.5 * SR), btype="high")
    return filtfilt(b, a, sig)


def _warm_pad_voice(t: np.ndarray, freq: float, detune_cents: float = 4.5, phase_offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Rich analog-style detuned harmonic pad (stereo L/R)."""
    ratio = 2.0 ** (detune_cents / 1200.0)
    f_l = freq * ratio
    f_r = freq / ratio
    l = (
        0.55 * np.sin(2 * np.pi * f_l * t + phase_offset)
        + 0.28 * np.sin(2 * np.pi * (2 * f_l) * t + phase_offset * 1.7)
        + 0.12 * np.sin(2 * np.pi * (3 * f_l) * t + phase_offset * 2.3)
        + 0.05 * np.sin(2 * np.pi * (4 * f_l) * t)
    )
    r = (
        0.55 * np.sin(2 * np.pi * f_r * t + phase_offset + 0.4)
        + 0.28 * np.sin(2 * np.pi * (2 * f_r) * t + phase_offset * 1.3)
        + 0.12 * np.sin(2 * np.pi * (3 * f_r) * t + phase_offset * 1.9)
        + 0.05 * np.sin(2 * np.pi * (4 * f_r) * t + 0.7)
    )
    return l, r


def _envelope_cycle(t: np.ndarray, period: float, phase: float = 0.0, floor: float = 0.25) -> np.ndarray:
    wave = 0.5 * (1.0 - np.cos(2 * np.pi * (t / period) + phase))
    return floor + (1.0 - floor) * (wave ** 1.4)


def _make_seamless_loop(stereo: np.ndarray, xfade_sec: float = 4.0) -> np.ndarray:
    n_xf = int(xfade_sec * SR)
    total = stereo.shape[0]
    keep = total - n_xf
    head = stereo[:n_xf]
    tail = stereo[keep:]
    ramp = np.linspace(0.0, 1.0, n_xf)[:, None]
    blended = head * ramp + tail * (1.0 - ramp)
    out = np.vstack([blended, stereo[n_xf:keep]])
    peak = np.max(np.abs(out)) + 1e-9
    return (out / peak) * 0.78


def _synth_tension() -> np.ndarray:
    rng = np.random.default_rng(401)
    t = np.linspace(0, DUR + 4.0, int((DUR + 4.0) * SR), endpoint=False)
    L = np.zeros_like(t)
    R = np.zeros_like(t)

    # Deep D1 (36.71 Hz) + D2 (73.42 Hz) + A2 (110 Hz) + Eb3 (155.56 Hz Phrygian tension)
    voices = [
        (36.71, 0.42, 3.0, 16.0, 0.0),
        (73.42, 0.36, 5.0, 12.0, 1.1),
        (110.00, 0.24, 6.0, 18.0, 2.3),
        (155.56, 0.14, 7.5, 24.0, 0.7),  # Phrygian minor 2nd tension swell
        (220.00, 0.10, 6.5, 20.0, 3.1),
    ]
    for idx, (f, amp, det, per, ph) in enumerate(voices):
        vl, vr = _warm_pad_voice(t, f, detune_cents=det, phase_offset=idx * 0.9)
        env = _envelope_cycle(t, per, phase=ph, floor=0.22)
        L += amp * env * vl
        R += amp * env * vr

    # Subtle slow heart-like low sub pulse (every 2.0 seconds)
    pulse_env = np.exp(-((t % 2.0) / 0.28)) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 32.0))
    sub_pulse = 0.22 * pulse_env * np.sin(2 * np.pi * 55.0 * t)
    L += sub_pulse
    R += sub_pulse

    # Dark filtered cosmic wind texture
    noise_l = _highpass(_lowpass(rng.standard_normal(len(t)), 260.0), 45.0)
    noise_r = _highpass(_lowpass(rng.standard_normal(len(t)), 260.0), 45.0)
    L += 0.14 * noise_l * _envelope_cycle(t, 14.0, 0.4, 0.3)
    R += 0.14 * noise_r * _envelope_cycle(t, 15.5, 1.8, 0.3)

    L = _lowpass(L, 900.0)
    R = _lowpass(R, 900.0)
    return _make_seamless_loop(np.column_stack([L, R]))


def _synth_wonder() -> np.ndarray:
    rng = np.random.default_rng(402)
    t = np.linspace(0, DUR + 4.0, int((DUR + 4.0) * SR), endpoint=False)
    L = np.zeros_like(t)
    R = np.zeros_like(t)

    # Warm A-Lydian harmonic progression (A2, E3, B3, C#4, D#4 shimmer)
    chord_tones = [
        (55.00, 0.36, 3.0, 20.0, 0.0),
        (110.00, 0.32, 4.5, 16.0, 0.6),
        (164.81, 0.24, 5.5, 18.0, 1.4),
        (246.94, 0.18, 6.0, 22.0, 2.2),
        (277.18, 0.14, 7.0, 24.0, 3.0),
        (329.63, 0.11, 5.0, 28.0, 1.9),
        (415.30, 0.07, 6.5, 32.0, 4.0),
    ]
    for idx, (f, amp, det, per, ph) in enumerate(chord_tones):
        vl, vr = _warm_pad_voice(t, f, detune_cents=det, phase_offset=idx * 1.1)
        env = _envelope_cycle(t, per, phase=ph, floor=0.25)
        L += amp * env * vl
        R += amp * env * vr

    # Gentle soft bell-like crystalline chimes spaced every 6 seconds
    bell_notes = [440.0, 554.37, 659.25, 493.88, 622.25, 554.37]
    for step in range(int((DUR + 4.0) // 6.0)):
        t0 = step * 6.0 + 1.5
        f = bell_notes[step % len(bell_notes)]
        dt_arr = t - t0
        mask = (dt_arr >= 0.0) & (dt_arr < 5.5)
        if np.any(mask):
            local = dt_arr[mask]
            env = (1.0 - np.exp(-local / 0.12)) * np.exp(-local / 1.8)
            tone = 0.065 * env * (np.sin(2 * np.pi * f * local) + 0.25 * np.sin(2 * np.pi * 2 * f * local))
            pan = 0.35 if (step % 2 == 0) else 0.65
            L[mask] += tone * (1.0 - pan)
            R[mask] += tone * pan

    air_l = _highpass(_lowpass(rng.standard_normal(len(t)), 650.0), 120.0)
    air_r = _highpass(_lowpass(rng.standard_normal(len(t)), 650.0), 120.0)
    L += 0.05 * air_l
    R += 0.05 * air_r

    L = _lowpass(L, 1800.0)
    R = _lowpass(R, 1800.0)
    return _make_seamless_loop(np.column_stack([L, R]))


def _synth_melancholy() -> np.ndarray:
    t = np.linspace(0, DUR + 4.0, int((DUR + 4.0) * SR), endpoint=False)
    L = np.zeros_like(t)
    R = np.zeros_like(t)

    # Slow emotional 2-chord harmonic drift: C minor (C-G-Eb) <-> Ab major7 (Ab-Eb-G-C) every 16s
    blend = 0.5 * (1.0 - np.cos(2 * np.pi * t / 32.0))  # 0 -> Cm, 1 -> Abmaj7

    c_l, c_r = _warm_pad_voice(t, 65.41, 4.0, 0.1)    # C2
    ab_l, ab_r = _warm_pad_voice(t, 51.91, 4.0, 0.8)  # Ab1
    g_l, g_r = _warm_pad_voice(t, 196.00, 5.5, 1.5)   # G3 (common tone!)
    eb_l, eb_r = _warm_pad_voice(t, 155.56, 5.0, 2.2) # Eb3 (common tone!)
    c4_l, c4_r = _warm_pad_voice(t, 261.63, 6.0, 2.9) # C4 (common tone!)
    bb_l, bb_r = _warm_pad_voice(t, 233.08, 5.5, 3.6) # Bb3 subtle passing warmth

    L += 0.36 * (1.0 - blend) * c_l + 0.36 * blend * ab_l
    R += 0.36 * (1.0 - blend) * c_r + 0.36 * blend * ab_r
    L += 0.24 * _envelope_cycle(t, 16.0, 0.3, 0.4) * eb_l
    R += 0.24 * _envelope_cycle(t, 16.0, 0.7, 0.4) * eb_r
    L += 0.20 * _envelope_cycle(t, 20.0, 1.4, 0.35) * g_l
    R += 0.20 * _envelope_cycle(t, 20.0, 1.8, 0.35) * g_r
    L += 0.14 * _envelope_cycle(t, 24.0, 2.1, 0.2) * c4_l
    R += 0.14 * _envelope_cycle(t, 24.0, 2.5, 0.2) * c4_r
    L += 0.08 * (1.0 - blend) * _envelope_cycle(t, 12.0, 0.9, 0.1) * bb_l
    R += 0.08 * (1.0 - blend) * _envelope_cycle(t, 12.0, 1.3, 0.1) * bb_r

    # Soft distant felt-piano-like single notes every 8s
    motif = [392.00, 311.13, 261.63, 349.23, 311.13, 261.63]
    for step in range(int((DUR + 4.0) // 8.0)):
        t0 = step * 8.0 + 2.0
        f = motif[step % len(motif)]
        dt_arr = t - t0
        mask = (dt_arr >= 0.0) & (dt_arr < 6.5)
        if np.any(mask):
            local = dt_arr[mask]
            env = (1.0 - np.exp(-local / 0.08)) * np.exp(-local / 2.2)
            note = 0.09 * env * (np.sin(2 * np.pi * f * local) + 0.18 * np.sin(2 * np.pi * 2 * f * local))
            L[mask] += note * 0.55
            R[mask] += note * 0.45

    L = _lowpass(L, 1200.0)
    R = _lowpass(R, 1200.0)
    return _make_seamless_loop(np.column_stack([L, R]))


def main() -> int:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    ASSETS.mkdir(parents=True, exist_ok=True)
    tracks = [
        ("bgm_tension.mp3", _synth_tension),
        ("bgm_wonder.mp3", _synth_wonder),
        ("bgm_melancholy.mp3", _synth_melancholy),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for fname, fn in tracks:
            audio = fn()
            pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
            wav_p = Path(tmp) / (fname + ".wav")
            wavfile.write(wav_p, SR, pcm)
            mp3_p = ASSETS / fname
            subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(wav_p),
                    "-af", "loudnorm=I=-18:TP=-2.0:LRA=11",
                    "-c:a", "libmp3lame", "-b:a", "320k",
                    str(mp3_p),
                ],
                check=True,
            )
            print(f"Generated {mp3_p} ({mp3_p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
