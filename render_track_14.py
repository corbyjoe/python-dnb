#!/usr/bin/env python3
"""
"Neon Horizon" v14 -- tight builds, clean climaxes, no strays.

Changes over v13 from listening feedback:

* Build drums locked to the grid -- builds now run straight two-step only
  (the displaced/amen variation bars put snares a 16th early, which read
  as "slightly off beat"), with zero swing and zero timing jitter; the
  climax open hats no longer spill onto the next bar's downbeat.
* No more climax/drop distortion -- the v13 drop-start stack (hot impact,
  double sub accent, +12% drums) was clipping; those are eased and the
  mastering drive backed off so climaxes and drop-starts stay clean.
* The stray thump at 1:39 is gone -- build 2's filtered drums entered with
  lone half-volume kick/snare hits; the first two bars are hats-only now.

Usage: .venv/bin/python render_track_14.py  ->  neon_horizon_14.wav
"""

import os
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import minimum_filter1d

from pedalboard import (Pedalboard, Compressor, Delay, Distortion,
                        LadderFilter, Limiter, load_plugin)

VST3_DIR = os.path.expanduser("~/Library/Audio/Plug-Ins/VST3")


def fx(buf, board):
    """Run a stereo float64 bus through a pedalboard chain / plugin."""
    y = board(buf.astype(np.float32), SR)
    return y.astype(np.float64)


def try_set(plugin, **params):
    for k, v in params.items():
        try:
            setattr(plugin, k, v)
        except Exception as e:
            print(f"  note: could not set {k}={v} on {plugin.name}: {e}")

SR = 44100
BPM = 174.0
SPB = 60.0 / BPM
BAR = 4 * SPB
S16 = SPB / 4
TOTAL_BARS = 184
TRACK_LEN = 254.0
N = int(TRACK_LEN * SR)

rng = np.random.default_rng(17405)

# ---------------------------------------------------------------- utilities

def midi(n):
    return 440.0 * 2.0 ** ((n - 69) / 12.0)


# G natural minor pitch classes: G A Bb C D Eb F
SCALE_PCS = (7, 9, 10, 0, 2, 3, 5)


def snap_scale(n):
    """Snap a midi note down/up to the nearest G natural minor scale tone."""
    for off in (0, -1, 1, -2, 2):
        if (n + off) % 12 in SCALE_PCS:
            return n + off
    return n


def bar_t(bar, sixteenth=0.0):
    return bar * BAR + sixteenth * S16


def place(buf, sig, t, gain=1.0, pan=0.0):
    i0 = int(t * SR)
    if i0 >= len(buf) or i0 < 0:
        return
    if sig.ndim == 1:
        gl = gain * min(1.0, 1.0 - pan)
        gr = gain * min(1.0, 1.0 + pan)
        seg = sig[: len(buf) - i0]
        buf[i0 : i0 + len(seg), 0] += seg * gl
        buf[i0 : i0 + len(seg), 1] += seg * gr
    else:
        seg = sig[: len(buf) - i0]
        buf[i0 : i0 + len(seg)] += seg * gain


def lp(sig, cutoff, order=4):
    sos = signal.butter(order, min(cutoff, SR / 2 - 100), "low", fs=SR, output="sos")
    return signal.sosfilt(sos, sig, axis=0)


def hp(sig, cutoff, order=4):
    sos = signal.butter(order, max(cutoff, 10), "high", fs=SR, output="sos")
    return signal.sosfilt(sos, sig, axis=0)


def bp(sig, lo, hi, order=2):
    sos = signal.butter(order, [max(lo, 10), min(hi, SR / 2 - 100)], "band", fs=SR, output="sos")
    return signal.sosfilt(sos, sig, axis=0)


def env_ad(n, attack, decay, curve=4.0):
    e = np.ones(n)
    na = max(1, int(attack * SR))
    e[:na] = np.linspace(0, 1, min(na, n))[: n]
    t = np.arange(n) / SR
    e *= np.exp(-np.maximum(t - attack, 0) * curve / max(decay, 1e-3))
    return e


def saw(freq, n, phase=None):
    if phase is None:
        phase = rng.random()
    ph = phase + np.cumsum(np.full(n, freq)) / SR
    return 2.0 * (ph % 1.0) - 1.0


def softclip(x, drive=1.0):
    return np.tanh(x * drive) / np.tanh(drive)


def filter_morph(sig, lo_cut, hi_cut, lfo_hz, lfo_phase=0.0):
    dark = lp(sig, lo_cut)
    bright = lp(sig, hi_cut)
    t = np.arange(len(sig)) / SR
    m = 0.5 + 0.5 * np.sin(2 * np.pi * lfo_hz * t + lfo_phase)
    if sig.ndim == 2:
        m = m[:, None]
    return dark * (1 - m) + bright * m


def chorus(sig, rate=0.35, depth_ms=7.0, mix=0.6):
    n = len(sig)
    t = np.arange(n)
    out = sig.copy()
    base = int(0.015 * SR)
    for ch in range(sig.shape[1]):
        lfo = (depth_ms / 1000 * SR / 2) * (1 + np.sin(2 * np.pi * rate * t / SR + ch * 2.1))
        idx = np.clip(t - base - lfo, 0, n - 1)
        out[:, ch] += mix * np.interp(idx, t, sig[:, ch])
    return out / (1 + mix * 0.7)


def delay_fx(sig, time_s, feedback=0.4, mix=0.5, taps=6, tone=3500):
    wet = np.zeros_like(sig)
    d = int(time_s * SR)
    cur = sig.copy()
    for _ in range(taps):
        cur = np.roll(cur, d, axis=0) * feedback
        if sig.ndim == 1:
            cur[:d] = 0
        else:
            cur[:d, :] = 0
        cur = lp(cur, tone, order=2)
        wet += cur
    return sig + wet * (mix / max(feedback, 1e-6))


def make_ir(seconds, decay, hpf=260, lpf=7500, predelay=0.0):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for ch in range(2):
        ir[:, ch] = rng.standard_normal(n) * np.exp(-t * decay)
    ir = lp(hp(ir, hpf), lpf)
    ir /= np.max(np.abs(ir)) * 16
    if predelay > 0:
        pad = np.zeros((int(predelay * SR), 2))
        ir = np.vstack([pad, ir])
    return ir


def convolve_stereo(sig, ir):
    out = np.zeros((len(sig) + len(ir), 2))
    for ch in range(2):
        w = signal.fftconvolve(sig[:, ch], ir[:, ch])
        out[: len(w), ch] = w[: len(out)]
    return out


def jit(ms=5.0):
    return rng.normal(0, ms / 1000.0)


def vel(base, spread=0.18):
    return base * float(np.clip(rng.normal(1.0, spread), 0.55, 1.35))


# ---------------------------------------------------------------- mastering

def glue_compressor(x, thresh=0.32, ratio=3.0):
    env = lp(np.abs(x).mean(axis=1), 4, order=2)
    env = np.maximum(env, 1e-9)
    g = np.ones(len(x))
    over = env > thresh
    g[over] = (env[over] / thresh) ** (-(1 - 1 / ratio))
    g = np.maximum(g, 0.66)
    g = lp(g, 6, order=2)
    return x * np.clip(g, 0.6, 1.0)[:, None]


def soft_clip_stage(x, thresh=0.82):
    y = x.copy()
    a = np.abs(y)
    over = a > thresh
    y[over] = np.sign(y[over]) * (thresh + (1 - thresh) * np.tanh((a[over] - thresh) / (1 - thresh)))
    return y


def limiter(x, ceiling=0.89, lookahead_ms=2.0, release_ms=140):
    peak = np.max(np.abs(x), axis=1)
    need = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9))
    la = max(1, int(lookahead_ms / 1000 * SR))
    need = minimum_filter1d(need, size=la * 2, origin=-la)
    alpha = np.exp(-1.0 / (release_ms / 1000 * SR))
    smooth = signal.lfilter([1 - alpha], [1, -alpha], need)
    g = np.minimum(need, smooth)
    return x * g[:, None]


# ---------------------------------------------------------------- drums

def kick():
    n = int(0.30 * SR)
    t = np.arange(n) / SR
    f_sub = 42 + 45 * np.exp(-t * 22)
    sub = np.sin(2 * np.pi * np.cumsum(f_sub) / SR) * env_ad(n, 0.001, 0.22)
    sub = lp(sub, 90, order=2)
    f_body = 85 + (140 + rng.normal(0, 5)) * np.exp(-t * 45)
    body = np.sin(2 * np.pi * np.cumsum(f_body) / SR) * env_ad(n, 0.001, 0.09)
    body = bp(softclip(body, 1.8), 70, 420)
    nc = int(0.005 * SR)
    click = hp(rng.standard_normal(nc), 2600) * env_ad(nc, 0.0002, 0.003)
    k = sub * 0.95 + body * 1.0
    k[:nc] += click * 0.55
    return softclip(k, 1.25) * 0.95


def snare(bright=1.0):
    n = int(0.30 * SR)
    t = np.arange(n) / SR
    f0 = 196 + rng.normal(0, 3)
    body = np.sin(2 * np.pi * f0 * t) * 0.9 + np.sin(2 * np.pi * f0 * 1.6 * t) * 0.45
    body *= np.exp(-t * 26)
    body = bp(body, 140, 500)
    crack = bp(rng.standard_normal(n), 1200, 4200 * bright) * np.exp(-t * 40)
    snap = hp(rng.standard_normal(n), 5800) * np.exp(-t * 30)
    tail = bp(rng.standard_normal(n), 800, 7500) * np.exp(-t * 11)
    tail *= env_ad(n, 0.012, 0.25)
    s = body * 1.0 + crack * 1.0 + snap * 0.6 + tail * 0.42
    s = hp(s, 130, order=2)
    return softclip(s, 1.35) * 0.9


def rev_snare(dur=0.22):
    s = snare()[: int(dur * SR)]
    return s[::-1] * np.linspace(0.2, 1.0, len(s)) ** 1.5


def ghost():
    n = int(0.08 * SR)
    t = np.arange(n) / SR
    g = bp(rng.standard_normal(n), 1100, 6500) * np.exp(-t * (48 + rng.normal(0, 6)))
    return hp(g, 300) * 0.32


def hat(open_=False):
    n = int((0.15 if open_ else 0.045) * SR)
    t = np.arange(n) / SR
    h = hp(rng.standard_normal(n), 6800 + rng.normal(0, 400))
    h *= np.exp(-t * (16 if open_ else 72 + rng.normal(0, 8)))
    return h * 0.9


def shaker():
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    return bp(rng.standard_normal(n), 3800, 11000) * np.exp(-t * (52 + rng.normal(0, 6))) * 0.5


def rim():
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * 820 * t) * np.exp(-t * 90) * 0.6
    s += bp(rng.standard_normal(n), 2000, 6000) * np.exp(-t * 110) * 0.4
    return hp(s, 400)


def tamb():
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    s = bp(rng.standard_normal(n), 5500, 12000) * np.exp(-t * 40)
    s *= 1 + 0.4 * np.sin(2 * np.pi * 210 * t)
    return s * 0.4


def conga(f=330):
    n = int(0.1 * SR)
    t = np.arange(n) / SR
    fr = f * (1 + 0.15 * np.exp(-t * 60))
    s = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 32)
    s += bp(rng.standard_normal(n), 900, 2600) * np.exp(-t * 55) * 0.25
    return hp(s, 240) * 0.55


def ride():
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    s = bp(rng.standard_normal(n), 3200, 9000) * np.exp(-t * (7 + rng.normal(0, 0.6)))
    s += np.sin(2 * np.pi * 5150 * t) * np.exp(-t * 9) * 0.25
    return s * 0.32


def crash():
    n = int(2.2 * SR)
    t = np.arange(n) / SR
    return hp(rng.standard_normal(n), 4200) * np.exp(-t * 2.2) * 0.55


def rev_crash(dur=1.6):
    c = crash()[: int(dur * SR)]
    e = np.linspace(0, 1, len(c)) ** 2.5
    return c[::-1] * e[::-1][::-1] * 0.8


# ---------------------------------------------------------------- bass

def sub_note(f, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * f * t)
    s = softclip(s, 2.2)
    s = lp(s, 130, order=4)
    s = hp(s, 26, order=2)
    s *= env_ad(n, 0.006, dur * 2.4)
    return s


def sub_body(f, dur):
    """v12: warm rounded body for the sub -- saturated sine harmonics in the
    90-700 Hz range make the bassline clearly audible on small speakers
    without the buzzy reese character."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.tanh(np.sin(2 * np.pi * f * t) * 3.5) + 0.3 * np.sin(2 * np.pi * 2 * f * t + 0.5)
    s = bp(s, 90, 900, order=2)
    s *= env_ad(n, 0.01, dur * 2.0)
    return s * 0.9


def sub_harm(f, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = softclip(np.sin(2 * np.pi * f * t) * 2.2, 2.5)
    s = bp(s, 70, 420)      # widened down to catch the 2nd harmonic (~100 Hz)
    s *= env_ad(n, 0.008, dur * 1.8)
    return s * 1.6


def reese_note(f, dur, movement=0.7, drive=2.4, lfo_hz=0.45, phase=0.0):
    """v7: rolling reese modelled on the reference -- slower filter movement
    (note-level groove instead of wobble) plus a hot distorted mid layer that
    fills the 200 Hz - 3 kHz band the reference mix lives in."""
    n = int(dur * SR)
    out = np.zeros((n, 2))
    for ch in range(2):
        d = 0.006 + 0.002 * ch
        s = saw(f * (1 - d), n) + saw(f * (1 + d), n) + 0.55 * saw(f * 2.004, n)
        out[:, ch] = s
    out = filter_morph(out, 420, 420 + 1100 * movement, lfo_hz, phase)
    mids = bp(softclip(out * 2.6, 3.2), 300, 3200, order=2) * 1.6
    out = softclip(out, drive) + mids
    out = hp(out, 80, order=4)
    low = lp(out, 200, order=2)
    low_m = low.mean(axis=1)
    out = (out - low) + np.stack([low_m, low_m], axis=1)
    out *= env_ad(n, 0.01, dur * 1.9)[:, None]
    return out * 0.85


def wub_note(f, dur, rate_hz, drive=3.2, intensity=1.0):
    """v6 wobble: the saw stack is refiltered through a resonant Moog-style
    24 dB/oct ladder filter whose cutoff rides the LFO sample-accurately
    (stateful chunked automation) -- the classic squelchy wub."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    src = (saw(f, n) + saw(f * 1.007, n) + 0.7 * saw(f * 0.502, n)).astype(np.float32)
    lfo = 0.5 - 0.5 * np.cos(2 * np.pi * rate_hz * t)
    lf = LadderFilter(mode=LadderFilter.Mode.LPF24,
                      cutoff_hz=200.0, resonance=0.68, drive=2.0 * intensity)
    chunk = 256
    swept = np.zeros(n, dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        lf.cutoff_hz = float(150.0 + (2800.0 * intensity - 150.0) * lfo[(i + j) // 2] ** 1.2)
        swept[i:j] = lf.process(src[i:j], SR, reset=False)
    body = lp(src.astype(np.float64), 300) * 0.55
    talk = bp(src.astype(np.float64), 700, 1800) * lfo * 0.35
    mono = body * (0.7 + 0.3 * lfo) + swept.astype(np.float64) * 1.25 + talk
    mono = softclip(mono, drive)
    mono = hp(mono, 95, order=4)
    out = np.stack([mono, mono], axis=1)
    out *= env_ad(n, 0.006, dur * 2.2)[:, None]
    return out


def growl(f, dur):
    n = int(dur * SR)
    s = saw(f, n) + saw(f * 1.011, n)
    t = np.arange(n) / SR
    m = 0.5 + 0.5 * np.sin(2 * np.pi * 5.5 * t)
    g = bp(s, 300, 700) * (1 - m) + bp(s, 700, 1600) * m
    g = softclip(g * 3.0, 3.0)
    g = hp(g, 180)
    return g * env_ad(n, 0.008, dur)


# ---------------------------------------------------------------- synths

def supersaw_chord(midis, dur, attack=0.004, decay=0.35, voices=5,
                   detune=0.009, cutoff=9000, hpf=180):
    n = int(dur * SR)
    out = np.zeros((n, 2))
    for m in midis:
        f = midi(m)
        for ch in range(2):
            for v in range(voices):
                d = detune * (v - (voices - 1) / 2) / max(voices - 1, 1)
                d += (0.002 if ch else -0.002)
                out[:, ch] += saw(f * (1 + d), n)
    out /= len(midis) * voices
    out = hp(lp(out, cutoff), hpf)
    out *= env_ad(n, attack, decay)[:, None]
    return out


def pad_chord(midis, dur, movement=True):
    p = supersaw_chord(midis, dur, attack=0.5, decay=dur * 2.8,
                       voices=5, detune=0.007, cutoff=6000, hpf=180)
    if movement:
        p = filter_morph(p, 1100, 3400, 0.14, rng.random() * 6.28)
    p = chorus(p, rate=0.3, depth_ms=8, mix=0.7)
    return p


def warm_layer(midis, dur):
    n = int(dur * SR)
    out = np.zeros((n, 2))
    for m in midis[:2]:
        f = midi(m - 12)
        s = saw(f, n) * 0.5 + np.sin(2 * np.pi * f * np.arange(n) / SR) * 0.5
        out[:, 0] += s
        out[:, 1] += s
    out /= 2
    out = hp(lp(out, 500), 130)
    out *= env_ad(n, 0.6, dur * 2.5)[:, None]
    return out


def stab_chord(midis, dur=0.24):
    s = supersaw_chord(midis, dur, attack=0.002, decay=0.17,
                       voices=6, detune=0.011, cutoff=10000, hpf=240)
    return softclip(s, 1.4)


def lead_note(m, dur, glide_from=None):
    """v9: a performed lead -- portamento onset, delayed vibrato, slow analog
    drift, breath noise, soft attack and a long legato release."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = midi(m)
    # pitch curve: optional glide in from the previous note, then drift+vibrato
    pitch = np.full(n, f)
    if glide_from is not None and glide_from != f:
        ng = int(0.06 * SR)
        pitch[:ng] = glide_from * (f / glide_from) ** np.linspace(0, 1, min(ng, n))[: n]
    vib_amt = np.clip((t - 0.22) / 0.5, 0, 1) * 0.006          # delayed vibrato
    pitch = pitch * (1 + vib_amt * np.sin(2 * np.pi * 5.2 * t + rng.random() * 6))
    pitch = pitch * (1 + 0.0015 * np.sin(2 * np.pi * 0.6 * t + rng.random() * 6))
    ph = np.cumsum(pitch) / SR
    out = np.zeros((n, 2))
    for ch in range(2):
        s = np.zeros(n)
        for v in range(5):
            d = 0.006 * (v - 2) / 2 + (0.001 if ch else -0.001)
            s += 2.0 * ((ph * (1 + d) + rng.random()) % 1.0) - 1.0
        s += np.sin(2 * np.pi * ph * 0.5) * 1.2
        out[:, ch] = s / 6
    breath = bp(rng.standard_normal(n), 3000, 8000) * 0.02
    out += breath[:, None]
    out = hp(lp(out, 9500), 300)
    out *= env_ad(n, 0.02, dur * 2.0, curve=2.2)[:, None]
    return softclip(out, 1.3)


def dive_note(m, dur):
    n = int(dur * SR)
    prog = np.linspace(0, 1, n)
    f = midi(m + 12) * 2 ** (-np.minimum(prog * 2.2, 1.0))
    s = np.zeros(n)
    for v in range(4):
        det = 1 + 0.01 * (v - 1.5)
        ph = rng.random() + np.cumsum(f * det) / SR
        s += 2.0 * (ph % 1.0) - 1.0
    s = hp(lp(s / 4, 6000), 250)
    s *= env_ad(n, 0.005, dur * 1.4)
    return softclip(s, 1.4)


def key_note(m, dur):
    """v9: e-piano-ish keys -- detuned second voice, in-key 6th harmonic
    (the old flat 7th partial read as out of tune) and a felt-hammer thump."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = midi(m)
    s = np.sin(2 * np.pi * f * t)
    s += 0.4 * np.sin(2 * np.pi * f * 1.0035 * t + 1.1)        # detuned voice
    s += 0.45 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 6)
    s += 0.2 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t * 10)
    s += 0.07 * np.sin(2 * np.pi * 6 * f * t) * np.exp(-t * 14)
    nh = int(0.012 * SR)
    s[:nh] += bp(rng.standard_normal(nh), 900, 3500) * np.linspace(1, 0, nh) * 0.25
    s *= env_ad(n, 0.004, dur * 1.3, curve=2.6)
    return s * 0.75


def arp_note(m, dur=0.13):
    n = int(dur * SR)
    f = midi(m)
    s = saw(f, n) + saw(f * 1.008, n)
    s = hp(lp(s, 6500), 400)
    s *= env_ad(n, 0.002, 0.09)
    return s * 0.5


def string_note(m, dur):
    n = int(dur * SR)
    f = midi(m)
    s = np.zeros((n, 2))
    for ch in range(2):
        s[:, ch] = saw(f * (1 + 0.004 * (ch - 0.5)), n) + saw(f * (1 - 0.006 * (ch + 0.5)), n)
    s = hp(lp(s, 7000), 900)
    s *= env_ad(n, 0.9, dur * 3.0)[:, None]
    return s * 0.4


# ---------------------------------------------------------------- fx sounds

def riser(bars=4):
    """v6 riser: raw saws + noise pushed through a resonant ladder filter
    whose cutoff climbs from a growl to a scream across the whole build."""
    n = int(bars * BAR * SR)
    t = np.arange(n) / SR
    prog = t / t[-1]
    f0 = midi(43)
    src = (saw(f0, n) + saw(f0 * 1.01, n) + saw(f0 * 2.02, n) * 0.7
           + rng.standard_normal(n) * 0.5).astype(np.float32)
    lf = LadderFilter(mode=LadderFilter.Mode.LPF24,
                      cutoff_hz=150.0, resonance=0.62, drive=2.5)
    chunk = 1024
    out = np.zeros(n, dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        p = prog[(i + j) // 2]
        lf.cutoff_hz = float(150.0 * (11000.0 / 150.0) ** (p ** 1.4))
        out[i:j] = lf.process(src[i:j], SR, reset=False)
    swept = out.astype(np.float64) * prog ** 1.4
    tone = np.sin(2 * np.pi * np.cumsum(midi(55) * 2 ** prog) / SR) * prog * 0.25
    return (swept * 0.55 + tone) * 0.7


def sweep_up(dur):
    n = int(dur * SR)
    prog = np.linspace(0, 1, n)
    noise = rng.standard_normal(n)
    chunks = 10
    out = np.zeros(n)
    for i in range(chunks):
        a, b = i * n // chunks, (i + 1) * n // chunks
        c = 400 + 6000 * (i / chunks) ** 2
        out[a:b] = bp(noise[a:b], c * 0.6, c * 1.5 + 300)
    return out * prog ** 1.3 * 0.5


def downlifter():
    n = int(2 * BAR * SR)
    t = np.arange(n) / SR
    prog = t / t[-1]
    f = midi(65) * 2 ** (-prog * 2)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * (1 - prog)
    s += bp(rng.standard_normal(n), 800, 6000) * (1 - prog) ** 2 * 0.4
    return s * 0.4


def impact():
    n = int(1.4 * SR)
    t = np.arange(n) / SR
    f = 56 * np.exp(-t * 1.7) + 27
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.8)
    boom = lp(rng.standard_normal(n), 280) * np.exp(-t * 5) * 0.8
    return softclip(s + boom, 1.5) * 0.9


def vinyl_crackle(dur):
    n = int(dur * SR)
    hiss = bp(rng.standard_normal(n), 2000, 7500) * 0.008
    clicks = np.zeros(n)
    for _ in range(int(dur * 6)):
        i = rng.integers(0, n - 100)
        w = rng.integers(8, 50)
        clicks[i : i + w] += rng.normal(0, 1) * np.exp(-np.arange(w) / (w / 4)) * 0.16
    clicks = hp(clicks, 1400)
    return hiss + clicks


def air_bed(dur, lo=500, hi=3200):
    n = int(dur * SR)
    t = np.arange(n) / SR
    a = bp(rng.standard_normal(n), lo, hi)
    breathe = 0.55 + 0.45 * np.sin(2 * np.pi * 0.07 * t + rng.random() * 6)
    return a * breathe * 0.016


# ---------------------------------------------------------------- vocals

VOICE = "Samantha"


def render_speech(text, path, rate=95):
    try:
        subprocess.run(
            ["say", "-v", VOICE, "-r", str(rate), "--file-format=WAVE",
             "--data-format=LEI16@44100", "-o", path, text],
            check=True, capture_output=True, timeout=30,
        )
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sr, data = wavfile.read(path)
        data = data.astype(np.float64) / 32768.0
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != SR:
            data = signal.resample_poly(data, SR, sr)
        return data / (np.max(np.abs(data)) + 1e-9)
    except Exception as e:
        print(f"  say unavailable ({e}); using synth vowel fallback")
        return synth_vowel(1.2)


def synth_vowel(dur, f0=175.0):
    n = int(dur * SR)
    src = saw(f0, n) + 0.5 * saw(f0 * 1.003, n)
    v = bp(src, 600, 750) * 1.2 + bp(src, 1000, 1250) * 0.8 + bp(src, 2400, 2900) * 0.35
    return v * env_ad(n, 0.15, dur) / (np.max(np.abs(v)) + 1e-9)


def pitch_shift(sig, semitones):
    ratio = 2.0 ** (semitones / 12.0)
    return signal.resample(sig, int(len(sig) / ratio))


def process_vocal(sig, semitones=3):
    v = pitch_shift(sig, semitones)
    v = hp(lp(v, 7500), 280)
    v /= np.max(np.abs(v)) + 1e-9
    v += bp(v, 1800, 4200) * 0.4
    shimmer = pitch_shift(v, 12) * 0.18
    v[: len(shimmer)] += shimmer[: len(v)]
    return v / (np.max(np.abs(v)) + 1e-9)


# ================================================================ arrangement

print("Rendering 'Neon Horizon' v14 (174 BPM, G minor, 4:14)...")

drums = np.zeros((N, 2))
sub_bus = np.zeros((N, 2))
reese_bus = np.zeros((N, 2))
music = np.zeros((N, 2))
atmos = np.zeros((N, 2))
fxbus = np.zeros((N, 2))
vox = np.zeros((N, 2))
room_send = np.zeros((N, 2))
hall_send = np.zeros((N, 2))

# G minor: Gm9 - Eb(add9) - Bb - F  (the reference's i-bVI-bIII-bVII shape)
PAD_CHORDS = [
    [55, 58, 62, 67],
    [55, 58, 63, 67],
    [53, 58, 62, 65],
    [53, 57, 60, 65],
]
COLOR_NOTES = [69, 65, 72, 67]
SUB_ROOTS = [31, 27, 34, 29]

INTRO = range(0, 16)
BUILD1 = range(16, 32)
DROP1 = range(32, 64)
BREAK1 = range(64, 72)        # short breakdown, like the reference
BUILD2 = range(72, 88)        # LONG 16-bar climb, like the reference
DROP2 = range(88, 120)
BRIDGE = range(120, 136)      # doubled: 16 bars of the wub moment
DROP3 = range(136, 160)
OUTRO = range(160, 184)
DROP_BARS = (32, 88, 136)

kick_events = []

# ---- drums ------------------------------------------------------
# Flow fix: two-step dominates; variations land ONLY at phrase positions
# (amen double-kick on bars 3/7 of each 8, displaced snare on bar 7).

PATTERNS = {
    "two_step":  dict(k=[(0, 1.0), (10, 1.0)],
                      s=[(4, 0.95), (12, 0.95)],
                      g=[(7, 0.35), (15, 0.4)]),
    "amen":      dict(k=[(0, 1.0), (2, 0.55), (10, 1.0)],
                      s=[(4, 0.95), (12, 0.95)],
                      g=[(7, 0.35), (9, 0.3), (15, 0.3)]),
    "displaced": dict(k=[(0, 1.0), (6, 0.55), (10, 0.9)],
                      s=[(4, 0.95), (11, 0.9)],
                      g=[(2, 0.25), (7, 0.3), (14, 0.4)]),
}
CYCLE = ["two_step", "two_step", "two_step", "amen",
         "two_step", "two_step", "amen", "displaced"]

SWING = 0.006


def drum_bar(buf, bar, energy=1.0, fill=False, shakers=True, tambs=False,
             congas=False, rides=False, chop=False, dense=False,
             straight=False):
    """straight=True (v14, for builds): always the plain two-step pattern --
    no displaced/amen variation bars (their early snares read as 'off beat'
    in a build) -- and no swing or timing jitter anywhere."""
    SW = 0.0 if straight else SWING
    J = (lambda ms: 0.0) if straight else jit
    if chop:
        place(buf, snare(), bar_t(bar, 4), vel(0.9 * energy))
        place(buf, snare(0.8), bar_t(bar, 6) + J(3), vel(0.55 * energy))
        place(buf, kick(), bar_t(bar, 8), energy)
        kick_events.append((bar_t(bar, 8), 1.0))
        place(buf, snare(), bar_t(bar, 12), vel(0.95 * energy))
        kick_events.append((bar_t(bar, 12), 0.7))
        for s in range(0, 16, 2):
            place(buf, hat(), bar_t(bar, s) + (SW if s % 4 == 2 else 0) + J(2),
                  vel(0.35 * energy), pan=rng.uniform(-0.2, 0.2))
        return
    pat = PATTERNS["two_step"] if straight else PATTERNS[CYCLE[bar % 8]]
    for s, g in pat["k"]:
        place(buf, kick(), bar_t(bar, s), g * energy)
        kick_events.append((bar_t(bar, s), g))
    for i, (s, g) in enumerate(pat["s"]):
        place(buf, snare(), bar_t(bar, s), vel(g * energy, 0.06))
        kick_events.append((bar_t(bar, s), 0.7))
        # consistent ruff before the second snare every 4th bar
        if bar % 4 == 2 and i == 1 and not straight:
            place(buf, ghost(), bar_t(bar, s) - 0.032, vel(0.4 * energy, 0.15))
    for s, g in pat["g"]:
        place(buf, ghost(), bar_t(bar, s) + SW + J(3), vel(g * energy, 0.25))
    if bar % 8 == 6:
        rs = rev_snare()
        place(buf, rs, bar_t(bar + 1) - len(rs) / SR, 0.4 * energy)
    # dense accented 16th hats in the drops (reference style); airier
    # 8th-note hats everywhere else, as the earlier versions had
    if dense:
        for s in range(16):
            g = (0.5 if s % 4 == 0 else 0.34) if s % 2 == 0 else 0.18
            sw = SW if s % 2 == 1 else 0
            place(buf, hat(), bar_t(bar, s) + sw + J(2), vel(g * energy, 0.25),
                  pan=0.18 if s % 4 else -0.12)
    else:
        for s in range(0, 16, 2):
            g = 0.48 if s % 4 == 0 else 0.28
            sw = SW if s % 4 == 2 else 0
            place(buf, hat(), bar_t(bar, s) + sw + J(2), vel(g * energy, 0.25),
                  pan=0.18 if s % 4 else -0.12)
    place(buf, hat(True), bar_t(bar, 14) + SW, vel(0.26 * energy), pan=0.25)
    if shakers:
        for s in range(16):
            sw = SW if s % 2 == 1 else 0
            place(buf, shaker(), bar_t(bar, s) + sw + J(2.5),
                  vel((0.28 if s % 2 else 0.17) * energy, 0.3), pan=-0.3)
    if tambs:
        for s in (2, 6, 10, 14):
            place(buf, tamb(), bar_t(bar, s) + SWING + jit(2), vel(0.28 * energy, 0.25), pan=0.35)
        if bar % 2 == 1:
            place(buf, rim(), bar_t(bar, 9) + jit(3), vel(0.3 * energy), pan=-0.2)
    if congas:
        for s, f in ((1, 392), (5, 330), (9, 392), (13, 294)):
            place(buf, conga(f), bar_t(bar, s) + SWING + jit(3),
                  vel(0.26 * energy, 0.25), pan=0.3 if s % 8 < 4 else -0.3)
    if rides:
        for s in range(0, 16, 2):
            place(buf, ride(), bar_t(bar, s) + jit(2), vel(0.3 * energy, 0.2), pan=0.3)
    if fill:
        for s, g in ((11, 0.45), (13, 0.55), (14, 0.7), (15, 0.9)):
            place(buf, snare(1.1), bar_t(bar, s) + J(2), vel(g * energy, 0.12))
        if bar % 16 == 15:
            for i in range(4):
                place(buf, snare(1.05), bar_t(bar, 14 + i * 0.5), 0.35 + 0.1 * i)


def build_climax(last_bar):
    """v13: a four-bar climax, dead on the grid (no swing/jitter -- that read
    as 'out of time'): quarters -> offbeat 8th snares -> 16th roll -> 32nds."""
    b4, b3, b2, b1 = last_bar - 3, last_bar - 2, last_bar - 1, last_bar
    # bar -4: four-on-the-floor kicks settle the pulse
    for i, s in enumerate(range(0, 16, 4)):
        place(drums, kick(), bar_t(b4, s), 0.8 + 0.03 * i)
        kick_events.append((bar_t(b4, s), 0.85))
    for s in (4, 12):
        place(drums, snare(), bar_t(b4, s), 0.8)
    for s in range(0, 16, 2):
        place(drums, hat(), bar_t(b4, s), 0.3)
    # bar -3: kicks stay, snares answer on the offbeat 8ths
    for i, s in enumerate(range(0, 16, 4)):
        place(drums, kick(), bar_t(b3, s), 0.85 + 0.03 * i)
        kick_events.append((bar_t(b3, s), 0.9))
    for i, s in enumerate(range(2, 16, 4)):
        place(drums, snare(1.0), bar_t(b3, s), 0.4 + 0.06 * i)
        if s + 2 < 16:  # v14: keep the open hats inside the bar
            place(drums, hat(True), bar_t(b3, s + 2), 0.25)
    # bar -2: 16th-note snare roll under quarter kicks
    for i, s in enumerate(range(0, 16, 4)):
        place(drums, kick(), bar_t(b2, s), 0.9 + 0.02 * i)
        kick_events.append((bar_t(b2, s), 0.95))
    for i in range(16):
        place(drums, snare(1.0 + 0.01 * i), bar_t(b2, i), 0.33 + 0.022 * i)
    # bar -1: 8th kicks into a 16th->32nd roll, one last accent before the gate
    for s in range(0, 8, 2):
        place(drums, kick(), bar_t(b1, s), 0.95)
        kick_events.append((bar_t(b1, s), 1.0))
    steps = list(np.arange(0, 6, 1.0)) + list(np.arange(6, 10, 0.5))
    for i, s in enumerate(steps):
        place(drums, snare(0.95 + 0.03 * i), bar_t(b1, s), 0.42 + 0.042 * i)
    place(drums, snare(1.3), bar_t(b1, 10), 1.0)


intro_drums = np.zeros((int(bar_t(16) * SR) + SR, 2))
for b in range(8, 16):
    drum_bar(intro_drums, b, energy=0.75, shakers=False, fill=(b == 15))
intro_drums = lp(intro_drums, 1100)
fade_in = np.linspace(0.4, 1.0, len(intro_drums))[:, None]
drums[: len(intro_drums)] += intro_drums * fade_in * 0.6

for b in range(16, 28):
    drum_bar(drums, b, energy=0.95, shakers=False, fill=(b % 8 == 7),
             straight=True)
build_climax(31)

for b in DROP1:
    drum_bar(drums, b, energy=(1.05 if b < 34 else 1.0),
             fill=(b % 8 == 7 and b not in (47, 63)),
             tambs=(b >= 48), congas=(b >= 56),
             rides=(b >= 48), chop=(b in (47, 63)), dense=True)
# long climb: drums fade in filtered, open up, then accelerate into the roll.
# v14: the first two bars are hats-only -- the lone low-passed kick/snare
# thumps at bar 72 read as a stray hit that "shouldn't be there" (1:39).
b2_drums = np.zeros((N, 2))
for b in (72, 73):
    for s in range(0, 16, 2):
        place(b2_drums, hat(), bar_t(b, s), 0.42 if s % 4 == 0 else 0.26,
              pan=0.18 if s % 4 else -0.12)
for b in range(74, 80):
    drum_bar(b2_drums, b, energy=0.6 + 0.06 * (b - 74), shakers=False,
             straight=True)
a, bb = int(bar_t(72) * SR), int(bar_t(80) * SR)
b2_drums[a:bb] = lp(b2_drums[a:bb], 1500)
b2_drums[a:bb] *= np.linspace(0.5, 1.0, bb - a)[:, None]
drums += b2_drums
for b in range(80, 84):
    drum_bar(drums, b, energy=0.85 + 0.03 * (b - 80), shakers=False,
             fill=(b == 83), straight=True)
build_climax(87)

for b in DROP2:
    drum_bar(drums, b, energy=(1.05 if b < 90 else 1.0),
             fill=(b % 8 == 7 and b not in (103, 119)),
             tambs=(b >= 96), congas=(b >= 104),
             rides=(b >= 112), chop=(b in (103, 119)), dense=True)

for b in range(120, 132):
    place(drums, kick(), bar_t(b, 0), 0.8)
    kick_events.append((bar_t(b, 0), 0.8))
    place(drums, snare(0.85), bar_t(b, 8), 0.75)
    kick_events.append((bar_t(b, 8), 0.6))
    for s in (4, 12):
        place(drums, ghost(), bar_t(b, s) + SWING, vel(0.3, 0.3))
    # hats keep the pulse; density doubles in the bridge's second half
    step = 2 if b >= 128 else 4
    for s in range(0, 16, step):
        place(drums, hat(), bar_t(b, s) + jit(2), vel(0.2, 0.25), pan=0.15)
    if b >= 128 and b % 2 == 1:
        place(drums, kick(), bar_t(b, 10), 0.55)
        kick_events.append((bar_t(b, 10), 0.5))
build_climax(135)

for b in DROP3:
    drum_bar(drums, b, energy=(1.05 if b < 138 else 1.0),
             fill=(b % 8 == 7 and b != 159),
             tambs=(b >= 144), congas=(b >= 152), rides=(b >= 144),
             chop=(b == 159), dense=True)
for b in OUTRO:
    if b < 172:
        drum_bar(drums, b, energy=0.88, shakers=False, fill=(b == 171))
    elif b < 178:
        for s in (4, 12):
            place(drums, snare(0.8), bar_t(b, s), vel(0.45))
        for s in range(0, 16, 2):
            place(drums, hat(), bar_t(b, s) + jit(2), vel(0.22, 0.3), pan=0.15)

for b in (16, 32, 64, 88, 120, 128, 136, 160):
    place(drums, crash(), bar_t(b), 0.7)
    rc = rev_crash()
    place(fxbus, rc, bar_t(b) - len(rc) / SR, 0.5)
    place(hall_send, np.stack([rc, rc], axis=1), bar_t(b) - len(rc) / SR, 0.4)

room_send += drums * 0.16

# ---- bass -------------------------------------------------------
# Flow fix: each 8-bar block commits to ONE idea.

SUB_PATTERN = [(0, 5), (6, 2), (8, 5), (14, 2)]
# rolling reese riffs (reference-style): 8th-note groove around root with
# moves to Bb(+3), C(+5), D(+7), Eb(+8), F(+10)
REESE_A = [(0, 0, 2), (2, 0, 2), (4, 0, 2), (6, 3, 2),
           (8, 0, 2), (10, 0, 2), (12, 10, 2), (14, 8, 2)]
REESE_B = [(0, 0, 3), (3, 0, 1), (4, 0, 2), (6, 7, 2),
           (8, 0, 3), (11, 3, 1), (12, 5, 2), (14, 3, 2)]
REESE_C = [(0, 0, 2), (2, 3, 2), (4, 5, 2), (6, 7, 2),
           (8, 8, 4), (12, 10, 2), (14, 7, 2)]
WUB_SLOW = [(0, 16, 0.5)]         # the bridge wub -- the only wobble kept
WUB_DOUBLE = [(0, 16, 1.0)]       # double-rate wobble for the bridge's back half

BEAT_HZ = BPM / 60.0


def sub_bar(bar, gain=1.0):
    root = SUB_ROOTS[bar % 4]
    for s, ln in SUB_PATTERN:
        f = midi(root)
        dur = S16 * ln * 0.95
        place(sub_bus, sub_note(f, dur), bar_t(bar, s), gain)
        place(sub_bus, sub_harm(f, dur), bar_t(bar, s), gain * 0.85)
        place(sub_bus, sub_body(f, dur), bar_t(bar, s), gain * 1.1)


def reese_bar(bar, pattern, movement=0.7, drive=2.4, gain=0.55):
    root = SUB_ROOTS[bar % 4]
    for s, semi, ln in pattern:
        f = midi(snap_scale(root + 12 + semi))     # always in G minor
        note = reese_note(f, S16 * ln * 0.97, movement=movement, drive=drive,
                          lfo_hz=0.35 + 0.08 * (bar % 4), phase=bar * 1.3)
        place(reese_bus, note, bar_t(bar, s), gain)


def wub_bar(bar, rhythm, gain=0.68, drive=3.2, intensity=1.0):
    root = SUB_ROOTS[bar % 4]
    for s, ln, cpb in rhythm:
        f = midi(root + 12)
        note = wub_note(f, S16 * ln * 0.98, rate_hz=BEAT_HZ * cpb,
                        drive=drive, intensity=intensity)
        place(reese_bus, note, bar_t(bar, s), gain)


for b in range(24, 32):
    sub_bar(b, gain=0.55)

# v11: the rolling reese riff is removed everywhere -- the drops ride on
# the clean sub, drums, hook, arp and pads.
for b in DROP1:
    sub_bar(b)

for b in DROP2:
    sub_bar(b)

# bridge: 16 bars of the giant wubs -- slow half, then double-rate half
for b in range(120, 134):
    sub_bar(b, gain=0.6)
    if b < 128:
        wub_bar(b, WUB_SLOW, gain=0.66, drive=2.8)
    else:
        wub_bar(b, WUB_DOUBLE, gain=0.68, drive=2.9)
        if b % 4 == 3:
            place(reese_bus, growl(midi(snap_scale(SUB_ROOTS[b % 4] + 24)), S16 * 3),
                  bar_t(b, 12), 0.26)

# DROP 3: sub-led first block, then the wub callback DOUBLED to 16 bars
# (slow half-time wobble for 8, double-rate with growl accents for 8)
for b in DROP3:
    sub_bar(b)
    if 144 <= b < 152:
        wub_bar(b, WUB_SLOW, gain=0.62, drive=2.8)
    elif b >= 152:
        wub_bar(b, WUB_DOUBLE, gain=0.66, drive=2.9)
        if b % 4 == 3:
            place(reese_bus, growl(midi(snap_scale(SUB_ROOTS[b % 4] + 24)), S16 * 3),
                  bar_t(b, 12), 0.26)
for b in OUTRO:
    if b < 172:
        sub_bar(b, gain=0.9)

n_dr = int(BAR * 8 * SR)
swell = np.sin(np.linspace(0, np.pi, n_dr)) ** 0.7
drone = sub_note(midi(31), BAR * 8)[:n_dr] * swell
place(sub_bus, drone, bar_t(64), 0.28)
# reference trick: the sub fades OUT across the long build so the drop
# lands with full low-end weight (nothing below from bar 80 to the drop)
place(sub_bus, drone * np.linspace(1.0, 0.0, n_dr) ** 0.7, bar_t(72), 0.26)


# ---- pads / keys / stabs / lead / arp / strings -----------------

def pads_for(bars, gain=0.3, warm=True, color=True):
    for b in bars:
        ch = PAD_CHORDS[b % 4] + ([COLOR_NOTES[b % 4]] if color else [])
        place(music, pad_chord(ch, BAR * 1.1), bar_t(b), gain)
        if warm:
            place(music, warm_layer(ch, BAR * 1.05), bar_t(b), gain * 0.5)
        if b % 4 == 0:
            p = pad_chord(ch, BAR * 1.1, movement=False)
            place(hall_send, p, bar_t(b), gain * 0.8)

pads_for(INTRO, 0.36)
pads_for(BUILD1, 0.32)
pads_for(BREAK1, 0.33)
pads_for(BUILD2, 0.32)
pads_for(BRIDGE, 0.3)
pads_for(DROP1, 0.17, warm=False, color=False)     # more glue under drops
pads_for(DROP2, 0.17, warm=False, color=False)
pads_for(DROP3, 0.19, warm=False, color=False)
pads_for(OUTRO, 0.34)

n_intro = int(bar_t(16) * SR)
sweep = np.linspace(0, 1, n_intro) ** 1.4
music[:n_intro] = (lp(music[:n_intro], 1200) * (1 - sweep[:, None])
                   + music[:n_intro] * sweep[:, None])


def stabs_for(bars, gain=0.42, mode="basic"):
    for b in bars:
        ch = [m + 12 for m in PAD_CHORDS[b % 4]]
        if mode == "syncopated":
            hits = ((2, 1.0), (5, 0.7), (10, 0.9)) if b % 2 == 0 else ((6, 0.85), (13, 0.7))
        elif mode == "sparse":
            hits = ((6, 0.85),) if b % 2 == 0 else ()
        else:
            hits = ((2, 1.0), (6, 0.85)) if b % 2 == 0 else ((10, 0.95),)
        for s, g in hits:
            st = stab_chord(ch)
            place(music, st, bar_t(b, s), gain * vel(g, 0.08))
            place(hall_send, st, bar_t(b, s), gain * g * 0.3)
            place(room_send, st, bar_t(b, s), gain * g * 0.25)

# v10: the stab riff (entered at 0:44) is removed from the whole song --
# the arp enters drop 1 earlier and the hook carries the melody instead.

# v8 main theme: chord-aware -- every held note is a chord tone or diatonic
# colour of the bar it sits on (bars cycle Gm / Eb / Bb / F).
HOOK = [
    (0, 0, 74, 6), (0, 6, 72, 2), (0, 8, 70, 8),      # Gm:  D5 C5 Bb4
    (1, 8, 67, 4), (1, 12, 70, 2), (1, 14, 72, 2),    # Eb:  G4 Bb4 C5
    (2, 0, 74, 6), (2, 6, 75, 2), (2, 8, 74, 8),      # Bb:  D5 Eb5 D5
    (3, 8, 69, 4), (3, 12, 72, 4),                    # F:   A4 C5
    (4, 0, 77, 6), (4, 6, 75, 2), (4, 8, 74, 8),      # Gm:  F5 Eb5 D5
    (5, 8, 70, 4), (5, 12, 67, 4),                    # Eb:  Bb4 G4
    (6, 0, 72, 10), (6, 12, 70, 2), (6, 14, 67, 2),   # Bb:  C5(add9) Bb4 G4
    (7, 0, 70, 4), (7, 4, 69, 8),                     # F:   Bb4 resolves to A4
]


def hook_for(start_bar, reps, gain=0.4):
    for r in range(reps):
        prev_m, prev_end = None, None
        for rb, s, m, ln in HOOK:
            start16 = rb * 16 + s
            # portamento from the previous note when the phrase is legato
            glide = midi(prev_m) if (prev_m is not None and prev_end is not None
                                     and start16 - prev_end <= 2) else None
            note = lead_note(m, S16 * ln * 1.35, glide_from=glide)
            note = delay_fx(note, S16 * 6, feedback=0.35, mix=0.3, tone=3800)
            t = bar_t(start_bar + r * 8 + rb, s) + jit(3)
            place(music, note, t, vel(gain, 0.07))
            place(hall_send, note, t, gain * 0.4)
            # soft octave-down double thickens the line without MIDI shrillness
            low = lead_note(m - 12, S16 * ln * 1.35)
            place(music, low, t, gain * 0.28)
            prev_m, prev_end = m, start16 + ln

hook_for(48, 2, gain=0.55)
hook_for(104, 2, gain=0.45)
hook_for(136, 3, gain=0.52)
hook_for(80, 1, gain=0.3)       # theme develops through the long build

# v13: the pitch-dive "siren" is gone; each drop instead gets an accented
# first bass note and a second, answering crash halfway through the bar
for db in DROP_BARS:
    f_root = midi(SUB_ROOTS[db % 4])
    place(sub_bus, sub_note(f_root, S16 * 6), bar_t(db), 0.35)
    place(sub_bus, sub_body(f_root, S16 * 6), bar_t(db), 0.35)
    place(drums, crash(), bar_t(db, 8), 0.3, pan=0.3)

MELODY = [
    (0, 0, 67, 6), (0, 8, 70, 6), (1, 0, 75, 10),     # Gm G4 Bb4 | Eb: Eb5
    (2, 0, 72, 6), (2, 8, 70, 4), (3, 0, 69, 12),     # Bb: C5 Bb4 | F:  A4
    (4, 0, 67, 6), (4, 8, 70, 6), (5, 0, 75, 6), (5, 8, 77, 8),  # Eb5, F5(9th)
    (6, 0, 74, 6), (6, 8, 72, 4), (7, 0, 69, 12),     # Bb: D5 C5  | F:  A4
]
COUNTER = [
    (0, 12, 79, 3), (1, 12, 77, 3), (2, 12, 74, 3),
    (4, 12, 79, 3), (5, 4, 79, 3), (6, 12, 77, 3),
]


def keys_for(start_bar, phrases=1, gain=0.5, counter=False):
    for p in range(phrases):
        for rb, s, m, ln in MELODY:
            note = key_note(m, S16 * ln * 1.4)
            t = bar_t(start_bar + p * 8 + rb, s) + jit(4)
            place(music, note, t, vel(gain, 0.1), pan=0.1)
            place(hall_send, note, t, gain * 0.55)
        if counter and p >= 1:
            for rb, s, m, ln in COUNTER:
                note = key_note(m, S16 * ln * 1.6)
                t = bar_t(start_bar + p * 8 + rb, s) + jit(4)
                place(music, note, t, vel(gain * 0.6, 0.12), pan=-0.25)
                place(hall_send, note, t, gain * 0.5)

keys_for(64, phrases=1)
keys_for(72, phrases=1, gain=0.42)      # melody keeps developing into the build
keys_for(8, phrases=1, gain=0.38)
keys_for(120, phrases=1, gain=0.3)      # bridge keys tie it to the breakdown
keys_for(128, phrases=1, gain=0.28)     # and keep going through the back half
keys_for(160, phrases=2, gain=0.4, counter=True)


def arp_bars(bars, gain=0.3, echo_send=0.12):
    for b in bars:
        ch = [m + 24 for m in PAD_CHORDS[b % 4]]
        seq = [0, 1, 2, 3, 2, 1]
        for s in range(16):
            m = ch[seq[s % len(seq)] % len(ch)]
            note = arp_note(m)
            sw = SWING if s % 2 == 1 else 0
            place(music, note, bar_t(b, s) + sw, vel(gain, 0.2),
                  pan=0.35 if s % 2 else -0.35)
            place(hall_send, note, bar_t(b, s), echo_send)

# overlay arrangement: the arp is a constant thread, growing through each
# drop and gluing the bridge into drop 3, instead of appearing in blocks
arp_bars(range(24, 32), gain=0.14, echo_send=0.08)
arp_bars(range(36, 48), gain=0.16)
arp_bars(range(48, 64), gain=0.26)
arp_bars(range(96, 104), gain=0.16)
arp_bars(range(104, 120), gain=0.26)
arp_bars(range(120, 136), gain=0.12, echo_send=0.08)
arp_bars(range(140, 160), gain=0.26)

for b in list(range(48, 64, 4)) + list(range(104, 120, 4)) + list(range(144, 160, 4)):
    top = PAD_CHORDS[b % 4][3] + 12
    place(music, string_note(top, BAR * 4.2), bar_t(b), 0.13)
    place(hall_send, string_note(top, BAR * 4.2), bar_t(b), 0.2)

for b in (40, 48, 56, 76, 80, 96, 104, 112, 144, 152):
    place(fxbus, sweep_up(BAR), bar_t(b - 1), 0.3)

# ---- atmosphere -------------------------------------------------

crackle = vinyl_crackle(TRACK_LEN)
air = air_bed(TRACK_LEN)
level = np.zeros(N)
for rng_bars, lv in ((INTRO, 0.5), (BUILD1, 0.55), (DROP1, 0.2), (BREAK1, 0.8),
                     (BUILD2, 0.55), (DROP2, 0.2), (BRIDGE, 0.7),
                     (DROP3, 0.2), (OUTRO, 0.65)):
    a, b = int(bar_t(rng_bars.start) * SR), min(int(bar_t(rng_bars.stop) * SR), N)
    level[a:b] = lv
level = lp(level, 2, order=2)
atmos[:, 0] += (crackle + air)[:N] * level
atmos[:, 1] += (vinyl_crackle(TRACK_LEN) + air_bed(TRACK_LEN))[:N] * level

# ---- transition fx (risers now into breakdowns too, for flow) ----

for b in (28, 84, 132):
    r = riser(4)
    place(fxbus, r, bar_t(b), 0.62)
    place(hall_send, np.stack([r, r], axis=1), bar_t(b), 0.28)
# extra slow 8-bar riser spanning the whole long build, like the reference
r8 = riser(8)
place(fxbus, r8, bar_t(80), 0.32)
for b in (62, 118):                    # gentle 2-bar risers into the breaks
    r = riser(2)
    place(fxbus, r, bar_t(b), 0.3)
for b in DROP_BARS:
    place(fxbus, impact(), bar_t(b), 1.05)
for b in (64, 120, 160):
    place(fxbus, downlifter(), bar_t(b), 0.5)

place(fxbus, crash(), bar_t(178), 0.4)
end_n = int(5 * BAR * SR)
end_t = np.arange(end_n) / SR
end_sub = np.sin(2 * np.pi * midi(31) * end_t) * env_ad(end_n, 1.5, 5.0)
place(fxbus, end_sub, bar_t(178), 0.4)

# ---- vocals -----------------------------------------------------

print("Rendering vocals...")
os.makedirs("vocals", exist_ok=True)
v_hold = process_vocal(render_speech("hold on", "vocals/hold_on.wav", rate=88), 3)
v_alone = process_vocal(render_speech("we're not alone", "vocals/alone.wav", rate=92), 3)
v_closer = process_vocal(render_speech("closer", "vocals/closer.wav", rate=100), 4)

DOTTED8 = S16 * 6


def vocal_place(sig, t, gain=0.5, echo=True):
    # echoes now come from a clean plugin Delay on the whole vocal bus
    s = np.stack([sig, np.roll(sig, int(0.014 * SR))], axis=1)
    place(vox, s, t, gain)
    place(hall_send, s, t, gain * 0.65)
    place(room_send, s, t, gain * 0.3)


# v13: no vocals at all before the first drop -- the first voice is heard
# in the breakdown

# breakdown and build: the two phrases that work, traded
vocal_place(v_hold, bar_t(65), 0.62)
vocal_place(v_alone, bar_t(69), 0.58)
vocal_place(v_hold, bar_t(73), 0.5)
vocal_place(v_alone, bar_t(77), 0.58)

# bridge: a phrase for each half of the doubled section
vocal_place(v_hold, bar_t(121), 0.55)
vocal_place(v_alone, bar_t(129), 0.5)

# "hold on" whisper into drop 2's build only (nothing before drop 1)
vocal_place(v_hold, bar_t(84), 0.4)

# "closer" delay-throws at drop 2 and drop 3 turnarounds
for b in (95, 111, 151):
    throw = np.stack([v_closer, np.roll(v_closer, int(0.014 * SR))], axis=1)
    throw = delay_fx(throw, DOTTED8, feedback=0.55, mix=0.9, taps=8, tone=3000)
    place(vox, throw, bar_t(b, 12), 0.42)
    place(hall_send, throw, bar_t(b, 12), 0.4)

# rhythmic chop texture riding the drops (quiet, dry-ish)
chop_syl = v_alone[: int(0.13 * SR)]
for bars in (range(36, 48), range(92, 104), range(140, 152)):
    for b in bars:
        if b % 2 == 0:
            c1 = pitch_shift(chop_syl, 7)[: int(0.1 * SR)]
            c1 = c1 * env_ad(len(c1), 0.003, 0.08)
            c2 = pitch_shift(chop_syl, 12)[: int(0.1 * SR)]
            c2 = c2 * env_ad(len(c2), 0.003, 0.08)
            place(vox, np.stack([c1, c1], axis=1), bar_t(b, 7), 0.16)
            place(vox, np.stack([c2, c2], axis=1), bar_t(b + 1, 15), 0.13)
            place(hall_send, np.stack([c1, c1], axis=1), bar_t(b, 7), 0.12)


vocal_place(v_alone, bar_t(168), 0.45)
vocal_place(v_hold, bar_t(176), 0.35)

# ---- pre-drop silence gates -------------------------------------

gate = np.ones(N)
edge = int(0.004 * SR)
for db in DROP_BARS:
    a = int(bar_t(db - 1, 10.5) * SR)
    b = int((bar_t(db) - 0.012) * SR)
    gate[a:b] = 0.0
    gate[a - edge : a] = np.linspace(1, 0, edge)
    gate[b : b + edge] = np.linspace(0, 1, edge)
for buf in (drums, sub_bus, reese_bus, music, atmos):
    buf *= gate[:, None]

# ---- sidechain + vocal ducking ---------------------------------

print("Mixing...")
duck = np.ones(N)
rel = int(0.1 * SR)
shape = np.linspace(1, 0, rel) ** 1.5
for t, w in kick_events:
    i = int(t * SR)
    if i + rel < N:
        duck[i : i + rel] = np.minimum(duck[i : i + rel], 1 - 0.6 * w * shape)
sub_bus *= 1 - (1 - duck[:, None]) * 0.7   # softer duck: bassline sings between kicks
reese_bus *= 1 - (1 - duck[:, None]) * 0.7
music *= 1 - (1 - duck[:, None]) * 0.35

venv = lp(np.abs(vox).mean(axis=1), 3, order=2)
venv = np.clip(venv / (np.max(venv) + 1e-9) * 3.5, 0, 1)
music *= (1 - 0.35 * venv)[:, None]

# ---- plugin FX layer --------------------------------------------

print("Applying plugin FX (TAL-Reverb-4, TAL-Chorus-LX, JUCE chains)...")

# vocal bus: clean tempo-synced dotted-eighth delay
vox = fx(vox, Pedalboard([Delay(delay_seconds=DOTTED8, feedback=0.42, mix=0.32)]))

# drum bus: glue compression + tape-style saturation
drums = fx(drums, Pedalboard([
    Compressor(threshold_db=-10, ratio=2.5, attack_ms=12, release_ms=130),
    Distortion(drive_db=4),
]))

# Juno chorus on the musical bus and the reese/wub bus
tal_chorus_music = load_plugin(os.path.join(VST3_DIR, "TAL-Chorus-LX.vst3"))
try_set(tal_chorus_music, dry_wet=0.35, stereo=True, chorus_1=True, chorus_2=False)
music = fx(music, tal_chorus_music)

tal_chorus_bass = load_plugin(os.path.join(VST3_DIR, "TAL-Chorus-LX.vst3"))
try_set(tal_chorus_bass, dry_wet=0.2, stereo=True, chorus_1=False, chorus_2=True)
reese_bus = fx(reese_bus, tal_chorus_bass)
# keep the bass bottom mono after the chorus widening
_low = lp(reese_bus, 200, order=2)
reese_bus = (reese_bus - _low) + np.stack([_low.mean(axis=1)] * 2, axis=1)

# TAL-Reverb-4 sends: lush modulated hall + tight room
tal_hall = load_plugin(os.path.join(VST3_DIR, "TAL-Reverb-4.vst3"))
try_set(tal_hall, dry=0.0, wet=70.0, size=85.0, damp=35.0, low_cut_freq=250.0,
        modulation_rate=60.0, modulation_depth=35.0, diffuse=100.0,
        stereo_width=100.0, delay="0.020 s")
hall_wet = fx(hp(hall_send, 250, order=2), tal_hall)[:N]

tal_room = load_plugin(os.path.join(VST3_DIR, "TAL-Reverb-4.vst3"))
try_set(tal_room, dry=0.0, wet=55.0, size=28.0, damp=45.0, low_cut_freq=300.0,
        modulation_depth=10.0, stereo_width=80.0)
room_wet = fx(hp(room_send, 300, order=2), tal_room)[:N]

# ---- mix bus ----------------------------------------------------

mix = (drums * 1.0
       + sub_bus * 1.45
       + reese_bus * 1.15
       + music * 1.05
       + atmos * 0.9
       + fxbus * 0.75
       + vox * 1.15
       + room_wet * 0.7
       + hall_wet * 0.9)

mix += softclip(drums * 3.2, 3.0) * 0.06

low = lp(mix, 120, order=4)
high = mix - low
low_m = low.mean(axis=1)
mix = high + np.stack([low_m, low_m], axis=1)

# reference-matched tone: low tilt, big mid/presence lift shaped to the
# example's drop spectrum (kick band ~2 dB under sub, mids -14, himids -20)
mix = mix + 0.4 * lp(mix, 150, order=2)
mix = mix + 0.55 * bp(mix, 60, 130, order=2)
mix = mix + 0.6 * bp(mix, 350, 3000, order=2)
mix = mix + 0.45 * bp(mix, 1800, 7000, order=2)
mix = mix - 0.3 * hp(mix, 10000, order=2)

# ---- mastering chain (JUCE compressor + limiter) ----------------

mix /= np.max(np.abs(mix))
mix *= 0.5
mix = fx(mix, Pedalboard([
    Compressor(threshold_db=-16, ratio=2.0, attack_ms=30, release_ms=250),
]))
mix = hp(mix, 24, order=2)
# two-stage clipping into the limiter -- backed off again in v14: the bigger
# v13 climaxes/drop-starts were audibly clipping, so the drive is eased to
# keep those moments above ~9 dB crest
mix *= 4.4
mix = soft_clip_stage(mix, thresh=0.82)
mix *= 1.3
mix = soft_clip_stage(mix, thresh=0.8)
mix = fx(mix, Pedalboard([Limiter(threshold_db=-1.0, release_ms=100)]))
mix *= 0.89 / max(np.max(np.abs(mix)), 1e-9)

fade_start = int(bar_t(176) * SR)
n_fade = N - fade_start
fade_curve = 0.5 * (1 + np.cos(np.linspace(0, np.pi, n_fade)))
mix[fade_start:] *= fade_curve[:, None]

out = np.zeros((N, 2))
out[: len(mix)] = mix[:N]

wavfile.write("neon_horizon_14.wav", SR, (out * 32767).astype(np.int16))
rms = 20 * np.log10(np.sqrt(np.mean(out ** 2)) + 1e-12)
print(f"Done: neon_horizon_14.wav  ({N / SR:.1f}s, peak {np.max(np.abs(out)):.2f}, "
      f"RMS {rms:.1f} dBFS)")
