#!/usr/bin/env python3
"""Procedural soundtrack for the 60s anime fight short.
Layers: wind/drone ambience, taiko drums, kicks/snares, risers,
impacts synced to cuts, climax stabs, outro pad. 48kHz stereo WAV.
"""
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
DUR = 60.0
N = int(SR * DUR)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- helpers
def add(buf, sig, t0, gain=1.0):
    i = int(t0 * SR)
    if i >= len(buf):
        return
    n = min(len(sig), len(buf) - i)
    if n > 0:
        buf[i:i + n] += sig[:n] * gain

def exp_env(n, a=0.002, d=0.3, floor=0.0):
    """attack-decay envelope, length n samples"""
    t = np.arange(n) / SR
    at = np.clip(t / max(a, 1e-6), 0, 1)
    dc = np.exp(-np.maximum(t - a, 0) / max(d, 1e-6))
    return at * dc * (1 - floor) + floor * at

def noise(n):
    return rng.standard_normal(n)

def lp(x, fc, order=4):
    sos = signal.butter(order, min(fc, SR / 2 * 0.98), 'low', fs=SR, output='sos')
    return signal.sosfilt(sos, x)

def hp(x, fc, order=4):
    sos = signal.butter(order, max(fc, 10), 'high', fs=SR, output='sos')
    return signal.sosfilt(sos, x)

def bp(x, f1, f2, order=4):
    sos = signal.butter(order, [max(f1, 10), min(f2, SR / 2 * 0.98)], 'band', fs=SR, output='sos')
    return signal.sosfilt(sos, x)

def sweep_lp(x, f_start, f_end, chunks=48):
    """time-varying lowpass via chunked filtering with equal-power xfade"""
    n = len(x)
    out = np.zeros(n)
    edges = np.linspace(0, n, chunks + 1).astype(int)
    win = None
    for c in range(chunks):
        a, b = edges[c], edges[c + 1]
        if b <= a:
            continue
        f = f_start * (f_end / f_start) ** (c / max(chunks - 1, 1))
        seg = lp(x[max(a - 512, 0):b], f)
        seg = seg[-(b - a):]
        if win is None:
            out[a:b] = seg
        else:
            k = min(512, b - a)
            fade = np.linspace(0, 1, k)
            out[a:a + k] = out[a:a + k] * (1 - fade) + seg[:k] * fade
            out[a + k:b] = seg[k:]
        win = True
    return out

def sine(freq, dur, phase=0.0):
    t = np.arange(int(dur * SR)) / SR
    return np.sin(2 * np.pi * freq * t + phase)

def saw(freq, dur):
    t = np.arange(int(dur * SR)) / SR
    return signal.sawtooth(2 * np.pi * freq * t)

# ---------------------------------------------------------------- instruments
def kick(amp=1.0):
    d = 0.32
    n = int(d * SR)
    t = np.arange(n) / SR
    f = 50 + 130 * np.exp(-t / 0.02)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.11)
    click = lp(noise(n), 3000) * np.exp(-t / 0.006) * 0.35
    return (body + click) * amp

def taiko(amp=1.0, pitch=95.0):
    d = 0.55
    n = int(d * SR)
    t = np.arange(n) / SR
    f = pitch * (1 + 0.35 * np.exp(-t / 0.03))
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.17)
    skin = lp(noise(n), 900) * np.exp(-t / 0.05) * 0.5
    return (body + skin) * amp

def snare(amp=1.0):
    d = 0.22
    n = int(d * SR)
    t = np.arange(n) / SR
    nz = bp(noise(n), 1400, 7000) * np.exp(-t / 0.07)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05) * 0.5
    return (nz + tone) * amp

def clang(amp=1.0, base=1150):
    d = 0.3
    n = int(d * SR)
    t = np.arange(n) / SR
    s = np.zeros(n)
    for k, r in enumerate([1.0, 1.43, 1.97, 2.61]):
        s += np.sin(2 * np.pi * base * r * t) * np.exp(-t / (0.12 / (1 + 0.4 * k))) / (k + 1)
    s += hp(noise(n), 3000) * np.exp(-t / 0.02) * 0.5
    return s * amp

def sub_boom(amp=1.0, dur=1.6, f0=95, f1=32):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t / (dur * 0.18))
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / (dur * 0.35))
    rumble = lp(noise(n), 140) * np.exp(-t / (dur * 0.4)) * 0.7
    return (body * 1.0 + rumble) * amp

def whoosh(dur=0.55, amp=1.0, rise=True):
    n = int(dur * SR)
    x = noise(n)
    x = sweep_lp(x, 6000, 350, chunks=32) if rise else sweep_lp(x, 350, 6000, chunks=32)
    env = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.5
    return x * env * amp

def riser(dur=4.0, amp=1.0, f0=280, f1=2600):
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = (t / dur) ** 2.0
    # noise sweep up
    nz = hp(noise(n), 900) * env * 0.55
    # tonal sweep
    f = f0 * (f1 / f0) ** ((t / dur) ** 1.3)
    ph = 2 * np.pi * np.cumsum(f) / SR
    tone = np.sin(ph) * env * 0.5
    trem = 1 + 0.25 * np.sin(2 * np.pi * (2 + 10 * t / dur) * t)
    return (nz + tone) * trem * amp

def rev_cymbal(dur=1.5, amp=1.0):
    n = int(dur * SR)
    x = hp(noise(n), 4000)
    env = np.linspace(0, 1, n) ** 2.5
    return x * env * amp

def stab(freqs, dur=0.35, amp=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.zeros(n)
    for f in freqs:
        s += saw(f, dur) + 0.5 * saw(f * 1.005, dur)
    env = np.exp(-t / (dur * 0.3)) * np.clip(t / 0.005, 0, 1)
    s = lp(s * env, 2600)
    return s / max(len(freqs), 1) * amp

def pluck(freq, dur=1.2, amp=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = (np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(4 * np.pi * freq * t)
         + 0.15 * np.sin(6 * np.pi * freq * t))
    return s * np.exp(-t / (dur * 0.3)) * amp

def heartbeat(dur=1.6, amp=1.0, rate=1.0):
    out = np.zeros(int(dur * SR))
    for k, off in enumerate([0.0, 0.42 / rate]):
        th = sine(58 - 8 * k, 0.28) * exp_env(int(0.28 * SR), 0.004, 0.07)
        add(out, th, off, 1.0 if k == 0 else 0.7)
    return out * amp

def wind_layer(n, fc=420):
    a = lp(noise(n), fc)
    b = lp(noise(n), fc)
    lfo = 0.55 + 0.45 * np.sin(2 * np.pi * 0.06 * np.arange(n) / SR + 1.2)
    lfo2 = 0.55 + 0.45 * np.sin(2 * np.pi * 0.043 * np.arange(n) / SR)
    return a * lfo, b * lfo2

# ---------------------------------------------------------------- arrangement
dry = np.zeros(N)      # drums / direct
wet_send = np.zeros(N)  # to reverb
bass = np.zeros(N)
pad = np.zeros(N)

# --- ambience 0-16 & 47.5-60
def ambience_gain(t):
    if t < 12: return 1.0
    if t < 16: return 0.6
    if t < 25.5: return 0.35
    if t < 30.5: return 0.12
    if t < 41.5: return 0.25
    if t < 47.5: return 0.3
    if t < 53.5: return 0.85
    return 1.0

# wind runs whole track with time-varying gain (chunked for smoothness)
wl, wr = wind_layer(N)
tgrid = np.arange(N) / SR
gain_w = np.interp(tgrid,
                   [0, 4, 12, 16, 25.4, 25.5, 30.5, 41.5, 47.5, 53.5, 57, 60],
                   [0.30, 0.34, 0.22, 0.14, 0.14, 0.05, 0.10, 0.12, 0.30, 0.34, 0.30, 0.0])
wind_l = wl * gain_w * 0.55
wind_r = wr * gain_w * 0.55

# drone: low ominous pad, sections 0-25.5 (minus break), 30.5-41.5, 47.5-60
def drone(n0, n1, base=55.0, amp=0.5):
    n = n1 - n0
    t = np.arange(n) / SR
    s = (np.sin(2 * np.pi * base * t) * 0.5 +
         np.sin(2 * np.pi * base * 1.006 * t + 0.7) * 0.4 +
         np.sin(2 * np.pi * base * 1.5 * t + 1.9) * 0.18 +
         np.sin(2 * np.pi * base * 2.0 * t + 0.3) * 0.10)
    fade = np.clip(np.minimum(t / 1.0, (n / SR - t) / 1.0), 0, 1)
    return s * fade * amp

add(pad, drone(0, int(25.5 * SR), 55.0, 0.30), 0.0, 1.0)
add(pad, drone(int(30.5 * SR), int(41.5 * SR), 61.74, 0.26), 30.5, 1.0)
add(pad, drone(int(47.5 * SR), N, 55.0, 0.30), 47.5, 1.0)

# --- Section A: intro 0-12
add(dry, sub_boom(0.9, 1.8), 0.05, 0.8)
add(wet_send, sub_boom(0.5, 2.2), 0.05, 0.6)
add(dry, sub_boom(0.8, 1.6), 4.0, 0.7)          # cut to hero
add(dry, taiko(0.55, 88), 4.0, 1.0)
add(wet_send, taiko(0.3, 88), 4.0, 1.0)
add(dry, taiko(0.5, 92), 6.0, 1.0)
add(dry, whoosh(0.5, 0.5, rise=False), 7.6, 1.0)  # into villain
add(dry, taiko(0.6, 85), 8.0, 1.0)
add(dry, sub_boom(0.6, 1.4), 8.0, 0.6)

# --- Section B: tension 8-16.5
for i, t in enumerate(np.arange(8.0, 12.0, 1.0)):
    add(dry, taiko(0.5 + 0.06 * i, 90), t, 1.0)
for t in np.arange(12.0, 16.5, 0.5):
    add(dry, taiko(0.5, 92), t, 1.0)
    add(dry, kick(0.55), t, 1.0)
for t in np.arange(13.0, 16.5, 1.0):
    add(dry, snare(0.3), t, 1.0)
add(dry, whoosh(0.6, 0.7, rise=True), 11.5, 1.0)     # dash cut
add(dry, whoosh(0.45, 0.6, rise=True), 15.9, 1.0)    # into impact

# --- Section C: combat 16.5-25.5 (groove)
groove = np.arange(16.5, 25.5, 0.5)
for i, t in enumerate(groove):
    add(dry, kick(0.95), t, 1.0)
    if i % 4 == 2:
        add(dry, snare(0.6), t, 1.0)
        add(wet_send, snare(0.3), t, 1.0)
    add(dry, taiko(0.45, 88), t, 1.0) if i % 2 == 0 else None
# bass pulses
for t in groove:
    add(bass, saw(55.0, 0.22) * exp_env(int(0.22 * SR), 0.004, 0.09), t, 0.5)
# accents on cuts
add(dry, clang(0.8), 16.5, 1.0)
add(wet_send, clang(0.5), 16.5, 1.0)
add(dry, sub_boom(1.0, 1.7), 16.5, 0.9)             # first big impact
add(wet_send, sub_boom(0.5, 2.0), 16.5, 0.7)
add(dry, clang(0.6, 980), 21.0, 1.0)
add(dry, kick(1.0), 21.0, 1.0)
add(dry, whoosh(0.4, 0.5, rise=False), 20.6, 1.0)

# --- Break 25.5: hard stop + heartbeat + tinnitus
add(dry, sub_boom(0.7, 1.2), 25.5, 0.7)
add(wet_send, sub_boom(0.45, 1.6), 25.5, 0.8)
hb = heartbeat(1.7, 0.8)
add(dry, hb, 25.7, 1.0)
add(dry, hb, 27.4, 0.75)
tin = sine(4200, 3.2) * exp_env(int(3.2 * SR), 0.08, 1.1) * 0.045
add(pad, tin, 25.6, 1.0)
add(dry, pluck(698.46, 1.4, 0.10), 28.2, 1.0)   # soft note
add(dry, pluck(587.33, 1.4, 0.09), 29.1, 1.0)

# --- Section D: power-up riser 30.5-36.5
add(dry, whoosh(0.7, 0.8, rise=True), 30.4, 1.0)
add(dry, riser(5.6, 0.42, 240, 3000), 30.7, 1.0)
add(dry, sub_boom(0.9, 1.5), 30.5, 0.8)
add(wet_send, sub_boom(0.5, 1.8), 30.5, 0.7)
for i, t in enumerate(np.arange(30.5, 36.5, 0.5)):
    add(dry, kick(0.7), t, 1.0)
    add(dry, taiko(0.45, 90), t, 1.0)
# accelerating heartbeat
t = 31.0
rate = 1.0
while t < 36.4:
    add(dry, heartbeat(0.5, 0.5, rate), t, 1.0)
    rate *= 1.12
    t += 0.85 / rate + 0.12
# small power hits
add(dry, clang(0.45, 1300), 33.0, 1.0)
add(dry, clang(0.5, 1450), 34.5, 1.0)

# --- Section E: final wind-up 36.5-41.5
add(dry, whoosh(0.5, 0.6, rise=True), 36.4, 1.0)
roll = np.arange(36.5, 41.35, 0.25)
for i, t in enumerate(roll):
    amp = 0.35 + 0.55 * (i / max(len(roll) - 1, 1))
    add(dry, taiko(amp, 95), t, 1.0)
    if t >= 39.5:
        add(dry, taiko(amp * 0.8, 105), t + 0.125, 1.0)
    add(dry, kick(0.7), t, 1.0)
add(dry, riser(4.9, 0.5, 400, 4200), 36.6, 1.0)
add(dry, rev_cymbal(1.4, 0.5), 40.1, 1.0)
add(dry, sub_boom(0.6, 1.2), 36.5, 0.6)

# --- DROP: climax 41.5-47.5
add(dry, sub_boom(1.5, 2.6, 110, 30), 41.5, 1.15)
add(wet_send, sub_boom(0.8, 3.0), 41.5, 1.0)
add(dry, clang(1.0, 900), 41.5, 1.0)
add(wet_send, clang(0.7, 900), 41.5, 1.0)
add(dry, hp(noise(int(1.4 * SR)), 5000) * exp_env(int(1.4 * SR), 0.003, 0.35) * 0.5, 41.5, 1.0)
climax = np.arange(41.5, 47.5, 0.5)
for i, t in enumerate(climax):
    add(dry, kick(1.0), t, 1.0)
    add(dry, taiko(0.7, 90), t, 1.0)
    if i % 2 == 1:
        add(dry, snare(0.65), t, 1.0)
        add(wet_send, snare(0.4), t, 1.0)
    add(bass, saw(55.0, 0.4) * exp_env(int(0.4 * SR), 0.004, 0.16), t, 0.65)
# chord stabs: Am - F - G - Am (roots A2/F2/G2)
chords = [(110.0, 130.81, 164.81), (87.31, 110.0, 130.81),
          (98.0, 123.47, 146.83), (110.0, 130.81, 164.81)]
for i, t in enumerate([41.5, 43.0, 44.5, 46.0]):
    add(dry, stab(chords[i], 0.5, 0.55), t, 1.0)
    add(wet_send, stab(chords[i], 0.5, 0.3), t, 1.0)
add(dry, whoosh(0.5, 0.55, rise=False), 47.1, 1.0)

# --- Outro 47.5-60
add(dry, sub_boom(0.8, 2.2), 47.5, 0.8)
add(wet_send, sub_boom(0.6, 3.0), 47.5, 0.9)
add(dry, hp(noise(int(2.0 * SR)), 3500) * exp_env(int(2.0 * SR), 0.004, 0.6) * 0.35, 47.5, 1.0)
for t, f in [(48.6, 523.25), (50.2, 659.25), (51.6, 783.99)]:
    add(dry, pluck(f, 1.6, 0.16), t, 1.0)
    add(wet_send, pluck(f, 1.6, 0.12), t, 1.0)
add(dry, sub_boom(0.7, 2.0), 53.5, 0.75)
add(wet_send, sub_boom(0.5, 2.6), 53.5, 0.9)
add(dry, taiko(0.4, 82), 53.5, 1.0)
# shimmer pad for endcard
shim = (sine(1046.5, 5.0) * 0.5 + sine(1567.98, 5.0) * 0.3 + sine(2093, 5.0) * 0.18)
shim *= np.clip(np.linspace(0, 1, len(shim)) * 3, 0, 1) * np.linspace(1, 0, len(shim)) ** 1.2
add(pad, shim, 54.0, 0.05)

# ---------------------------------------------------------------- reverb
ir_n = int(1.8 * SR)
ir_t = np.arange(ir_n) / SR
ir_base = noise(ir_n) * np.exp(-ir_t / 0.55)
ir_base[:int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))
ir_l = lp(ir_base, 6500)
ir_r = lp(noise(ir_n) * np.exp(-ir_t / 0.5), 6500)
ir_l /= np.abs(ir_l).sum() / 40
ir_r /= np.abs(ir_r).sum() / 40
rev_l = signal.fftconvolve(wet_send, ir_l)[:N]
rev_r = signal.fftconvolve(wet_send, ir_r)[:N]

# ---------------------------------------------------------------- mix
bass_f = lp(bass, 240)
pad_f = lp(pad, 4200)

L = wind_l + pad_f + bass_f + dry * 0.95 + rev_l * 0.30
R = wind_r + pad_f + bass_f + dry * 0.95 + rev_r * 0.30
# tiny stereo spread on dry (haas 8ms on a copy for width of clangs/snare)
d = np.zeros(N); k = int(0.008 * SR); d[k:] = dry[:-k]
L += d * 0.10
R -= d * 0.10

# master: gentle highpass, soft clip, fades
L = hp(L, 26); R = hp(R, 26)
peak = max(np.abs(L).max(), np.abs(R).max())
L /= peak; R /= peak
L = np.tanh(L * 1.6) / np.tanh(1.6)
R = np.tanh(R * 1.6) / np.tanh(1.6)

fade = np.ones(N)
fi = int(0.03 * SR); fade[:fi] = np.linspace(0, 1, fi)
fo0, fo1 = int(59.4 * SR), N
fade[fo0:fo1] = np.linspace(1, 0, fo1 - fo0)
L *= fade * 0.92
R *= fade * 0.92

stereo = np.stack([L, R], axis=1)
pcm = np.clip(stereo, -1, 1)
pcm = (pcm * 32767).astype(np.int16)
out = '/home/user/robo/robo/video/out/soundtrack.wav'
wavfile.write(out, SR, pcm)
print('wrote', out, pcm.shape, 'dur', pcm.shape[0] / SR)
print('peak', np.abs(stereo).max(), 'rms', np.sqrt((stereo ** 2).mean()))
